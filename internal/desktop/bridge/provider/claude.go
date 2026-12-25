package provider

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"sync"
	"time"
)

type claudeClient struct {
	p           *process
	config      Config
	mu          sync.Mutex
	models      []any
	selected    string
	nativeID    string
	active      string
	streamingID string
	streamed    map[string]bool
	agents      map[string]bool
	hasText     bool
	cancelled   bool
	ready       bool
	missing     bool
	startupErr  error
	providerErr string
	pending     map[string]Event
}

var claudeSessionID = regexp.MustCompile(`(?i)^[a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}$`)

func startClaude(ctx context.Context, c Config) (Client, error) {
	if c.ResumeID != "" && !claudeSessionID.MatchString(c.ResumeID) {
		return nil, errors.New("invalid Claude session ID")
	}
	nativeID := c.ResumeID
	if nativeID == "" {
		nativeID = opaqueID()
	}
	client := &claudeClient{config: c, selected: c.SavedModel, nativeID: nativeID, streamed: map[string]bool{}, agents: map[string]bool{}, pending: map[string]Event{}}
	args := append([]string{}, c.Args...)
	args = append(args, "-p", "--verbose", "--input-format", "stream-json", "--output-format", "stream-json",
		"--include-partial-messages", "--permission-mode", "default", "--permission-prompt-tool", "stdio")
	if c.Persist && c.MCP == nil {
		flag := "--session-id"
		if c.ResumeID != "" {
			flag = "--resume"
		}
		args = append(args, flag, nativeID)
	} else {
		args = append(args, "--no-session-persistence")
	}
	assigned := make(chan struct{})
	p, err := launch(ctx, c, args, func(message map[string]any) {
		<-assigned
		client.handle(message)
	}, nil)
	if err != nil {
		return nil, err
	}
	client.p = p
	close(assigned)
	initCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	if err := client.initialize(initCtx); err != nil {
		_ = p.Close()
		_ = p.Wait()
		client.mu.Lock()
		missing := client.missing
		startupErr := client.startupErr
		client.mu.Unlock()
		if missing && c.ResumeID != "" {
			c.ResumeID = ""
			return startClaude(ctx, c)
		}
		if startupErr != nil {
			return nil, startupErr
		}
		return nil, err
	}
	return client, nil
}

func (c *claudeClient) initialize(ctx context.Context) error {
	info, err := c.p.request(ctx, "initialize", nil, true)
	if err != nil {
		return err
	}
	if c.config.MCP != nil {
		const name = "ragflow_session"
		server := map[string]any{"type": "stdio"}
		for key, value := range c.config.MCP {
			server[key] = value
		}
		result, err := c.p.request(ctx, "mcp_set_servers", map[string]any{"servers": map[string]any{name: server}}, true)
		if err != nil {
			return err
		}
		status, err := c.p.request(ctx, "mcp_status", nil, true)
		if err != nil {
			return err
		}
		connected := false
		for _, item := range array(status["mcpServers"]) {
			server := object(item)
			connected = connected || server["name"] == name && server["status"] == "connected"
		}
		if !contains(array(result["added"]), name) || !connected {
			return errors.New("Claude could not connect to the selected Memory or Knowledge tools")
		}
	}
	for _, model := range array(info["models"]) {
		if text(object(model)["value"]) != "" {
			c.models = append(c.models, model)
		}
	}
	if c.config.SavedModel != "" {
		if c.model(c.config.SavedModel) == nil {
			c.mu.Lock()
			c.selected = ""
			c.mu.Unlock()
			emit(c.config, "error", Event{"error": "The saved Claude model is unavailable. Using the provider default."})
		} else if err := c.SelectModel(ctx, c.config.SavedModel, false); err != nil {
			return err
		}
	}
	c.publishModels()
	c.mu.Lock()
	c.ready = true
	c.mu.Unlock()
	fields := Event{"provider": "claude", "resumed": c.config.ResumeID != "",
		"capabilities": Event{"streaming": true, "approval": true, "cancellation": true, "resume": c.config.Persist && c.config.MCP == nil}}
	if c.config.Persist && c.config.MCP == nil {
		fields["nativeSessionId"] = c.nativeID
	}
	emit(c.config, "ready", fields)
	return nil
}

func (c *claudeClient) publishModels() {
	choices := make([]any, 0, len(c.models))
	for _, item := range c.models {
		model := object(item)
		label := text(model["displayName"])
		if label == "" {
			label = text(model["value"])
		}
		choices = append(choices, Event{"value": model["value"], "label": label})
	}
	c.mu.Lock()
	selected := c.selected
	c.mu.Unlock()
	emit(c.config, "models", Event{"choices": choices, "currentModel": selected, "savedModel": selected})
}

func (c *claudeClient) model(value string) map[string]any {
	for _, item := range c.models {
		if model := object(item); model["value"] == value {
			return model
		}
	}
	return nil
}

func (c *claudeClient) SelectModel(ctx context.Context, value string, refresh bool) error {
	if refresh {
		return errors.New("Claude model refresh is unavailable")
	}
	choice := c.model(value)
	if choice == nil {
		return errors.New("Claude model unavailable")
	}
	result, err := c.p.request(ctx, "set_model", Event{"model": value}, true)
	if err != nil {
		return err
	}
	if result["model"] != value && (text(choice["resolvedModel"]) == "" || result["model"] != choice["resolvedModel"]) {
		err := errors.New("Claude did not confirm the model. Reopen the chat to continue.")
		c.p.failed(err)
		return err
	}
	c.mu.Lock()
	c.selected = value
	ready := c.ready
	c.mu.Unlock()
	if ready {
		c.publishModels()
	}
	return nil
}

func (c *claudeClient) Send(_ context.Context, turnID, input string) error {
	c.mu.Lock()
	if !c.ready || c.active != "" {
		c.mu.Unlock()
		return errors.New("Claude session is not ready for a new turn")
	}
	c.active, c.providerErr, c.streamingID = turnID, "", ""
	c.cancelled, c.hasText = false, false
	c.streamed = map[string]bool{}
	c.agents = map[string]bool{}
	c.mu.Unlock()
	if err := c.p.write(Event{"type": "user", "message": Event{"role": "user", "content": input}}); err != nil {
		return err
	}
	emit(c.config, "turn_started", Event{"turnId": turnID})
	return nil
}

func (c *claudeClient) Cancel() error {
	c.mu.Lock()
	c.cancelled = true
	turn := c.active
	c.mu.Unlock()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_, err := c.p.request(ctx, "interrupt", nil, true)
	if err != nil {
		c.mu.Lock()
		active := c.active == turn
		c.mu.Unlock()
		if active {
			c.p.failed(errors.New("Claude could not interrupt this turn"))
		}
	}
	return err
}

func (c *claudeClient) Close() error { return c.p.Close() }
func (c *claudeClient) Wait() error  { return c.p.Wait() }

func (c *claudeClient) respond(id string, response any) error {
	c.mu.Lock()
	delete(c.pending, id)
	c.mu.Unlock()
	return c.p.write(Event{"type": "control_response", "response": Event{"subtype": "success", "request_id": id, "response": response}})
}

var claudeSensitiveKey = regexp.MustCompile(`(?i)(?:secret|password|passphrase|authorization|cookie|api[_-]?key|token|private[_-]?key)$`)

func claudeTruthy(value any) bool {
	switch v := value.(type) {
	case nil:
		return false
	case bool:
		return v
	case string:
		return v != ""
	case float64:
		return v != 0
	default:
		return true
	}
}

func claudeSensitive(value any) bool {
	switch v := value.(type) {
	case map[string]any:
		for key, item := range v {
			if claudeSensitiveKey.MatchString(key) && claudeTruthy(item) || claudeSensitive(item) {
				return true
			}
		}
	case []any:
		for _, item := range v {
			if claudeSensitive(item) {
				return true
			}
		}
	}
	return false
}

func (c *claudeClient) control(message Event) {
	id := text(message["request_id"])
	if id == "" || len(id) > 256 {
		c.p.failed(errors.New("invalid Claude request ID"))
		return
	}
	request := object(message["request"])
	if request["subtype"] != "can_use_tool" {
		_ = c.p.write(Event{"type": "control_response", "response": Event{
			"subtype": "error", "request_id": id, "error": "Unsupported Claude request"}})
		return
	}
	deny := func() error { return c.respond(id, Event{"behavior": "deny", "message": "Permission denied"}) }
	tool, input := text(request["tool_name"]), object(request["input"])
	c.mu.Lock()
	active, cancelled := c.active, c.cancelled
	c.mu.Unlock()
	if active == "" || cancelled || tool == "" || input == nil {
		_ = deny()
		return
	}
	if claudeTruthy(request["isSecret"]) || claudeTruthy(request["secret"]) || claudeSensitive(input) {
		_ = deny()
		emit(c.config, "error", Event{"error": "Sensitive input requires the native Claude Code CLI."})
		return
	}
	requestID := opaqueID()
	fields := Event{"requestId": requestID, "nativeMethod": tool, "turnId": active, "deny": deny}
	if tool == "AskUserQuestion" {
		questions, err := claudeQuestions(input)
		if err != nil {
			_ = deny()
			return
		}
		fields["questions"] = questions
		fields["respond"] = func(value any) error {
			values, answers := object(value), map[string]any{}
			if values == nil {
				return errors.New("invalid answer")
			}
			for _, item := range questions {
				q := object(item)
				answer := values[text(q["id"])]
				items := []any{answer}
				if truth(q["multiSelect"]) {
					items = array(answer)
				}
				if len(items) == 0 || len(items) > len(array(q["options"]))+1 {
					return errors.New("invalid answer")
				}
				labels := make([]string, 0, len(items))
				for _, item := range items {
					label, ok := item.(string)
					if !ok || strings.TrimSpace(label) == "" {
						return errors.New("invalid answer")
					}
					labels = append(labels, label)
				}
				answers[text(q["question"])] = strings.Join(labels, ", ")
			}
			updated := Event{}
			for key, value := range input {
				updated[key] = value
			}
			updated["answers"] = answers
			return c.respond(id, Event{"behavior": "allow", "updatedInput": updated})
		}
		c.trackRequest(id, requestID, "user_input")
		emit(c.config, "user_input_request", fields)
		return
	}
	edit, write := tool == "Edit", tool == "Write"
	file := edit || write
	supported := file || strings.HasPrefix(tool, "mcp__") || contains([]any{"Bash", "Read", "Glob", "Grep", "WebFetch", "WebSearch", "Agent", "Task"}, tool)
	path, pathOK := input["file_path"].(string)
	old, oldOK := input["old_string"].(string)
	replacement, replacementOK := input["new_string"].(string)
	content, contentOK := input["content"].(string)
	command, commandOK := input["command"].(string)
	incomplete := !supported || !bounded(input, 64*1024) ||
		file && (!pathOK || strings.TrimSpace(path) == "" || edit && (!oldOK || !replacementOK) || write && !contentOK) ||
		tool == "Bash" && (!commandOK || strings.TrimSpace(command) == "")
	params := Event{"tool": tool, "reviewIncomplete": incomplete, "availableDecisions": []any{"decline"}}
	if !incomplete {
		params["availableDecisions"] = []any{"accept", "decline"}
		if file {
			change := Event{"path": path, "kind": "Write or replace file", "newText": content}
			if edit {
				change["kind"], change["oldText"], change["newText"] = "update", old, replacement
			}
			params["changes"] = []any{change}
			other := Event{}
			for key, value := range input {
				if key == "file_path" || edit && (key == "old_string" || key == "new_string") || write && key == "content" {
					continue
				}
				other[key] = value
			}
			if len(other) != 0 {
				params["permissions"] = other
			}
		} else {
			params["permissions"] = input
			if tool == "Bash" {
				params["cwd"] = c.config.Root
			}
		}
	}
	fields["itemId"], fields["params"] = request["tool_use_id"], params
	fields["respond"] = func(value any) error {
		if value == "accept" && !incomplete {
			return c.respond(id, Event{"behavior": "allow", "updatedInput": input})
		}
		return deny()
	}
	c.trackRequest(id, requestID, "approval")
	emit(c.config, "approval_request", fields)
}

func (c *claudeClient) trackRequest(nativeID, requestID, kind string) {
	c.mu.Lock()
	c.pending[nativeID] = Event{"requestId": requestID, "kind": kind, "status": "cancelled"}
	c.mu.Unlock()
}

func claudeQuestions(input Event) ([]any, error) {
	raw := array(input["questions"])
	if len(raw) == 0 || len(raw) > 4 {
		return nil, errors.New("invalid questions")
	}
	seen, questions := map[string]bool{}, make([]any, 0, len(raw))
	for i, item := range raw {
		q := object(item)
		question, options := text(q["question"]), array(q["options"])
		if strings.TrimSpace(question) == "" || seen[question] || options == nil {
			return nil, errors.New("invalid questions")
		}
		seen[question] = true
		choices := make([]any, 0, len(options))
		for _, item := range options {
			option := object(item)
			label, ok := option["label"].(string)
			if !ok {
				return nil, errors.New("invalid options")
			}
			choices = append(choices, Event{"label": label, "description": text(option["description"])})
		}
		questions = append(questions, Event{"id": fmt.Sprint(i), "question": question, "header": text(q["header"]),
			"options": choices, "isOther": true, "multiSelect": truth(q["multiSelect"])})
	}
	return questions, nil
}

func (c *claudeClient) handle(message Event) {
	kind := text(message["type"])
	if kind == "control_request" {
		c.control(message)
		return
	}
	c.mu.Lock()
	var events []Event
	var failure error
	stop := false
	publish := func(kind string, fields Event) {
		fields["type"] = kind
		events = append(events, fields)
	}
	defer func() {
		c.mu.Unlock()
		for _, event := range events {
			if c.config.Emit != nil {
				c.config.Emit(event)
			}
		}
		if failure != nil {
			c.p.failed(failure)
		} else if stop {
			_ = c.p.Close()
		}
	}()
	if kind == "control_cancel_request" {
		id := text(message["request_id"])
		if pending := c.pending[id]; pending != nil {
			delete(c.pending, id)
			publish("request_resolved", pending)
		}
		return
	}
	if kind == "assistant" && text(message["error"]) != "" {
		c.providerErr = text(message["error"])
	}
	if !c.ready && kind == "result" {
		errorsList := array(message["errors"])
		c.missing = c.config.ResumeID != "" && message["subtype"] == "error_during_execution" &&
			truth(message["is_error"]) && len(errorsList) == 1 &&
			errorsList[0] == "No conversation found with session ID: "+c.config.ResumeID
		if !c.missing {
			detail := ""
			if len(errorsList) != 0 {
				detail = text(errorsList[0])
			}
			failure = &protocolError{Message: "Claude could not open this session. Check Claude Code sign-in and access.",
				Reason: Recovery(errors.New(detail))}
			c.startupErr = failure
		}
		stop = true
		return
	}
	if id := text(message["session_id"]); id != "" && c.config.Persist && c.config.MCP == nil && id != c.nativeID {
		failure = errors.New("Claude returned a different session")
		return
	}
	if c.active == "" {
		return
	}
	turn := c.active
	if kind == "result" {
		if message["subtype"] == "async_launched" {
			return
		}
		failed := claudeTruthy(message["is_error"]) || message["subtype"] != "success"
		if !c.hasText && !failed && text(message["result"]) != "" {
			publish("assistant_message", Event{"turnId": turn, "text": message["result"]})
		}
		status := "completed"
		if c.cancelled {
			status = "cancelled"
		} else if failed {
			status = "failed"
		}
		fields := Event{"turnId": turn, "status": status}
		if failed && !c.cancelled {
			fields["error"] = Event{"code": c.providerErr, "message": "Claude could not complete this turn."}
		}
		c.active = ""
		publish("turn_completed", fields)
	} else if kind == "stream_event" && !claudeTruthy(message["parent_tool_use_id"]) {
		event := object(message["event"])
		if event["type"] == "message_start" {
			c.streamingID = text(object(event["message"])["id"])
		}
		if delta := object(event["delta"]); event["type"] == "content_block_delta" && delta["type"] == "text_delta" {
			c.streamed[c.streamingID], c.hasText = true, true
			publish("assistant_delta", Event{"turnId": turn, "itemId": c.streamingID, "text": delta["text"]})
		}
	} else if kind == "assistant" || kind == "user" {
		body := object(message["message"])
		parentAgentID := text(message["parent_tool_use_id"])
		blocks := array(body["content"])
		var textParts strings.Builder
		for _, item := range blocks {
			block := object(item)
			switch block["type"] {
			case "tool_use":
				fields := Event{"turnId": turn, "itemId": block["id"], "tool": block["name"], "status": "running"}
				if parentAgentID != "" {
					fields["agentId"] = parentAgentID
					publish("agent_update", Event{"turnId": turn, "agentId": parentAgentID, "status": "running", "activity": "Using " + text(block["name"])})
				}
				publish("tool_started", fields)
				if contains([]any{"Agent", "Task"}, block["name"]) {
					id := text(block["id"])
					input := object(block["input"])
					name, description := text(input["subagent_type"]), text(input["description"])
					if name == "" {
						name = "Claude subagent"
					}
					if len(description) > 2000 {
						description = description[:2000]
					}
					c.agents[id] = true
					activity := Event{"turnId": turn, "agentId": id, "parentAgentId": parentAgentID, "parentToolId": parentAgentID,
						"name": name, "description": description, "status": "running"}
					publish("agent_update", activity)
				}
			case "tool_result":
				status := "completed"
				if claudeTruthy(block["is_error"]) {
					status = "failed"
				}
				id := text(block["tool_use_id"])
				fields := Event{"turnId": turn, "itemId": id, "status": status}
				if parentAgentID != "" {
					fields["agentId"] = parentAgentID
				}
				publish("tool_update", fields)
				if _, ok := c.agents[id]; ok {
					agentStatus := "completed"
					if status == "failed" {
						agentStatus = "failed"
					}
					publish("agent_update", Event{"turnId": turn, "agentId": id, "status": agentStatus})
				}
			case "text":
				textParts.WriteString(text(block["text"]))
			}
		}
		if kind == "assistant" && parentAgentID != "" && !claudeTruthy(message["error"]) && textParts.Len() > 0 {
			publish("agent_update", Event{"agentId": parentAgentID, "turnId": turn, "output": clipped(textParts.String(), 4096)})
		}
		if kind == "assistant" && !claudeTruthy(message["parent_tool_use_id"]) && !claudeTruthy(message["error"]) &&
			!c.streamed[text(body["id"])] && textParts.Len() > 0 {
			c.hasText = true
			publish("assistant_delta", Event{"turnId": turn, "itemId": body["id"], "text": textParts.String()})
		}
	}
}
