package provider

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"sync"
	"time"
	"unicode"
)

type acpProposal struct {
	turn     string
	tool     map[string]any
	bounded  bool
	received time.Time
}

type acpPending struct {
	item string
	deny func() error
}

type acpChild struct {
	parent, name, description, status, turn string
	parentTool                              string
}

type acp struct {
	c                                     Config
	p                                     *process
	ctx                                   context.Context
	mu                                    sync.Mutex
	session, active, message, modelOption string
	initialized, ready                    bool
	models                                Event
	tools                                 map[string]*acpProposal
	pending                               map[string]acpPending
	children                              map[string]acpChild
}

func startACP(ctx context.Context, c Config) (Client, error) {
	a := &acp{c: c, ctx: ctx, tools: map[string]*acpProposal{}, pending: map[string]acpPending{}, children: map[string]acpChild{}}
	started := make(chan struct{})
	p, err := launch(ctx, c, c.Args, func(message map[string]any) { <-started; a.handle(message) }, nil)
	if err != nil {
		return nil, err
	}
	a.p = p
	close(started)
	go a.initialize()
	return a, nil
}

func (a *acp) initialize() {
	info, err := a.p.request(a.ctx, "initialize", map[string]any{
		"protocolVersion": 1, "clientCapabilities": map[string]any{"subagents": map[string]any{}},
		"clientInfo": map[string]any{"name": "ragflow-desktop-harness", "version": "0.1.0"},
	}, false)
	if err != nil {
		a.p.failed(err)
		return
	}
	a.mu.Lock()
	a.initialized = true
	a.mu.Unlock()
	if err := a.p.notify("initialized", map[string]any{}); err != nil {
		a.p.failed(err)
		return
	}
	capabilities := object(info["agentCapabilities"])
	method := ""
	if truth(object(capabilities["sessionCapabilities"])["resume"]) {
		method = "session/resume"
	} else if truth(capabilities["loadSession"]) {
		method = "session/load"
	}
	mcp := []any{}
	if a.c.MCP != nil {
		server := map[string]any{"name": "ragflow_session", "command": a.c.MCP["command"], "args": a.c.MCP["args"]}
		env := []any{}
		for key, value := range object(a.c.MCP["env"]) {
			env = append(env, map[string]any{"name": key, "value": value})
		}
		server["env"] = env
		mcp = append(mcp, server)
	}
	options := map[string]any{"cwd": a.c.Root, "mcpServers": mcp}
	var result map[string]any
	resumed := false
	if method != "" && a.c.ResumeID != "" {
		options["sessionId"] = a.c.ResumeID
		result, err = a.p.request(a.ctx, method, options, false)
		delete(options, "sessionId")
		if err == nil && (result == nil || (text(result["sessionId"]) != "" && text(result["sessionId"]) != a.c.ResumeID)) {
			err = errors.New("the harness returned a different session; the saved session was preserved")
		}
		if err != nil {
			if a.c.Provider == "dsh" && err.Error() == "session is not resumable: "+a.c.ResumeID {
				a.p.failed(&protocolError{Message: err.Error(), Reason: "resume_unavailable"})
				return
			}
			var protocol *protocolError
			missing := err.Error() == "Session not found" || err.Error() == "Session not found: "+a.c.ResumeID
			if !missing && (!errors.As(err, &protocol) || idKey(protocol.Code) != "-32601") {
				a.p.failed(err)
				return
			}
		} else {
			resumed = true
		}
	}
	if !resumed {
		result, err = a.p.request(a.ctx, "session/new", options, false)
	}
	if err != nil {
		a.p.failed(err)
		return
	}
	sessionID := text(result["sessionId"])
	if resumed {
		sessionID = a.c.ResumeID
	}
	if sessionID == "" {
		a.p.failed(errors.New("provider returned no session ID"))
		return
	}
	if result["configOptions"] != nil || result["models"] != nil {
		a.updateModels(result)
	} else {
		a.mu.Lock()
		haveModels := a.models != nil
		a.mu.Unlock()
		if !haveModels {
			a.updateModels(result)
		}
	}
	a.mu.Lock()
	a.session, a.ready = sessionID, true
	a.mu.Unlock()
	emit(a.c, "ready", Event{"provider": a.c.Provider, "nativeSessionId": sessionID, "resumed": resumed,
		"capabilities": map[string]any{"streaming": true, "approval": true, "cancellation": true, "resume": method != ""}})
}

func (a *acp) updateModels(value map[string]any) {
	var option map[string]any
	for _, row := range array(value["configOptions"]) {
		item := object(row)
		if item["type"] == "select" && (item["category"] == "model" || item["id"] == "model") {
			option = item
			break
		}
	}
	choices := []any{}
	current, optionID := "", ""
	if option != nil {
		optionID, current = text(option["id"]), text(option["currentValue"])
		for _, value := range array(option["options"]) {
			group := object(value)
			options := array(group["options"])
			if options == nil {
				options = []any{group}
			}
			for _, row := range options {
				item := object(row)
				model := text(item["value"])
				if model == "" {
					continue
				}
				label := text(item["name"])
				if label == "" {
					label = model
				}
				choices = append(choices, map[string]any{"value": model, "label": label})
			}
		}
	} else {
		models := object(value["models"])
		current = text(models["currentModelId"])
		for _, row := range array(models["availableModels"]) {
			item := object(row)
			model, label := text(item["modelId"]), text(item["name"])
			if model == "" {
				continue
			}
			if label == "" {
				label = model
			}
			choices = append(choices, map[string]any{"value": model, "label": label})
		}
	}
	fields := Event{"choices": choices, "currentModel": current}
	a.mu.Lock()
	a.modelOption, a.models = optionID, Event{"choices": choices, "currentModel": current}
	a.mu.Unlock()
	emit(a.c, "models", fields)
}

func (a *acp) SelectModel(ctx context.Context, model string, refresh bool) error {
	a.mu.Lock()
	session, option, models := a.session, a.modelOption, a.models
	a.mu.Unlock()
	if refresh {
		if models != nil {
			fields := Event{}
			for key, value := range models {
				fields[key] = value
			}
			emit(a.c, "models", fields)
		}
		return nil
	}
	if session == "" {
		return errors.New("provider session is not ready")
	}
	if option != "" {
		result, err := a.p.request(ctx, "session/set_config_option", map[string]any{"sessionId": session, "configId": option, "value": model}, false)
		if err != nil {
			return err
		}
		a.updateModels(result)
		a.mu.Lock()
		current := text(a.models["currentModel"])
		a.mu.Unlock()
		if current != model {
			return errors.New("model change was not confirmed")
		}
		return nil
	}
	_, err := a.p.request(ctx, "session/set_model", map[string]any{"sessionId": session, "modelId": model}, false)
	return err
}

func (a *acp) Send(ctx context.Context, turnID, value string) error {
	a.mu.Lock()
	if !a.initialized || a.session == "" || !a.ready {
		a.mu.Unlock()
		return errors.New("provider session is not ready")
	}
	if a.active != "" {
		a.mu.Unlock()
		return errors.New("turn already active")
	}
	if turnID == "" {
		turnID = opaqueID()
	}
	a.active, a.message = turnID, ""
	clear(a.tools)
	session := a.session
	a.mu.Unlock()
	emit(a.c, "turn_started", Event{"turnId": turnID})
	result, err := a.p.request(ctx, "session/prompt", map[string]any{"sessionId": session, "prompt": []any{map[string]any{"type": "text", "text": value}}}, false)
	status := "failed"
	if err == nil {
		status = text(result["stopReason"])
		if status == "" {
			status = "unknown"
		}
	}
	a.mu.Lock()
	a.active, a.message = "", ""
	clear(a.tools)
	a.mu.Unlock()
	fields := Event{"turnId": turnID, "status": status}
	if err != nil {
		fields["recovery"] = Recovery(err)
		emit(a.c, "provider_error", Event{"error": map[string]any{"message": clipped(err.Error(), 500)}, "recovery": Recovery(err)})
	}
	emit(a.c, "turn_completed", fields)
	return err
}

func (a *acp) Cancel() error {
	a.mu.Lock()
	session, active := a.session, a.active
	clear(a.tools)
	a.mu.Unlock()
	if session == "" || active == "" {
		return nil
	}
	return a.p.notify("session/cancel", map[string]any{"sessionId": session})
}

func (a *acp) handle(message map[string]any) {
	method, params := text(message["method"]), object(message["params"])
	if message["id"] != nil {
		if method == "session/request_permission" {
			a.permission(message["id"], params)
		} else {
			_ = a.p.write(map[string]any{"jsonrpc": "2.0", "id": message["id"], "error": map[string]any{"code": -32601, "message": "Unsupported request"}})
		}
		return
	}
	if method != "session/update" {
		emit(a.c, "protocol_event", Event{"method": method})
		return
	}
	sessionID := text(params["sessionId"])
	update := object(params["update"])
	kind := text(update["sessionUpdate"])
	a.mu.Lock()
	session, active, ready := a.session, a.active, a.ready
	child, isChild := a.children[sessionID]
	a.mu.Unlock()
	if session != "" && sessionID != session && !isChild {
		return
	}
	if kind == "config_option_update" {
		if sessionID != session {
			return
		}
		a.updateModels(update)
		return
	}
	if kind == "subagent_update" {
		a.subagent(sessionID, update)
		return
	}
	if !ready && a.c.ResumeID != "" {
		return
	}
	turn := active
	agentID, parentAgentID, parentToolID := "", "", ""
	if isChild {
		turn, agentID, parentAgentID, parentToolID = child.turn, sessionID, child.parent, child.parentTool
	}
	switch kind {
	case "agent_message_chunk":
		if isChild {
			emit(a.c, "agent_update", Event{"agentId": agentID, "parentAgentId": parentAgentID,
				"parentToolId": parentToolID, "turnId": turn, "status": child.status, "activity": "Writing response"})
		}
		content := object(update["content"])
		if isChild || content["type"] != "text" {
			return
		}
		a.mu.Lock()
		if a.message == "" {
			a.message = opaqueID()
		}
		id := a.message
		a.mu.Unlock()
		emit(a.c, "assistant_delta", Event{"text": text(content["text"]), "turnId": active, "itemId": id})
	case "tool_call", "tool_call_update":
		if !isChild {
			a.mu.Lock()
			a.message = ""
			a.mu.Unlock()
			a.remember(update)
		}
		event := "tool_update"
		if kind == "tool_call" {
			event = "tool_started"
		}
		status := text(update["status"])
		if status == "" {
			status = "running"
		}
		fields := Event{"itemId": update["toolCallId"], "turnId": turn, "status": status}
		if isChild {
			fields["agentId"] = agentID
			title := text(update["title"])
			if title != "" {
				emit(a.c, "agent_update", Event{"agentId": agentID, "parentAgentId": parentAgentID,
					"parentToolId": parentToolID, "turnId": turn, "name": child.name,
					"description": child.description, "status": child.status, "activity": title})
			}
		}
		if kind == "tool_call" {
			tool := text(update["title"])
			if tool == "" {
				tool = text(update["kind"])
			}
			if tool == "" {
				tool = "tool"
			}
			fields["tool"] = tool
		}
		if a.c.Provider == "codebuddy" {
			meta := object(update["_meta"])
			if truth(meta["codebuddy.ai/isSubagent"]) {
				agentID := text(update["toolCallId"])
				if agentID != "" {
					name := text(meta["codebuddy.ai/memberName"])
					if name == "" {
						name = text(meta["codebuddy.ai/subagentType"])
					}
					if name == "" {
						name = "CodeBuddy subagent"
					}
					activity := text(update["title"])
					output := acpText(update["content"])
					childStatus := status
					if childStatus == "in_progress" {
						childStatus = "running"
					}
					child := Event{"agentId": agentID, "turnId": turn, "name": name, "description": text(meta["codebuddy.ai/description"]),
						"parentToolId": agentID, "status": childStatus, "activity": activity, "output": output}
					emit(a.c, "agent_update", child)
				}
			}
		}
		emit(a.c, event, fields)
	case "plan":
		title := text(update["title"])
		if title == "" {
			title = "plan update"
		}
		if isChild {
			emit(a.c, "agent_update", Event{"agentId": agentID, "parentAgentId": parentAgentID,
				"parentToolId": parentToolID, "turnId": turn, "name": child.name,
				"description": child.description, "status": child.status, "activity": title})
		} else {
			emit(a.c, "progress", Event{"title": title})
		}
	default:
		emit(a.c, "protocol_event", Event{"method": kind})
	}
}

func acpText(value any) string {
	if textValue, ok := value.(string); ok {
		return clipped(textValue, 4096)
	}
	for _, item := range array(value) {
		block := object(item)
		if text(block["type"]) == "content" {
			if content := object(block["content"]); text(content["type"]) == "text" {
				return clipped(text(content["text"]), 4096)
			}
		}
	}
	return ""
}

func (a *acp) subagent(parent string, update map[string]any) {
	id := text(update["sessionId"])
	if id == "" || len(id) > 1024 || len(update) > 32 {
		return
	}
	a.mu.Lock()
	child := a.children[id]
	if parent == a.session {
		child.parent = parent
	} else {
		parentChild, ok := a.children[parent]
		if !ok {
			a.mu.Unlock()
			return
		}
		child.turn = parentChild.turn
	}
	if child.turn == "" {
		child.turn = a.active
		child.parent = parent
	}
	if title, ok := update["title"].(string); ok {
		child.name = clipped(title, 200)
	}
	if description, ok := update["description"].(string); ok {
		child.description = clipped(description, 2000)
	}
	meta := object(update["_meta"])
	if child.name == "" && a.c.Provider == "codebuddy" {
		child.name = clipped(text(meta["codebuddy.ai/subagentType"]), 200)
	}
	if value, ok := meta["codebuddy.ai/parentToolCallId"].(string); ok && len(value) <= 1024 {
		child.parentTool = value
	}
	if state := text(object(update["state"])["state"]); state != "" {
		switch state {
		case "running":
			child.status = "running"
		case "idle":
			child.status = "idle"
		case "requires_action":
			child.status = "pending"
		case "unknown":
			child.status = "unknown"
		}
	}
	if parent == a.session && a.active != "" {
		child.turn = a.active
	}
	if child.status == "" {
		child.status = "running"
	}
	if len(a.children) >= 64 && a.children[id].turn == "" {
		a.mu.Unlock()
		return
	}
	a.children[id] = child
	a.mu.Unlock()
	emit(a.c, "agent_update", Event{"agentId": id, "parentAgentId": child.parent, "parentToolId": child.parentTool,
		"turnId": child.turn, "name": child.name, "description": child.description, "status": child.status})
}

func (a *acp) remember(update map[string]any) {
	itemID := text(update["toolCallId"])
	if itemID == "" || len(itemID) > 1024 {
		return
	}
	a.mu.Lock()
	previous := a.tools[itemID]
	merged := map[string]any{}
	if previous != nil {
		for key, value := range previous.tool {
			merged[key] = value
		}
	}
	if value, ok := update["rawInput"]; ok && (previous == nil || !reflect.DeepEqual(previous.tool["rawInput"], value)) {
		delete(merged, "content")
		delete(merged, "locations")
	}
	for _, key := range []string{"title", "kind", "status", "content", "locations", "rawInput"} {
		if value, ok := update[key]; ok {
			merged[key] = value
		}
	}
	terminal := contains([]any{"completed", "failed", "cancelled"}, merged["status"])
	if previous != nil && reflect.DeepEqual(merged, previous.tool) && !terminal {
		a.mu.Unlock()
		return
	}
	delete(a.tools, itemID)
	expired := map[string]acpPending{}
	for id, pending := range a.pending {
		if pending.item == itemID {
			expired[id] = pending
			delete(a.pending, id)
		}
	}
	active := a.active
	a.mu.Unlock()
	for requestID, pending := range expired {
		_ = pending.deny()
		emit(a.c, "request_resolved", Event{"requestId": requestID, "kind": "approval", "itemId": itemID, "status": "expired"})
	}
	if terminal {
		return
	}
	withinLimit := bounded(merged, 64*1024)
	if !withinLimit {
		merged = map[string]any{}
	}
	a.mu.Lock()
	if len(a.tools) < 32 {
		a.tools[itemID] = &acpProposal{turn: active, tool: merged, bounded: withinLimit, received: time.Now()}
	}
	a.mu.Unlock()
}

func (a *acp) permission(id any, params map[string]any) {
	cancelled := func() error {
		return a.p.respond(id, map[string]any{"outcome": map[string]any{"outcome": "cancelled"}})
	}
	a.mu.Lock()
	ready, session := a.ready, a.session
	a.mu.Unlock()
	if !ready || text(params["sessionId"]) != session {
		_ = cancelled()
		return
	}
	nativeTool := object(params["toolCall"])
	if nativeTool != nil {
		a.remember(nativeTool)
	}
	itemID, requestID := text(nativeTool["toolCallId"]), opaqueID()
	a.mu.Lock()
	proposal, active := a.tools[itemID], a.active
	sameTurn := proposal != nil && proposal.turn == active && proposal.bounded && time.Since(proposal.received) < 10*time.Minute
	tool := map[string]any{}
	if sameTurn {
		for key, value := range proposal.tool {
			tool[key] = value
		}
	}
	for key, value := range nativeTool {
		tool[key] = value
	}
	a.mu.Unlock()
	nativeName := text(object(nativeTool["_meta"])["codebuddy.ai/toolName"])
	if a.c.Provider == "codebuddy" && nativeName != "" && len(nativeName) < 100 {
		tool["title"] = nativeName
	}
	details := reviewTool(tool)
	if text(details["command"]) != "" && text(details["cwd"]) == "" {
		details["cwd"] = a.c.Root
	}
	if active == "" || !sameTurn || contains([]any{"completed", "failed", "cancelled"}, tool["status"]) {
		details["reviewIncomplete"] = true
	}
	nativeOptions := array(params["options"])
	if len(nativeOptions) > 32 {
		nativeOptions = nil
	}
	ids := map[string]bool{}
	for _, value := range nativeOptions {
		optionID := text(object(value)["optionId"])
		if ids[optionID] {
			details["reviewIncomplete"] = true
		}
		ids[optionID] = true
	}
	options := []any{}
	for _, value := range nativeOptions {
		option := object(value)
		kind, optionID := text(option["kind"]), text(option["optionId"])
		if (kind != "allow_once" && kind != "reject_once") || optionID == "" || len(optionID) > 1024 || (truth(details["reviewIncomplete"]) && kind == "allow_once") {
			continue
		}
		name := text(option["name"])
		if name == "" {
			name = kind
		}
		options = append(options, map[string]any{"kind": kind, "optionId": optionID, "name": clipped(name, 200)})
	}
	deny := func() error {
		a.mu.Lock()
		delete(a.tools, itemID)
		delete(a.pending, requestID)
		a.mu.Unlock()
		return cancelled()
	}
	respond := func(value any) error {
		a.mu.Lock()
		defer a.mu.Unlock()
		if _, exists := a.pending[requestID]; !exists {
			return errors.New("request already resolved")
		}
		optionID := text(object(value)["optionId"])
		var selected map[string]any
		for _, option := range options {
			if object(option)["optionId"] == optionID {
				selected = object(option)
				break
			}
		}
		if selected != nil && selected["kind"] == "allow_once" && (a.tools[itemID] != proposal || proposal == nil || time.Since(proposal.received) >= 10*time.Minute || a.active != active) {
			return errors.New("tool proposal changed or expired")
		}
		outcome := map[string]any{"outcome": "cancelled"}
		if selected != nil {
			outcome = map[string]any{"outcome": "selected", "optionId": optionID}
		}
		if err := a.p.respond(id, map[string]any{"outcome": outcome}); err != nil {
			return err
		}
		delete(a.tools, itemID)
		delete(a.pending, requestID)
		return nil
	}
	a.mu.Lock()
	a.pending[requestID] = acpPending{item: itemID, deny: deny}
	a.mu.Unlock()
	details["options"] = options
	emit(a.c, "approval_request", Event{"requestId": requestID, "itemId": itemID, "turnId": active, "nativeMethod": "session/request_permission", "params": details, "respond": respond, "deny": deny})
}

func reviewTool(tool map[string]any) map[string]any {
	evidence := map[string]any{}
	for _, key := range []string{"title", "kind", "status", "content", "locations", "rawInput"} {
		if value, ok := tool[key]; ok {
			evidence[key] = value
		}
	}
	if !bounded(evidence, 64*1024) {
		return map[string]any{"reviewIncomplete": true}
	}
	input, title, kind := object(tool["rawInput"]), text(tool["title"]), text(tool["kind"])
	name := strings.ToLower(title)
	path := text(input["file_path"])
	if path == "" {
		path = text(input["path"])
	}
	details := map[string]any{"tool": title, "kind": kind, "reviewIncomplete": true}
	locations := []any{}
	validLocations := false
	if rows, ok := tool["locations"].([]any); ok && len(rows) <= 32 {
		validLocations = true
		for _, value := range rows {
			row := object(value)
			locationPath := text(row["path"])
			if strings.TrimSpace(locationPath) == "" {
				validLocations = false
				break
			}
			location := map[string]any{"path": locationPath}
			if number(row["line"], 1) {
				location["line"] = row["line"]
			}
			locations = append(locations, location)
		}
	}
	if validLocations {
		details["locations"] = locations
	}
	if name == "read" || kind == "read" {
		target := path
		if target == "" && len(locations) > 0 {
			target = text(object(locations[0])["path"])
		}
		if name != "read" || kind != "read" || target == "" || strings.IndexFunc(target, unicode.IsControl) >= 0 ||
			(tool["content"] != nil && (array(tool["content"]) == nil || len(array(tool["content"])) != 0)) ||
			(tool["locations"] != nil && !validLocations) || len(locations) > 1 ||
			(len(locations) == 1 && object(locations[0])["path"] != target) {
			return details
		}
		if tool["rawInput"] != nil {
			if input == nil || !allowedKeys(input, "path", "file_path", "offset", "limit") {
				return details
			}
			for _, key := range []string{"path", "file_path"} {
				if value, exists := input[key]; exists && value != target {
					return details
				}
			}
			for _, scope := range []struct {
				key     string
				minimum float64
			}{{"offset", 0}, {"limit", 1}} {
				if value, exists := input[scope.key]; exists && !number(value, scope.minimum) {
					return details
				}
			}
		}
		if len(locations) == 0 {
			details["locations"] = []any{map[string]any{"path": target}}
		}
		if input["offset"] != nil || input["limit"] != nil {
			details["scope"] = map[string]any{"offset": input["offset"], "limit": input["limit"]}
		}
		details["reviewIncomplete"] = false
		return details
	}
	if content := array(tool["content"]); len(content) > 0 && len(content) <= 32 {
		valid, rows := true, []any{}
		for _, value := range content {
			row := object(value)
			_, oldString := row["oldText"].(string)
			_, newString := row["newText"].(string)
			_, oldPresent := row["oldText"]
			if row["type"] != "diff" || strings.TrimSpace(text(row["path"])) == "" ||
				(!oldString && !(oldPresent && row["oldText"] == nil)) || !newString {
				valid = false
				break
			}
			rows = append(rows, map[string]any{"type": "diff", "path": row["path"], "oldText": row["oldText"], "newText": row["newText"]})
		}
		if valid {
			details["content"] = rows
			details["reviewIncomplete"] = !contains([]any{"edit", "delete", "move"}, kind)
		}
	}
	if input == nil {
		return details
	}
	if (text(input["path"]) != "" && text(input["file_path"]) != "" && input["path"] != input["file_path"]) ||
		(text(input["cwd"]) != "" && text(input["workdir"]) != "" && input["cwd"] != input["workdir"]) {
		return map[string]any{"reviewIncomplete": true}
	}
	switch {
	case contains([]any{"bash", "execute", "shell"}, name) || kind == "execute":
		details["kind"] = "execute"
		if strings.TrimSpace(text(input["command"])) != "" {
			details["command"] = input["command"]
		}
		cwd := text(input["cwd"])
		if cwd == "" {
			cwd = text(input["workdir"])
		}
		if cwd != "" {
			details["cwd"] = cwd
		}
		if truth(input["run_in_background"]) {
			details["reason"] = "Run in the background"
		}
		details["reviewIncomplete"] = details["command"] == nil || !allowedKeys(input, "command", "cwd", "workdir", "description", "timeout", "timeoutMs", "run_in_background")
	case contains([]any{"write", "writefile"}, name) && strings.TrimSpace(path) != "":
		if value, ok := input["content"].(string); ok {
			details["kind"], details["reason"] = "edit", "Replace the complete file contents"
			details["content"] = []any{map[string]any{"type": "diff", "kind": "update", "path": path, "oldText": nil, "newText": value}}
			details["reviewIncomplete"] = !allowedKeys(input, "file_path", "path", "content")
		}
	case contains([]any{"edit", "editfile"}, name) && strings.TrimSpace(path) != "" && text(input["old_string"]) != "":
		if value, ok := input["new_string"].(string); ok {
			details["kind"], details["reason"] = "edit", "Replace one matching occurrence"
			if truth(input["replace_all"]) {
				details["reason"] = "Replace every matching occurrence"
			}
			details["content"] = []any{map[string]any{"type": "diff", "path": path, "oldText": input["old_string"], "newText": value}}
			_, validReplace := input["replace_all"].(bool)
			details["reviewIncomplete"] = !allowedKeys(input, "file_path", "path", "old_string", "new_string", "replace_all") || (input["replace_all"] != nil && !validReplace)
		}
	case name == "str_replace_editor" && strings.TrimSpace(path) != "":
		details["kind"] = "edit"
		switch input["command"] {
		case "create":
			if value, ok := input["file_text"].(string); ok {
				details["reason"] = "Create a file with these complete contents"
				details["content"] = []any{map[string]any{"type": "diff", "path": path, "oldText": nil, "newText": value}}
			}
		case "str_replace":
			value, ok := input["new_str"].(string)
			if text(input["old_str"]) != "" && (input["new_str"] == nil || ok) {
				details["reason"] = "Replace one matching occurrence"
				details["content"] = []any{map[string]any{"type": "diff", "path": path, "oldText": input["old_str"], "newText": value}}
			}
		}
		details["reviewIncomplete"] = details["content"] == nil || !allowedKeys(input, "command", "path", "file_text", "old_str", "new_str", "insert_line", "view_range") ||
			input["insert_line"] != nil || input["view_range"] != nil
	}
	return details
}

func allowedKeys(value map[string]any, keys ...string) bool {
	for key := range value {
		found := false
		for _, allowed := range keys {
			if key == allowed {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func number(value any, minimum float64) bool {
	n, ok := value.(float64)
	return ok && n >= minimum && n <= 9007199254740991 && n == float64(int64(n))
}

func clipped(value string, maximum int) string {
	if len(value) > maximum {
		value = value[:maximum]
	}
	return strings.ToValidUTF8(value, "")
}

func (a *acp) Close() error { return a.p.Close() }
func (a *acp) Wait() error  { return a.p.Wait() }
