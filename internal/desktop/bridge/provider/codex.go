package provider

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

type codexProposal struct {
	turn    string
	changes any
}

type codexAgent struct {
	parent, parentTool, turn, name string
}

type codex struct {
	c                       Config
	p                       *process
	ctx                     context.Context
	mu                      sync.Mutex
	thread, active          string
	selected, current       string
	ready, starting, cancel bool
	choices                 []any
	completed               map[string]bool
	proposals               map[string]*codexProposal
	pending                 map[string]any
	agents                  map[string]codexAgent
}

func startCodex(ctx context.Context, c Config) (Client, error) {
	a := &codex{c: c, ctx: ctx, completed: map[string]bool{}, proposals: map[string]*codexProposal{}, pending: map[string]any{}, agents: map[string]codexAgent{}}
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

func (a *codex) initialize() {
	_, err := a.p.request(a.ctx, "initialize", map[string]any{
		"clientInfo":   map[string]any{"name": "ragflow-desktop-harness", "version": "0.1.0"},
		"capabilities": map[string]any{"experimentalApi": true, "requiredHumanApproval": true},
	}, false)
	if err != nil {
		a.p.failed(err)
		return
	}
	if err = a.p.notify("initialized", nil); err != nil {
		a.p.failed(err)
		return
	}
	options := map[string]any{"approvalPolicy": "on-request", "cwd": a.c.Root, "sandbox": "workspace-write"}
	if a.c.MCP != nil {
		options["config"] = map[string]any{"mcp_servers": map[string]any{"ragflow_session": a.c.MCP}}
	}
	var result map[string]any
	resumed := false
	if a.c.ResumeID != "" {
		options["threadId"], options["excludeTurns"] = a.c.ResumeID, true
		result, err = a.p.request(a.ctx, "thread/resume", options, false)
		delete(options, "threadId")
		delete(options, "excludeTurns")
		if err == nil && text(object(result["thread"])["id"]) != a.c.ResumeID {
			err = errors.New("Codex returned a different thread; the saved session was preserved")
		}
		if err != nil {
			var protocol *protocolError
			if !errors.As(err, &protocol) || (idKey(protocol.Code) != "-32601" &&
				(idKey(protocol.Code) != "-32600" || protocol.Message != "no rollout found for thread id "+a.c.ResumeID)) {
				a.p.failed(err)
				return
			}
		} else {
			resumed = true
		}
	}
	if !resumed {
		options["ephemeral"] = !a.c.Persist || a.c.MCP != nil
		result, err = a.p.request(a.ctx, "thread/start", options, false)
	}
	if err != nil {
		a.p.failed(err)
		return
	}
	thread := text(object(result["thread"])["id"])
	if thread == "" {
		a.p.failed(errors.New("Codex returned no thread ID"))
		return
	}
	a.mu.Lock()
	a.thread, a.current, a.ready = thread, text(result["model"]), true
	a.mu.Unlock()
	emit(a.c, "ready", Event{"provider": "codex", "nativeSessionId": thread, "resumed": resumed,
		"capabilities": map[string]any{"streaming": true, "approval": true, "cancellation": true, "resume": a.c.Persist && a.c.MCP == nil}})
	go a.models(a.ctx)
}

func (a *codex) models(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	choices, cursors := []any{}, map[string]bool{}
	cursor := ""
	var err error
	for {
		params := map[string]any{"limit": 100}
		if cursor != "" {
			params["cursor"] = cursor
		}
		var page map[string]any
		page, err = a.p.request(ctx, "model/list", params, false)
		if err != nil {
			break
		}
		rows, ok := page["data"].([]any)
		if !ok {
			err = errors.New("invalid model catalogue")
			break
		}
		for _, row := range rows {
			model := object(row)
			value := text(model["model"])
			if !truth(model["hidden"]) && value != "" {
				label := text(model["displayName"])
				if label == "" {
					label = value
				}
				choices = append(choices, map[string]any{"value": value, "label": label})
			}
		}
		cursor = text(page["nextCursor"])
		if cursor == "" {
			break
		}
		if cursors[cursor] || len(cursors) >= 10 || len(choices) >= 1000 {
			err = errors.New("model catalogue exceeds the discovery limit")
			break
		}
		cursors[cursor] = true
	}
	a.mu.Lock()
	if err == nil {
		a.choices = choices
	}
	fields := a.modelFields()
	a.mu.Unlock()
	if err != nil {
		fields["error"] = "Could not load Codex models. Retry model discovery."
	}
	emit(a.c, "models", fields)
	return err
}

func (a *codex) modelFields() Event {
	fields := Event{"choices": a.choices, "currentModel": a.current}
	if a.selected != a.current {
		fields["requestedModel"] = a.selected
	}
	return fields
}

func (a *codex) SelectModel(ctx context.Context, model string, refresh bool) error {
	if refresh {
		return a.models(ctx)
	}
	a.mu.Lock()
	a.selected = model
	fields := a.modelFields()
	a.mu.Unlock()
	emit(a.c, "models", fields)
	return nil
}

func (a *codex) Send(ctx context.Context, turnID, value string) error {
	a.mu.Lock()
	if !a.ready || a.thread == "" {
		a.mu.Unlock()
		return errors.New("Codex session is not ready")
	}
	if a.active != "" || a.starting {
		a.mu.Unlock()
		return errors.New("turn already active")
	}
	a.starting = true
	thread, model := a.thread, a.selected
	a.mu.Unlock()
	params := map[string]any{"threadId": thread, "input": []any{map[string]any{"type": "text", "text": value}}}
	if model != "" {
		params["model"] = model
	}
	result, err := a.p.request(ctx, "turn/start", params, false)
	a.mu.Lock()
	if err != nil {
		a.selected = a.current
	} else {
		if model != "" {
			a.current = model
		}
		if a.starting && a.active == "" {
			a.active = text(object(result["turn"])["id"])
		}
	}
	interrupt := a.cancel && a.active != ""
	a.starting, a.cancel = false, false
	fields := a.modelFields()
	a.mu.Unlock()
	emit(a.c, "models", fields)
	if interrupt {
		_ = a.Cancel()
	}
	return err
}

func (a *codex) Cancel() error {
	a.mu.Lock()
	clear(a.proposals)
	thread, turn := a.thread, a.active
	if turn == "" {
		a.cancel = a.starting
		a.mu.Unlock()
		return nil
	}
	a.cancel = false
	a.mu.Unlock()
	go func() {
		_, err := a.p.request(a.ctx, "turn/interrupt", map[string]any{"threadId": thread, "turnId": turn}, false)
		if err != nil {
			a.mu.Lock()
			current := a.active == turn
			a.mu.Unlock()
			if current {
				a.p.failed(errors.New("Codex rejected cancellation; reopen the chat to continue"))
			}
		}
	}()
	return nil
}

func (a *codex) handle(message map[string]any) {
	method, params := text(message["method"]), object(message["params"])
	if id := message["id"]; id != nil {
		switch method {
		case "item/commandExecution/requestApproval", "item/fileChange/requestApproval", "item/permissions/requestApproval":
			a.approval(method, id, params)
		case "item/tool/requestUserInput":
			a.userInput(id, params)
		default:
			_ = a.p.write(map[string]any{"jsonrpc": "2.0", "id": id, "error": map[string]any{"code": -32601, "message": "Unsupported request"}})
		}
		return
	}
	a.mu.Lock()
	active, thread := a.active, a.thread
	threadID := text(params["threadId"])
	agent, isAgent := a.agents[threadID]
	a.mu.Unlock()
	isAgent = isAgent && threadID != thread
	turn := text(params["turnId"])
	if turn == "" {
		turn = active
		if isAgent {
			turn = agent.turn
		}
	}
	switch method {
	case "item/agentMessage/delta":
		if isAgent {
			emit(a.c, "agent_update", Event{"agentId": threadID, "parentAgentId": agent.parent,
				"parentToolId": agent.parentTool, "turnId": turn, "status": "running", "activity": "Writing response"})
		} else if threadID == "" || threadID == thread {
			emit(a.c, "assistant_delta", Event{"text": text(params["delta"]), "turnId": turn, "itemId": params["itemId"]})
		}
	case "item/started", "item/completed":
		if threadID != "" && threadID != thread && !isAgent {
			return
		}
		item := object(params["item"])
		kind, itemID := text(item["type"]), text(item["id"])
		a.mu.Lock()
		if kind == "fileChange" && method == "item/started" && text(params["threadId"]) == thread && itemID != "" && (len(a.proposals) < 32 || a.proposals[itemID] != nil) {
			var changes any
			rows := array(item["changes"])
			valid := len(rows) > 0 && len(rows) <= 32 && bounded(rows, 64*1024)
			for _, row := range rows {
				change := object(row)
				if text(change["path"]) == "" || text(change["diff"]) == "" {
					valid = false
				}
			}
			if valid {
				changes = rows
			}
			a.proposals[itemID] = &codexProposal{turn: turn, changes: changes}
		}
		if method == "item/completed" {
			if !isAgent {
				delete(a.proposals, itemID)
			}
		}
		a.mu.Unlock()
		if kind == "collabAgentToolCall" {
			status := "running"
			if method == "item/completed" {
				status = codexAgentCallStatus(text(item["status"]))
			}
			states := object(item["agentsStates"])
			for _, value := range array(item["receiverThreadIds"]) {
				id := text(value)
				if id == "" || len(id) > 1024 {
					continue
				}
				state := object(states[id])
				childStatus := status
				if text(state["status"]) != "" {
					childStatus = codexAgentStatus(text(state["status"]))
				}
				fields := Event{"agentId": id, "parentToolId": itemID, "status": childStatus, "turnId": turn}
				if threadID != thread {
					fields["parentAgentId"] = threadID
				}
				if role := text(item["tool"]); role != "" {
					fields["name"] = role
				}
				if message := text(state["message"]); message != "" && len(message) <= 500 {
					fields["activity"] = message
				}
				a.mu.Lock()
				if len(a.agents) < 64 || a.agents[id].turn != "" {
					a.agents[id] = codexAgent{parent: threadID, parentTool: itemID, turn: turn, name: text(fields["name"])}
				}
				a.mu.Unlock()
				emit(a.c, "agent_update", fields)
			}
		}
		if kind == "subAgentActivity" {
			id := text(item["agentThreadId"])
			if id != "" {
				name := filepath.Base(text(item["agentPath"]))
				status := "running"
				switch text(item["kind"]) {
				case "interrupted":
					status = "interrupted"
				case "completed":
					status = "completed"
				}
				fields := Event{"agentId": id, "status": status, "turnId": turn, "parentAgentId": threadID, "parentToolId": itemID}
				if name != "." && name != "" {
					fields["name"] = name
				}
				a.mu.Lock()
				if len(a.agents) < 64 || a.agents[id].turn != "" {
					a.agents[id] = codexAgent{parent: threadID, parentTool: itemID, turn: turn, name: name}
				}
				a.mu.Unlock()
				emit(a.c, "agent_update", fields)
			}
		}
		if method == "item/completed" {
			if !isAgent {
				a.complete(item, turn)
			}
		}
		if contains([]any{"commandExecution", "fileChange", "mcpToolCall", "dynamicToolCall", "webSearch", "collabAgentToolCall"}, kind) {
			event, status := "tool_started", "running"
			if method == "item/completed" {
				event, status = "tool_update", "completed"
			}
			if text(item["status"]) != "" {
				status = text(item["status"])
			}
			tool := text(item["tool"])
			if kind == "collabAgentToolCall" {
				tool = "Agent delegation"
			}
			if tool == "" {
				tool = kind
			}
			fields := Event{"itemId": itemID, "turnId": turn, "tool": tool, "status": status}
			if isAgent {
				fields["agentId"], fields["parentAgentId"], fields["parentToolId"] = threadID, agent.parent, agent.parentTool
			}
			if kind == "commandExecution" {
				if code, ok := item["exitCode"].(float64); ok && code == math.Trunc(code) && code >= math.MinInt32 && code <= math.MaxInt32 {
					fields["exitCode"] = int64(code)
				}
				if duration, ok := item["durationMs"].(float64); ok && duration >= 0 && duration <= 1<<53-1 {
					fields["durationMs"] = duration
				}
			}
			emit(a.c, event, fields)
		}
	case "item/mcpToolCall/progress":
		fields := Event{"itemId": params["itemId"], "turnId": turn, "status": "running"}
		if isAgent {
			fields["agentId"], fields["parentAgentId"], fields["parentToolId"] = threadID, agent.parent, agent.parentTool
		}
		emit(a.c, "tool_update", fields)
	case "turn/started":
		if isAgent {
			emit(a.c, "agent_update", Event{"agentId": threadID, "parentAgentId": agent.parent, "parentToolId": agent.parentTool,
				"turnId": turn, "status": "running", "activity": "Working"})
			return
		}
		if threadID != "" && threadID != thread {
			return
		}
		a.mu.Lock()
		clear(a.completed)
		a.active = text(object(params["turn"])["id"])
		active, interrupt := a.active, a.cancel
		a.mu.Unlock()
		emit(a.c, "turn_started", Event{"turnId": active})
		if interrupt {
			_ = a.Cancel()
		}
	case "turn/completed":
		if isAgent {
			status := codexAgentTurnStatus(text(object(params["turn"])["status"]))
			emit(a.c, "agent_update", Event{"agentId": threadID, "parentAgentId": agent.parent, "parentToolId": agent.parentTool,
				"turnId": turn, "status": status, "activity": "Turn " + status})
			return
		}
		if threadID != "" && threadID != thread {
			return
		}
		value := object(params["turn"])
		if text(value["id"]) != "" {
			turn = text(value["id"])
		}
		a.mu.Lock()
		if a.active != "" && a.active != turn {
			a.mu.Unlock()
			return
		}
		a.active, a.starting, a.cancel = "", false, false
		clear(a.proposals)
		a.mu.Unlock()
		for _, item := range array(value["items"]) {
			a.complete(object(item), turn)
		}
		fields := Event{"turnId": turn, "status": value["status"]}
		if value["error"] != nil {
			fields["error"], fields["recovery"] = codexError(value)
		}
		emit(a.c, "turn_completed", fields)
	case "error":
		if isAgent {
			emit(a.c, "agent_update", Event{"agentId": threadID, "parentAgentId": agent.parent,
				"parentToolId": agent.parentTool, "turnId": turn, "status": "failed", "activity": "Agent error"})
			return
		}
		if threadID != "" && threadID != thread {
			return
		}
		failure, recovery := codexError(params)
		emit(a.c, "provider_error", Event{"error": failure, "recovery": recovery})
	case "thread/started":
		emit(a.c, "native_thread_started", Event{"nativeSessionId": object(params["thread"])["id"]})
	case "serverRequest/resolved":
		a.mu.Lock()
		resolved := []string{}
		for requestID, native := range a.pending {
			if idKey(native) == idKey(params["requestId"]) {
				delete(a.pending, requestID)
				resolved = append(resolved, requestID)
			}
		}
		a.mu.Unlock()
		for _, requestID := range resolved {
			emit(a.c, "request_resolved", Event{"requestId": requestID})
		}
	default:
		emit(a.c, "protocol_event", Event{"method": method})
	}
}

func codexAgentCallStatus(status string) string {
	switch status {
	case "completed":
		return "completed"
	case "failed":
		return "failed"
	case "interrupted":
		return "interrupted"
	default:
		return "running"
	}
}

func codexAgentStatus(status string) string {
	switch status {
	case "pendingInit":
		return "pending"
	case "running":
		return "running"
	case "interrupted":
		return "interrupted"
	case "completed":
		return "completed"
	case "errored":
		return "failed"
	case "shutdown":
		return "cancelled"
	case "notFound":
		return "unknown"
	default:
		return "running"
	}
}

func codexAgentTurnStatus(status string) string {
	switch status {
	case "completed":
		return "completed"
	case "failed":
		return "failed"
	case "interrupted":
		return "interrupted"
	default:
		return "running"
	}
}

func (a *codex) complete(item map[string]any, turn string) {
	id, value := text(item["id"]), text(item["text"])
	if item["type"] != "agentMessage" || value == "" {
		return
	}
	a.mu.Lock()
	if a.completed[id] {
		a.mu.Unlock()
		return
	}
	a.completed[id] = true
	a.mu.Unlock()
	emit(a.c, "assistant_message", Event{"text": value, "itemId": id, "turnId": turn})
}

func codexError(params map[string]any) (map[string]any, string) {
	value := object(params["error"])
	message := text(value["message"])
	if message == "" {
		message = "Codex provider error"
	}
	recovery := Recovery(errors.New(fmt.Sprint(value["codexErrorInfo"], " ", message)))
	if truth(params["willRetry"]) {
		recovery = "retrying"
	}
	if len(message) > 500 {
		message = message[:500]
	}
	return map[string]any{"message": message, "code": value["codexErrorInfo"], "willRetry": truth(params["willRetry"])}, recovery
}

func (a *codex) approval(method string, id any, params map[string]any) {
	requestID, itemID := opaqueID(), text(params["itemId"])
	permissions, fileChange := method == "item/permissions/requestApproval", method == "item/fileChange/requestApproval"
	a.mu.Lock()
	proposal := a.proposals[itemID]
	var changes any
	if fileChange && proposal != nil && text(params["threadId"]) == a.thread && text(params["turnId"]) != "" && proposal.turn == text(params["turnId"]) {
		changes = proposal.changes
	}
	a.pending[requestID] = id
	a.mu.Unlock()
	incomplete := text(params["command"]) == "" && params["networkApprovalContext"] == nil
	if fileChange {
		incomplete = changes == nil
	} else if permissions {
		incomplete = len(object(params["permissions"])) == 0
	}
	choices := []any{}
	for _, choice := range []string{"accept", "decline", "cancel"} {
		if choice == "cancel" && permissions {
			continue
		}
		if supplied, ok := params["availableDecisions"]; ok && !contains(array(supplied), choice) {
			continue
		}
		if choice == "accept" && (params["grantRoot"] != nil || incomplete) {
			continue
		}
		choices = append(choices, choice)
	}
	respond := func(decision any) error {
		a.mu.Lock()
		defer a.mu.Unlock()
		if _, exists := a.pending[requestID]; !exists {
			return errors.New("request already resolved")
		}
		if !contains(choices, decision) {
			return errors.New("unsupported approval choice")
		}
		if decision == "accept" && fileChange && a.proposals[itemID] != proposal {
			return errors.New("the file proposal has changed")
		}
		result := map[string]any{"decision": decision}
		if permissions {
			granted := map[string]any{}
			if decision == "accept" {
				granted = object(params["permissions"])
			}
			result = map[string]any{"permissions": granted, "scope": "turn"}
		}
		if err := a.p.respond(id, result); err != nil {
			return err
		}
		delete(a.pending, requestID)
		delete(a.proposals, itemID)
		return nil
	}
	deny := func() error {
		a.mu.Lock()
		delete(a.pending, requestID)
		delete(a.proposals, itemID)
		a.mu.Unlock()
		if permissions {
			return a.p.respond(id, map[string]any{"permissions": map[string]any{}, "scope": "turn"})
		}
		return a.p.respond(id, map[string]any{"decision": "cancel"})
	}
	details := map[string]any{"availableDecisions": choices, "changes": changes, "reviewIncomplete": incomplete}
	for _, key := range []string{"command", "cwd", "reason", "kind", "grantRoot", "itemId", "permissions", "networkApprovalContext"} {
		if value, ok := params[key]; ok {
			details[key] = value
		}
	}
	if details["permissions"] == nil {
		details["permissions"] = params["additionalPermissions"]
	}
	emit(a.c, "approval_request", Event{"requestId": requestID, "nativeMethod": method, "turnId": params["turnId"], "itemId": itemID, "params": details, "respond": respond, "deny": deny})
}

func (a *codex) userInput(id any, params map[string]any) {
	questions := array(params["questions"])
	if len(questions) == 0 || len(questions) > 32 {
		_ = a.p.respond(id, map[string]any{"answers": map[string]any{}})
		return
	}
	for _, value := range questions {
		q := object(value)
		if truth(q["isSecret"]) || text(q["id"]) == "" {
			_ = a.p.respond(id, map[string]any{"answers": map[string]any{}})
			emit(a.c, "error", Event{"error": "Secret or invalid input requires the native harness."})
			return
		}
	}
	requestID := opaqueID()
	a.mu.Lock()
	a.pending[requestID] = id
	a.mu.Unlock()
	respond := func(value any) error {
		values, answers := object(value), map[string]any{}
		for _, question := range questions {
			q := object(question)
			answer := text(values[text(q["id"])])
			if strings.TrimSpace(answer) == "" {
				return errors.New("invalid or missing answer")
			}
			options := array(q["options"])
			valid := len(options) == 0 || truth(q["isOther"])
			for _, option := range options {
				if object(option)["label"] == answer {
					valid = true
				}
			}
			if !valid {
				return errors.New("invalid or missing answer")
			}
			answers[text(q["id"])] = map[string]any{"answers": []any{answer}}
		}
		a.mu.Lock()
		defer a.mu.Unlock()
		if a.pending[requestID] == nil {
			return errors.New("request already resolved")
		}
		if err := a.p.respond(id, map[string]any{"answers": answers}); err != nil {
			return err
		}
		delete(a.pending, requestID)
		return nil
	}
	deny := func() error {
		a.mu.Lock()
		delete(a.pending, requestID)
		a.mu.Unlock()
		return a.p.respond(id, map[string]any{"answers": map[string]any{}})
	}
	emit(a.c, "user_input_request", Event{"requestId": requestID, "questions": questions, "turnId": params["turnId"], "respond": respond, "deny": deny})
}

func (a *codex) Close() error { return a.p.Close() }
func (a *codex) Wait() error  { return a.p.Wait() }
