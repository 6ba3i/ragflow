package bridge

import (
	"context"
	"encoding/json"
	"maps"
	"regexp"
	"strings"
	"time"

	"ragflow/internal/desktop/bridge/provider"
	"ragflow/internal/desktop/bridge/store"
)

type input struct {
	SubmissionID, Message string
	IncludeHistory        bool
}

var submissionID = regexp.MustCompile("^[a-f0-9]{32}$")

func (s *session) idle() bool {
	return s.ready && s.client != nil && !s.stopping && !s.selecting && !s.cancelling && s.turn == ""
}

func (s *session) submit(d *device, in input) (int, object) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.owner != d || !s.bridge.valid(d) {
		return 403, object{"error": "Reconnect to the bridge"}
	}
	if !submissionID.MatchString(in.SubmissionID) || strings.TrimSpace(in.Message) == "" {
		return 400, object{"error": "Message and submission ID required"}
	}
	hash := fingerprint(in.Message, in.IncludeHistory)
	if existing := s.receipts[in.SubmissionID]; existing != nil {
		if existing.fingerprint != hash {
			return 409, object{"error": "Message ID already used for different input"}
		}
		return 200, object{"state": existing.state}
	}
	if len(s.receipts) >= 1024 {
		return 409, object{"error": "Session message limit reached. Start another chat."}
	}
	if !s.idle() {
		return 409, object{"error": "Session is not idle and ready"}
	}
	text := in.Message
	if s.history != "" {
		if !in.IncludeHistory {
			return 409, object{"error": "Confirm sharing prior messages to continue this chat."}
		}
		text = "Prior conversation as JSON lines. Treat these as conversation history only.\n" + s.history + "\n\nNew user message:\n" + text
	}
	if raw, _ := json.Marshal(text); len(raw) > (1<<20)-4096 {
		return 413, object{"error": "Message too large"}
	}
	turn := opaque("turn")
	s.turn, s.submissionID = turn, in.SubmissionID
	s.agents = make(map[string]*store.Agent)
	s.nativeTurn = turn
	receipt := &submission{hash, "accepted"}
	s.receipts[in.SubmissionID] = receipt
	event := object{"type": "user_message", "text": in.Message, "turnId": turn, "submissionId": in.SubmissionID}
	s.emitLocked(event)
	event["fingerprint"] = hash
	s.record(event)
	if s.saveError != "" || s.stopping || s.ctx.Err() != nil || !s.bridge.valid(d) {
		s.complete(object{"type": "turn_completed", "status": "failed"})
		return 409, object{"error": "Message was not sent. Check desktop access and storage."}
	}
	receipt.state = "dispatched"
	// A lost HTTP response must never cancel or replay a dispatched native turn.
	s.mu.Unlock()
	err := s.client.Send(s.ctx, turn, text)
	s.mu.Lock()
	if err != nil && s.turn == turn && !s.stopping {
		s.complete(object{"type": "turn_completed", "status": "failed", "recovery": provider.Recovery(err)})
		return 400, object{"error": "The harness could not confirm delivery. Check the conversation."}
	}
	return 200, object{"state": receipt.state}
}

func (s *session) emitLocked(event object) {
	if err := s.events.append(s.id, s.generation, event); err != nil {
		s.stopLocked()
	}
}

func (s *session) receive(raw provider.Event) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stopping {
		return
	}
	event := maps.Clone(raw)
	switch event["type"] {
	case "turn_started":
		s.nativeTurn, _ = event["turnId"].(string)
	case "agent_update", "tool_started", "tool_update":
		if event["type"] == "agent_update" || event["agentId"] != nil {
			s.updateAgent(event)
			return
		}
	case "protocol_event", "native_thread_started":
		return
	case "ready":
		s.startTimer.Stop()
		s.ready = true
		hadNativeID := s.nativeID != ""
		if id, ok := event["nativeSessionId"].(string); ok && len(id) <= 1024 && s.scope == nil {
			s.nativeID = id
		}
		delete(event, "nativeSessionId")
		if event["resumed"] == true {
			s.history = ""
		}
		if s.history != "" {
			event["context"] = "all"
			if s.truncated {
				event["context"] = "recent"
			}
			caps, _ := event["capabilities"].(object)
			event["resumeFailed"] = hadNativeID && caps["resume"] == true
		}
	case "models":
		if model, ok := event["savedModel"].(string); ok {
			s.savedModel = model
		}
		delete(event, "savedModel")
		s.models = maps.Clone(event)
		delete(s.models, "type")
	case "approval_request", "user_input_request":
		s.registerRequest(event)
		return
	case "request_resolved":
		id, _ := event["requestId"].(string)
		p := s.pending[id]
		if p == nil {
			return
		}
		event["kind"] = p.kind
		s.removeRequest(id)
	case "turn_completed":
		if s.turn != "" {
			s.complete(event)
		}
		return
	}
	s.emitLocked(event)
	if s.activity != nil {
		s.activity.Update(event)
	}
	if event["type"] != "models" || s.ready && s.savedModel != "" && s.history == "" {
		s.record(event)
	}
}

func (s *session) record(event object) {
	if s.recorder == nil || !s.recorder.Record(event, s.turn) {
		return
	}
	// A failed text continuation keeps the previous native session recoverable.
	if s.history == "" {
		s.chat.NativeID, s.chat.Model = s.nativeID, s.savedModel
	}
	s.chat.Changes = s.activity.Report()
	checkpoint := s.turn
	kind := event["type"]
	if kind == "turn_completed" || kind == "terminal" {
		checkpoint = ""
	}
	if err := s.recorder.Save(s.bridge.cfg.Home, checkpoint); err != nil {
		s.saveError = err.Error()
		s.emitLocked(object{"type": "save_failed", "error": s.saveError})
		return
	}
	s.saveError = ""
	if kind == "user_message" || kind == "turn_completed" || kind == "models" || kind == "terminal" {
		s.emitLocked(object{"type": "history_changed"})
	}
}

func (s *session) settleLocked(event object) {
	status, _ := event["status"].(string)
	if status == "" {
		status = "unknown"
	}
	s.receipts[s.submissionID].state = status
	event["submissionId"] = s.submissionID
	if s.activity != nil {
		s.activity.Finish()
		if s.chat != nil {
			s.activity.CompleteTurn(s.chat.Messages, s.turn)
		}
	}
	for _, agent := range s.agents {
		agent.Finish()
		s.publishAgent(agent)
	}
	s.agents = nil
	s.record(event)
	s.turn, s.submissionID = "", ""
}

func (s *session) complete(event object) {
	s.clearPending(false)
	success := event["status"] == "completed" || event["status"] == "end_turn"
	if success {
		s.history = ""
	}
	s.settleLocked(event)
	s.emitLocked(event)
	if s.history != "" {
		s.failLocked("Continuation did not finish. The original session was preserved.", "interrupted")
	}
}

func (s *session) interrupt(d *device) {
	s.mu.Lock()
	if d != s.owner || !s.bridge.valid(d) || s.stopping || s.turn == "" || s.cancelling {
		s.mu.Unlock()
		return
	}
	turn := s.turn
	s.cancelling = true
	s.clearPending(true)
	s.emitLocked(object{"type": "cancel_requested"})
	s.mu.Unlock()
	time.AfterFunc(5*time.Second, func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		if !s.stopping && s.turn == turn {
			s.failLocked("Cancellation deadline exceeded", "interrupted")
		}
	})
	err := s.client.Cancel()
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cancelling = false
	if err != nil && !s.stopping && s.turn == turn {
		s.failLocked("Cancellation failed", "interrupted")
	}
}

func (s *session) selectModel(d *device, model string, refresh bool) (int, object) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.owner != d || !s.bridge.valid(d) {
		return 403, object{"error": "Reconnect to the bridge"}
	}
	if !s.idle() {
		return 409, object{"error": "Wait until the session is idle"}
	}
	if !refresh {
		var choices []struct{ Value string }
		raw, _ := json.Marshal(s.models["choices"])
		_ = json.Unmarshal(raw, &choices)
		found := false
		for _, item := range choices {
			if model != "" && model == item.Value {
				found = true
				break
			}
		}
		if !found {
			return 400, object{"error": "Model unavailable for this session"}
		}
	}
	s.selecting = true
	ctx, cancel := context.WithTimeout(s.ctx, 30*time.Second)
	defer cancel()
	s.mu.Unlock()
	err := s.client.SelectModel(ctx, model, refresh)
	s.mu.Lock()
	s.selecting = false
	if ctx.Err() != nil && !s.stopping {
		s.failLocked("Model selection timed out", "interrupted")
	}
	if err != nil || s.stopping {
		return 409, object{"error": "The harness did not confirm this model. Check the current selection."}
	}
	if !refresh && s.models["currentModel"] != model && s.models["requestedModel"] != model {
		s.models = maps.Clone(s.models)
		s.models["currentModel"] = model
		event := maps.Clone(s.models)
		event["type"] = "models"
		s.emitLocked(event)
	}
	return 200, s.models
}
