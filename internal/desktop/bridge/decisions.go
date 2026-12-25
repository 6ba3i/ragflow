package bridge

import (
	"errors"
	"time"

	"ragflow/internal/desktop/bridge/changes"
)

func (s *session) registerRequest(event object) {
	id, _ := event["requestId"].(string)
	respond, _ := event["respond"].(func(any) error)
	deny, _ := event["deny"].(func() error)
	delete(event, "respond")
	delete(event, "deny")
	if id == "" || respond == nil || deny == nil || s.pending[id] != nil {
		s.failLocked("Invalid provider request", "interrupted")
		return
	}
	if s.turn == "" || s.cancelling || len(s.pending) >= 32 {
		if err := deny(); err != nil {
			s.failLocked("Cannot decline pending request", "interrupted")
		}
		return
	}
	p := &request{kind: "approval", turn: s.turn, event: event, expires: time.Now().Add(10 * time.Minute), respond: respond, deny: deny}
	if event["type"] == "user_input_request" {
		p.kind = "user_input"
	} else if s.activity != nil {
		params, _ := event["params"].(object)
		targets := changes.Review(s.root, params)
		s.targets[id] = targets
		if paths := targets.Paths(); len(paths) > 0 && params["reviewIncomplete"] != true {
			params["capturePaths"] = paths
			params["saveChanges"] = s.chat != nil
		}
	}
	s.pending[id] = p
	event["expiresAt"] = p.expires.UnixMilli()
	p.timer = time.AfterFunc(time.Until(p.expires), func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.pending[id] != p || s.stopping {
			return
		}
		if p.deny() != nil {
			s.failLocked("Cannot expire pending request", "interrupted")
		}
		s.resolve(id, "expired")
	})
	s.emitLocked(event)
}

func (s *session) removeRequest(id string) {
	s.pending[id].timer.Stop()
	delete(s.pending, id)
	delete(s.targets, id)
}

func (s *session) resolve(id, status string) {
	p := s.pending[id]
	s.removeRequest(id)
	event := object{"type": "request_resolved", "requestId": id, "kind": p.kind, "status": status, "itemId": p.event["itemId"]}
	s.emitLocked(event)
	s.record(event)
}

func (s *session) clearPending(deny bool) {
	for id, p := range s.pending {
		if deny && p.deny() != nil {
			s.failLocked("Cannot cancel pending request", "interrupted")
		}
		if s.stopping {
			s.removeRequest(id)
		} else {
			s.resolve(id, "cancelled")
		}
	}
}

func (s *session) answer(d *device, kind, id string, value any, capture bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.pending[id]
	valid := func() bool {
		return p != nil && s.pending[id] == p && p.kind == kind && p.turn == s.turn && time.Now().Before(p.expires) &&
			!s.stopping && !s.cancelling && s.bridge.valid(d) && (s.owner == d || kind == "approval" && s.delegated(d))
	}
	expired := errors.New("request expired or already answered")
	if !valid() {
		return expired
	}
	status, err := p.decision(value)
	if err != nil {
		return err
	}
	var before *changes.Snapshot
	targets := s.targets[id]
	if status == "approved" && capture && d.workspace && d == s.owner && targets != nil && len(targets.Paths()) > 0 {
		s.mu.Unlock()
		before = targets.Capture()
		s.mu.Lock()
		// Another device may answer, or the original turn may end, during capture.
		if !valid() {
			return expired
		}
	}
	if err = p.respond(value); err != nil {
		return errors.New("provider rejected the response")
	}
	if status == "approved" && s.activity != nil && targets != nil {
		s.activity.Approve(p.event, targets, before)
	}
	s.resolve(id, status)
	return nil
}
