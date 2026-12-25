package bridge

import (
	"context"
	"crypto/subtle"
	"encoding/json"
	"net"
	"net/http"
	"strconv"
	"strings"
)

func (b *Bridge) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/dev/workspace" {
		b.checkWorkspace(w, r)
		return
	}
	parts := strings.Split(strings.TrimPrefix(r.URL.Path, "/"), "/")
	if r.Method == "POST" && mcpSessionPath.MatchString(r.URL.Path) {
		b.handleMCP(w, r, parts[2])
		return
	}
	d := b.authorize(w, r)
	if d == nil {
		return
	}
	if len(parts) < 2 || parts[0] != "v1" {
		fail(w, 404, "Unknown route")
		return
	}
	switch parts[1] {
	case "providers":
		if r.Method == "GET" && len(parts) == 2 {
			writeJSON(w, 200, b.discovery(r.Context(), d))
			return
		}
	case "devices":
		b.handleDevices(w, r, d)
		return
	case "chats":
		b.handleChats(w, r, d, parts)
		return
	case "memory":
		if !d.workspace {
			fail(w, 403, "Workspace access required")
			return
		}
		b.memory.ServeHTTP(w, r)
		return
	case "approval-inbox":
		if !d.local && r.Method == "GET" && len(parts) == 2 {
			writeJSON(w, 200, b.inbox(d))
			return
		}
		if !d.local && r.Method == "POST" && len(parts) == 3 {
			var body struct{ Decision any }
			r.Body = http.MaxBytesReader(w, r.Body, 16<<10)
			if decode(r, &body) != nil {
				fail(w, 400, "Invalid decision")
				return
			}
			if err := b.respondDelegated(d, parts[2], body.Decision); err != nil {
				fail(w, 409, err.Error())
				return
			}
			w.WriteHeader(204)
			return
		}
	case "reattach":
		if r.Method == "POST" && len(parts) == 2 {
			b.reattach(w, r, d)
			return
		}
	case "sessions":
		if len(parts) == 2 && r.Method == "POST" {
			var opts sessionOptions
			if decode(r, &opts) != nil {
				fail(w, 400, "Invalid session options")
				return
			}
			reply, err := b.open(d, opts, nil, false)
			if err != nil {
				fail(w, 400, err.Error())
				return
			}
			writeJSON(w, 201, reply)
			return
		}
		if len(parts) >= 3 {
			s := b.get(parts[2])
			if s == nil {
				fail(w, 404, "Session not found")
				return
			}
			s.handle(w, r, d, parts[3:])
			return
		}
	}
	fail(w, 404, "Unknown route")
}

func (b *Bridge) reattach(w http.ResponseWriter, r *http.Request, d *device) {
	var body struct{ SessionID, AttachKey string }
	if !d.workspace {
		fail(w, 403, "Workspace access required")
		return
	}
	if decode(r, &body) != nil {
		fail(w, 400, "Invalid attachment")
		return
	}
	s := b.get(body.SessionID)
	if s != nil {
		s.mu.Lock()
		defer s.mu.Unlock()
		if !s.stopping && s.owner.workspace && s.attachKey != "" && secureEqual(body.AttachKey, s.attachKey) && s.owner.origin == d.origin && s.owner.address == d.address && b.valid(s.owner) && b.valid(d) && s.events.available(0) == 200 {
			if s.streams > 0 {
				fail(w, 425, "The previous window is still attached.")
				return
			}
			s.owner = d
			s.detachTimer()
			writeJSON(w, 200, s.attachment())
			return
		}
	}
	fail(w, 409, "Live chat unavailable. Reopen saved chats from history.")
}

func (s *session) handle(w http.ResponseWriter, r *http.Request, d *device, path []string) {
	s.mu.Lock()
	allowed := s.owner == d && s.bridge.valid(d)
	s.mu.Unlock()
	if !allowed {
		fail(w, 404, "Session not found")
		return
	}
	if len(path) == 0 {
		switch r.Method {
		case "DELETE":
			s.mu.Lock()
			if s.owner != d {
				s.mu.Unlock()
				fail(w, 403, "Reconnect to the bridge")
				return
			}
			s.stopLocked()
			s.mu.Unlock()
			<-s.closed
			if s.saveError != "" {
				writeJSON(w, 500, object{"error": s.saveError, "closed": true})
				return
			}
			w.WriteHeader(204)
			return
		case "GET":
			s.mu.Lock()
			state := "starting"
			if s.ready {
				state = "ready"
			}
			if s.stopping {
				state = "completed"
			}
			s.mu.Unlock()
			writeJSON(w, 200, object{"sessionId": s.id, "provider": s.provider, "generation": s.generation, "state": state})
			return
		}
	}
	if len(path) == 2 && path[0] == "submissions" && r.Method == "GET" {
		s.mu.Lock()
		state := "unknown"
		if receipt := s.receipts[path[1]]; receipt != nil {
			state = receipt.state
		}
		s.mu.Unlock()
		writeJSON(w, 200, object{"state": state})
		return
	}
	if len(path) != 1 {
		fail(w, 404, "Unknown session action")
		return
	}
	switch r.Method + " " + path[0] {
	case "GET events":
		s.stream(w, r, d)
	case "GET changes":
		s.mu.Lock()
		if !d.workspace || s.owner != d || s.activity == nil {
			s.mu.Unlock()
			fail(w, 403, "Workspace access required")
			return
		}
		report := s.report()
		valid := s.bridge.valid(d)
		s.mu.Unlock()
		if !valid {
			fail(w, 403, "Reconnect to the bridge")
			return
		}
		writeJSON(w, 200, report)
	case "GET approval-device", "PUT approval-device":
		s.bridge.handleGrant(w, r, s, d)
	case "POST input":
		var body input
		if decode(r, &body) != nil {
			fail(w, 400, "Invalid input")
			return
		}
		code, reply := s.submit(d, body)
		writeJSON(w, code, reply)
	case "POST model":
		var body struct {
			Model   string
			Refresh bool
		}
		if decode(r, &body) != nil {
			fail(w, 400, "Invalid model selection")
			return
		}
		code, reply := s.selectModel(d, body.Model, body.Refresh)
		writeJSON(w, code, reply)
	case "POST cancel":
		s.interrupt(d)
		w.WriteHeader(204)
	case "POST approval", "POST user-input":
		var body struct {
			RequestID string
			Decision  any
			Answers   object
			Capture   bool
		}
		if decode(r, &body) != nil {
			fail(w, 400, "Invalid response")
			return
		}
		kind, value := "approval", body.Decision
		if path[0] == "user-input" {
			kind, value = "user_input", body.Answers
		}
		if err := s.answer(d, kind, body.RequestID, value, body.Capture); err != nil {
			fail(w, 409, err.Error())
			return
		}
		w.WriteHeader(204)
	default:
		fail(w, 404, "Unknown session action")
	}
}

func (s *session) stream(w http.ResponseWriter, r *http.Request, d *device) {
	var since int
	if raw := r.URL.Query().Get("since"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil {
			fail(w, 400, "Invalid event cursor")
			return
		}
		since = n
	}
	s.mu.Lock()
	if s.owner != d || !s.bridge.valid(d) {
		s.mu.Unlock()
		fail(w, 403, "Reconnect to the bridge")
		return
	}
	if status := s.events.available(since); status != 200 {
		s.mu.Unlock()
		fail(w, status, "Event cursor unavailable")
		return
	}
	s.attached = true
	s.streams++
	s.detachTimer()
	s.mu.Unlock()
	defer func() { s.mu.Lock(); s.streams--; s.detachTimer(); s.mu.Unlock() }()
	s.events.stream(w, r, since)
}

func (b *Bridge) handleMCP(w http.ResponseWriter, r *http.Request, id string) {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	session := b.get(id)
	if err != nil || r.Method != http.MethodPost || host != "127.0.0.1" || len(r.Header.Values("Origin")) != 0 || session == nil {
		fail(w, http.StatusForbidden, "Bridge access denied")
		return
	}
	session.mu.Lock()
	scoped, owner, stopping := session.scope, session.owner, session.stopping
	session.mu.Unlock()
	if scoped == nil || owner == nil || !owner.workspace || stopping || scoped.ctx.Err() != nil ||
		!b.valid(owner) || subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+scoped.capability)) != 1 {
		fail(w, http.StatusForbidden, "Bridge access denied")
		return
	}
	var message json.RawMessage
	if err := decode(r, &message); err != nil {
		fail(w, http.StatusBadRequest, "Invalid MCP request")
		return
	}
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	stop := context.AfterFunc(scoped.ctx, cancel)
	defer stop()
	reply := scoped.dispatch(ctx, message)
	session.mu.Lock()
	active := !session.stopping && session.scope == scoped && scoped.ctx.Err() == nil
	session.mu.Unlock()
	if !active || !b.valid(owner) {
		fail(w, http.StatusForbidden, "Bridge access denied")
		return
	}
	writeJSON(w, http.StatusOK, reply)
}
