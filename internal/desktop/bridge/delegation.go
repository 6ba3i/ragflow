package bridge

import (
	"errors"
	"net/http"
	"time"
)

func (s *session) delegated(d *device) bool {
	if s.stopping || !s.bridge.valid(s.owner) || !s.bridge.valid(s.delegate) ||
		s.delegate.local || !time.Now().Before(s.grantExpires) {
		s.delegate = nil
		s.grantExpires = time.Time{}
		return false
	}
	return s.delegate == d && !d.local
}

func (s *session) pendingApproval(p *request) bool {
	return p != nil && !s.cancelling && p.kind == "approval" &&
		p.turn == s.turn && time.Now().Before(p.expires)
}

func (b *Bridge) inbox(d *device) any {
	items := []object{}
	if !b.valid(d) || d.local {
		return object{"approvals": items}
	}
	for _, s := range b.all() {
		s.mu.Lock()
		if s.delegated(d) {
			for id, p := range s.pending {
				if !s.pendingApproval(p) {
					continue
				}
				params := object{}
				if original, ok := p.event["params"].(object); ok {
					for key, value := range original {
						if key != "capturePaths" && key != "saveChanges" {
							params[key] = value
						}
					}
				}
				items = append(items, object{
					"requestId": id, "provider": s.provider,
					"event": object{"requestId": id, "nativeMethod": p.event["nativeMethod"],
						"params": params, "expiresAt": p.expires.UnixMilli()},
				})
				if len(items) == 16 {
					break
				}
			}
		}
		s.mu.Unlock()
		if len(items) == 16 {
			break
		}
	}
	return object{"approvals": items}
}

func (b *Bridge) respondDelegated(d *device, requestID string, decision any) error {
	for _, s := range b.all() {
		s.mu.Lock()
		allowed := s.delegated(d) && s.pendingApproval(s.pending[requestID])
		s.mu.Unlock()
		if allowed {
			return s.answer(d, "approval", requestID, decision, false)
		}
	}
	return errors.New("Approval expired, revoked, or already answered")
}

func (b *Bridge) handleGrant(w http.ResponseWriter, r *http.Request, s *session, d *device) {
	if r.Method != http.MethodGet && r.Method != http.MethodPut {
		fail(w, http.StatusNotFound, "Unknown approval device action")
		return
	}
	var payload struct {
		DeviceID *string `json:"deviceId"`
	}
	if r.Method == http.MethodPut {
		if err := decode(r, &payload); err != nil || payload.DeviceID == nil {
			fail(w, http.StatusBadRequest, "Select a currently paired remote device")
			return
		}
	}
	s.mu.Lock()
	if !b.valid(d) || !d.workspace || d.approvalOnly || s.owner != d || s.stopping {
		s.mu.Unlock()
		fail(w, http.StatusForbidden, "Only the chat owner can delegate approvals")
		return
	}
	if r.Method == http.MethodPut {
		var target *device
		if *payload.DeviceID != "" {
			target = b.lookup(*payload.DeviceID)
			if !b.valid(target) || target.local || target == d {
				s.mu.Unlock()
				fail(w, http.StatusBadRequest, "Select a currently paired remote device")
				return
			}
		}
		s.delegate = target
		s.grantExpires = time.Time{}
		if target != nil {
			s.grantExpires = d.expires
			if target.expires.Before(s.grantExpires) {
				s.grantExpires = target.expires
			}
		}
	}
	result := object{"deviceId": "", "expires": 0}
	if s.delegated(s.delegate) {
		result["deviceId"] = s.delegate.id
		result["expires"] = s.grantExpires.UnixMilli()
	}
	s.mu.Unlock()
	writeJSON(w, http.StatusOK, result)
}
