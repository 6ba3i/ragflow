package bridge

import (
	"encoding/json"
	"errors"
	"net/http"
	"regexp"

	"ragflow/internal/desktop/bridge/changes"
	"ragflow/internal/desktop/bridge/store"
)

var savedChatID = regexp.MustCompile(`^session_[a-f0-9]{24}$`)

func (b *Bridge) handleChats(w http.ResponseWriter, r *http.Request, d *device, parts []string) {
	if !d.workspace || !b.valid(d) {
		fail(w, http.StatusForbidden, "Bridge access denied")
		return
	}
	if r.Method == http.MethodGet && len(parts) == 2 {
		rows, err := store.List(b.cfg.Home)
		if err != nil {
			chatFailure(w, err)
		} else if !b.valid(d) {
			fail(w, http.StatusForbidden, "Bridge access denied")
		} else {
			writeJSON(w, http.StatusOK, rows)
		}
		return
	}
	if r.Method == http.MethodGet && (len(parts) == 3 || len(parts) == 4 && parts[3] == "changes") {
		chat, err := store.Get(b.cfg.Home, parts[2])
		if err != nil {
			chatFailure(w, err)
			return
		}
		if !b.valid(d) {
			fail(w, http.StatusForbidden, "Bridge access denied")
			return
		}
		if len(parts) == 3 {
			writeJSON(w, http.StatusOK, object{"id": chat.ID, "provider": chat.Provider, "createdAt": chat.CreatedAt, "messages": chat.Messages, "agents": chat.Agents})
			return
		}
		report := object{"changes": []any{}, "snapshotUnavailable": true}
		if err := json.Unmarshal(changes.New(chat.Changes, chat.Messages).Report(), &report); err != nil {
			chatFailure(w, err)
			return
		}
		writeJSON(w, http.StatusOK, report)
		return
	}
	if r.Method == http.MethodPost && len(parts) == 4 {
		switch parts[3] {
		case "resume", "continue-text":
			b.resumeChat(w, r, d, parts[2], parts[3] == "continue-text")
			return
		case "compile":
			b.compileChat(w, r, d, parts[2])
			return
		}
	}
	fail(w, http.StatusNotFound, "Unknown chat action")
}

func chatFailure(w http.ResponseWriter, err error) {
	var failure *store.Error
	if errors.As(err, &failure) {
		writeJSON(w, failure.Status, failure)
	} else {
		fail(w, http.StatusInternalServerError, "Saved chat unavailable")
	}
}

func (b *Bridge) resumeChat(w http.ResponseWriter, r *http.Request, d *device, id string, fork bool) {
	if !savedChatID.MatchString(id) {
		fail(w, http.StatusBadRequest, "Invalid chat ID")
		return
	}
	b.mu.Lock()
	active := b.chats[id]
	b.mu.Unlock()
	if active != nil {
		active.mu.Lock()
		wait := active.stopping
		select {
		case <-active.closed:
			wait = true
		default:
		}
		if !wait && active.attached && active.streams == 0 && active.turn == "" && active.ready && !active.selecting && len(active.pending) == 0 {
			active.stopLocked()
			wait = true
		}
		active.mu.Unlock()
		if wait {
			select {
			case <-active.closed:
			case <-r.Context().Done():
				return
			}
			active.mu.Lock()
			saveError := active.saveError
			active.mu.Unlock()
			if saveError != "" {
				fail(w, http.StatusConflict, saveError+" Showing the previous saved version.")
				return
			}
		}
	}
	b.mu.Lock()
	if _, exists := b.chats[id]; exists {
		b.mu.Unlock()
		fail(w, http.StatusConflict, "Chat open in another window. End that chat and try again.")
		return
	}
	b.chats[id] = nil
	b.mu.Unlock()
	defer func() {
		b.mu.Lock()
		if entry, exists := b.chats[id]; exists && entry == nil {
			delete(b.chats, id)
		}
		b.mu.Unlock()
	}()
	chat, err := store.Get(b.cfg.Home, id)
	if err != nil {
		chatFailure(w, err)
		return
	}
	if !b.valid(d) {
		fail(w, http.StatusForbidden, "Bridge access denied")
		return
	}
	if !b.commands[chat.Provider].available() {
		fail(w, http.StatusConflict, "The saved chat's harness is unavailable on this desktop.")
		return
	}
	if text, _ := historyText(chat.Messages); fork && text == "" {
		fail(w, http.StatusConflict, "No completed messages to share.")
		return
	}
	result, err := b.open(d, sessionOptions{Provider: chat.Provider, SaveChat: true}, chat, fork)
	if err != nil {
		chatFailure(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, result)
}

func (b *Bridge) compileChat(w http.ResponseWriter, r *http.Request, d *device, id string) {
	b.mu.Lock()
	active, tracked := b.chats[id]
	b.mu.Unlock()
	if tracked && active == nil {
		fail(w, http.StatusConflict, "Wait for this chat to finish saving before copying it.")
		return
	}
	if active != nil {
		active.mu.Lock()
		defer active.mu.Unlock()
		if active.turn != "" || active.stopping || active.saveError != "" || active.selecting {
			fail(w, http.StatusConflict, "Wait for this chat to finish saving before copying it.")
			return
		}
	}
	chat, err := store.Get(b.cfg.Home, id)
	if err != nil {
		chatFailure(w, err)
		return
	}
	b.mu.Lock()
	current, present := b.chats[id]
	unchanged := current == active && present == tracked
	b.mu.Unlock()
	if !unchanged {
		fail(w, http.StatusConflict, "Wait for this chat to finish saving before copying it.")
		return
	}
	if !b.valid(d) || r.Context().Err() != nil {
		fail(w, http.StatusForbidden, "Bridge access denied")
		return
	}
	page, err := b.memory.Compile(chat)
	if err != nil {
		chatFailure(w, err)
		return
	}
	writeJSON(w, 200, object{"path": page.Path, "skipped": page.Skipped, "reason": page.Reason, "warning": page.Warning, "omitted": page.Omitted})
}
