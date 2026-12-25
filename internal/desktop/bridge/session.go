package bridge

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"

	"ragflow/internal/desktop/bridge/changes"
	"ragflow/internal/desktop/bridge/provider"
	"ragflow/internal/desktop/bridge/store"
)

type sessionOptions struct {
	Provider              string
	SaveChat              bool
	MemoryIDs, DatasetIDs []string
}

type session struct {
	bridge                               *Bridge
	id, generation, provider, root, temp string
	ctx                                  context.Context
	cancel                               context.CancelFunc
	closed                               chan struct{}
	scope                                *scope
	events                               eventLog

	// The session serializes turn transitions and checkpoint writes. Never
	// wait for a provider response with mu held: its reader also delivers events.
	mu                                     sync.Mutex
	client                                 provider.Client
	owner, delegate                        *device
	grantExpires                           time.Time
	ready, selecting, stopping, cancelling bool
	streams                                int
	attached                               bool
	attachKey                              string
	orphan, startTimer                     *time.Timer
	turn, submissionID                     string
	receipts                               map[string]*submission
	models                                 object
	pending                                map[string]*request
	targets                                map[string]*changes.Targets

	chat                                     *store.Chat
	prior                                    []store.Message
	priorAgents                              []store.Agent
	agents                                   map[string]*store.Agent
	nativeTurn                               string
	recorder                                 *store.Recorder
	nativeID, savedModel, history, saveError string
	truncated                                bool
	activity                                 *changes.History
	baseline                                 *changes.Workspace
	finalReport                              object
}

func (b *Bridge) open(d *device, opts sessionOptions, chat *store.Chat, fork bool) (object, error) {
	cmd, ok := b.commands[opts.Provider]
	if !ok || !cmd.available() {
		return nil, errors.New("provider unavailable")
	}
	scoped := len(opts.MemoryIDs)+len(opts.DatasetIDs) > 0
	if (opts.SaveChat || scoped) && !d.workspace {
		return nil, errors.New("workspace access required")
	}
	if scoped && b.cfg.Host != "127.0.0.1" && b.cfg.Host != "localhost" && b.cfg.Host != "0.0.0.0" {
		return nil, errors.New("session context requires a local bridge")
	}
	ctx, cancel := context.WithCancel(b.ctx)
	s := &session{bridge: b, id: opaque("session"), generation: opaque("generation"), provider: opts.Provider, owner: d,
		ctx: ctx, cancel: cancel, closed: make(chan struct{}), pending: make(map[string]*request),
		targets: make(map[string]*changes.Targets), receipts: make(map[string]*submission)}
	registered := false
	defer func() {
		if !registered {
			cancel()
			if s.temp != "" {
				os.Remove(s.temp)
			}
		}
	}()
	if scoped {
		var err error
		s.scope, err = newScope(ctx, b.memory, opts.MemoryIDs, opts.DatasetIDs, b.cfg.Port, b.cfg.APIPort, s.id)
		if err != nil {
			return nil, err
		}
	}
	directory := opaque("run")
	if opts.SaveChat {
		if chat == nil || fork {
			fresh := &store.Chat{ID: s.id, Provider: s.provider, CreatedAt: time.Now().UTC().Format("2006-01-02T15:04:05.000Z")}
			if fork {
				fresh.Messages = chat.Messages
				fresh.Agents = chat.Agents
			}
			chat = fresh
		}
		directory = chat.ID
		s.chat = chat
		s.recorder = store.NewRecorder(chat)
		s.prior = slices.Clone(chat.Messages)
		s.priorAgents = slices.Clone(chat.Agents)
		s.history, s.truncated = historyText(s.prior)
		for _, m := range s.prior {
			if m.Role == "user" && m.SubmissionID != "" {
				state := m.Status
				if state == "" {
					state = "completed"
				}
				s.receipts[m.SubmissionID] = &submission{m.Fingerprint, state}
			}
		}
		s.nativeID, s.savedModel = chat.NativeID, chat.Model
	}
	s.root = filepath.Join(b.cfg.Home, directory)
	if err := os.MkdirAll(s.root, 0700); err != nil {
		return nil, errors.New("cannot create chat directory")
	}
	if info, err := os.Lstat(s.root); err != nil || !info.IsDir() {
		return nil, errors.New("invalid chat directory")
	}
	if d.workspace {
		var raw json.RawMessage
		if chat != nil {
			raw = chat.Changes
		}
		s.activity = changes.New(raw, s.prior)
		s.baseline = changes.Scan(s.root)
	}
	temp, err := os.MkdirTemp(b.cfg.Home, "tmp_")
	if err != nil {
		return nil, errors.New("cannot create temporary directory")
	}
	s.temp = temp
	b.mu.Lock()
	if ctx.Err() != nil || !b.valid(d) || len(b.sessions) >= 32 {
		b.mu.Unlock()
		return nil, errors.New("session limit reached or service stopping")
	}
	if s.chat != nil {
		b.chats[s.chat.ID] = s
	}
	s.mu.Lock()
	b.sessions[s.id] = s
	registered = true
	b.mu.Unlock()
	s.emitLocked(object{"type": "started", "provider": s.provider})
	result := s.attachment()
	s.detachTimer()
	s.startTimer = time.AfterFunc(30*time.Second, func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		if !s.ready && !s.stopping {
			s.failLocked("Provider readiness deadline exceeded", "interrupted")
		}
	})
	config := provider.Config{Provider: s.provider, Executable: cmd.executable, Args: cmd.args, Root: s.root, Temp: s.temp,
		ResumeID: s.nativeID, SavedModel: s.savedModel, Persist: s.chat != nil && !scoped, Emit: s.receive, Fail: s.failed}
	if scoped {
		config.MCP = s.scope.descriptor()
	}
	s.mu.Unlock()
	go s.run(config)
	return result, nil
}

func (s *session) attachment() object {
	result := object{"sessionId": s.id, "generation": s.generation, "provider": s.provider, "chatId": s.id, "messages": s.prior}
	if s.chat != nil {
		result["chatId"] = s.chat.ID
		result["agents"] = s.priorAgents
	}
	if s.prior == nil {
		result["messages"] = []store.Message{}
	}
	if s.owner.workspace {
		var key [32]byte
		rand.Read(key[:])
		s.attachKey = base64.RawURLEncoding.EncodeToString(key[:])
		result["attachKey"] = s.attachKey
	}
	return result
}

func (s *session) detachTimer() {
	if s.orphan != nil {
		s.orphan.Stop()
	}
	if s.stopping || s.streams > 0 {
		return
	}
	var timer *time.Timer
	timer = time.AfterFunc(time.Minute, func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.orphan == timer && s.streams == 0 {
			s.stopLocked()
		}
	})
	s.orphan = timer
}

func (s *session) run(cfg provider.Config) {
	client, err := provider.Start(s.ctx, cfg)
	if err != nil {
		s.failed(err)
	} else {
		s.mu.Lock()
		s.client = client
		s.mu.Unlock()
		err = client.Wait()
		client.Close()
	}
	s.finish(err)
}

func (s *session) stop() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.stopLocked()
}

func (s *session) stopLocked() {
	if s.stopping {
		return
	}
	s.stopping = true
	s.ready = false
	if s.startTimer != nil {
		s.startTimer.Stop()
	}
	if s.orphan != nil {
		s.orphan.Stop()
	}
	s.cancel()
}

func (s *session) failed(err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.stopping {
		s.failLocked("The provider could not continue this session.", provider.Recovery(err))
	}
}

func (s *session) failLocked(message, recovery string) {
	s.emitLocked(object{"type": "error", "error": message, "recovery": recovery})
	s.stopLocked()
}

func (s *session) finish(err error) {
	s.mu.Lock()
	unexpected := !s.stopping
	s.stopLocked()
	s.clearPending(false)
	if s.activity != nil {
		s.activity.Finish()
		if s.bridge.ctx.Err() == nil && s.bridge.valid(s.owner) {
			s.finalReport = s.report()
		}
		s.baseline = nil
	}
	if s.turn != "" {
		s.settleLocked(object{"type": "terminal", "status": "interrupted"})
	}
	event := object{"type": "terminal", "reason": "completed"}
	if unexpected {
		event["recovery"] = "interrupted"
	}
	if err != nil {
		event["reason"] = "failed"
	}
	if s.saveError != "" {
		event["error"] = s.saveError
	}
	s.emitLocked(event)
	s.mu.Unlock()
	os.RemoveAll(s.temp)
	os.Remove(s.root) // Only an empty working directory may be removed.
	b := s.bridge
	b.mu.Lock()
	if s.chat != nil && b.chats[s.chat.ID] == s {
		delete(b.chats, s.chat.ID)
	}
	close(s.closed)
	b.mu.Unlock()
	time.AfterFunc(time.Minute, s.forget)
}

func (s *session) forget() {
	b := s.bridge
	b.mu.Lock()
	delete(b.sessions, s.id)
	b.mu.Unlock()
}

func (s *session) report() object {
	if s.finalReport != nil {
		return s.finalReport
	}
	result := object{"changes": []any{}, "snapshotUnavailable": true, "incomplete": true}
	if s.baseline != nil && s.baseline.Err == nil {
		if now := changes.Scan(s.root); now.Err == nil {
			result = changes.Compare(s.baseline, now)
		}
	}
	var history object
	if json.Unmarshal(s.activity.Report(), &history) == nil {
		maps.Copy(result, history)
	}
	return result
}
