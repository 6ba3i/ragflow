package bridge

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"

	"ragflow/internal/desktop/bridge/store"
)

type Bridge struct {
	deviceRegistry
	ctx               context.Context
	cancel            context.CancelFunc
	server, companion *http.Server
	companionOrigin   string
	commands          map[string]command
	memory            *store.Memory
	workspace         string
	closeOnce         sync.Once
	unlock            func()

	// Never hold the registry lock during session work or I/O.
	mu       sync.Mutex
	sessions map[string]*session
	chats    map[string]*session
}

func Start(ctx context.Context, cfg Config) (*Bridge, error) {
	if cfg.Port < 1 || cfg.Port > 65535 || cfg.APIPort < 1 || cfg.APIPort > 65535 || cfg.Home == "" || cfg.Host == "" {
		return nil, errors.New("invalid bridge configuration")
	}
	home, err := filepath.Abs(cfg.Home)
	if err != nil {
		return nil, err
	}
	cfg.Home = home
	commands, err := commands(cfg.Origin != "")
	if err != nil {
		return nil, err
	}
	if err = os.MkdirAll(home, 0700); err != nil {
		return nil, err
	}
	listener, err := net.Listen("tcp", net.JoinHostPort(cfg.Host, strconv.Itoa(cfg.Port)))
	if err != nil {
		return nil, err
	}
	unlock, err := lockWorkspace(home)
	if err != nil {
		listener.Close()
		return nil, err
	}
	ctx, cancel := context.WithCancel(ctx)
	b := &Bridge{
		deviceRegistry: deviceRegistry{cfg: cfg, devices: make(map[string]*device)},
		ctx:            ctx, cancel: cancel, unlock: unlock, commands: commands, memory: store.NewMemory(home),
		workspace: fmt.Sprintf("%x", sha256.Sum256([]byte(home)))[:10],
		sessions:  make(map[string]*session), chats: make(map[string]*session),
	}
	b.deviceRegistry.revoked = b.revoked
	b.server = &http.Server{Handler: b, ReadHeaderTimeout: 10 * time.Second, ReadTimeout: 30 * time.Second, IdleTimeout: 60 * time.Second}
	b.companion, err = b.startCompanion()
	if err != nil {
		listener.Close()
		cancel()
		unlock()
		return nil, err
	}
	go func() {
		if err := b.server.Serve(listener); err != nil && !errors.Is(err, http.ErrServerClosed) {
			fmt.Fprintln(os.Stderr, "Desktop bridge stopped:", err)
			cancel()
		}
	}()
	context.AfterFunc(ctx, func() { b.Close() })
	return b, nil
}

func (b *Bridge) Close() error {
	b.closeOnce.Do(func() {
		b.cancel()
		if b.companion != nil {
			b.companion.Close()
		}
		active := b.all()
		for _, s := range active {
			s.stop()
		}
		ctx, cancel := context.WithTimeout(context.Background(), 6*time.Second)
		defer cancel()
		if b.server.Shutdown(ctx) != nil {
			b.server.Close()
		}
		for _, s := range active {
			<-s.closed
		}
		b.deviceMu.Lock()
		for _, d := range b.devices {
			d.timer.Stop()
		}
		clear(b.devices)
		b.deviceMu.Unlock()
		b.unlock()
	})
	return nil
}

func (b *Bridge) get(id string) *session {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.sessions[id]
}

func (b *Bridge) all() []*session {
	b.mu.Lock()
	defer b.mu.Unlock()
	result := make([]*session, 0, len(b.sessions))
	for _, s := range b.sessions {
		result = append(result, s)
	}
	return result
}

func (b *Bridge) revoked(d *device) {
	for _, s := range b.all() {
		s.mu.Lock()
		if s.owner == d {
			s.stopLocked()
		}
		if s.delegate == d {
			s.delegate = nil
		}
		s.mu.Unlock()
	}
}

func (b *Bridge) discovery(ctx context.Context, d *device) object {
	rows := make([]object, 0, len(providers))
	for _, name := range providers {
		c := b.commands[name]
		row := object{"provider": name, "configured": c.executable != "", "available": c.available()}
		if name == "dsh" && d.workspace && c.available() {
			if warning := c.dshWarning(ctx); warning != "" {
				row["warning"] = warning
			}
		}
		rows = append(rows, row)
	}
	result := object{"providers": rows, "deviceLabel": d.id[len(d.id)-8:]}
	if d.workspace {
		result["build"] = object{"version": b.cfg.Version, "revision": b.cfg.Revision}
		result["workspace"] = b.workspace
		if b.companionOrigin != "" {
			result["companionOrigin"] = b.companionOrigin
		}
	}
	return result
}
