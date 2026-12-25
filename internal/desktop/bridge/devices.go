package bridge

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/base64"
	"net"
	"net/http"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

type device struct {
	id, address, origin, capability string
	local, workspace, approvalOnly  bool
	apiTicket                       string
	expires                         time.Time
	timer                           *time.Timer
}

type deviceRegistry struct {
	cfg      Config
	devices  map[string]*device
	deviceMu sync.Mutex
	pairing  bool
	revoked  func(*device)
}

func socketAddresses(r *http.Request) (remote, local string) {
	remote, _, _ = net.SplitHostPort(r.RemoteAddr)
	if address, ok := r.Context().Value(http.LocalAddrContextKey).(net.Addr); ok {
		local, _, _ = net.SplitHostPort(address.String())
	}
	return remote, local
}

func listed(value, configured string) bool {
	for _, item := range strings.Split(configured, ",") {
		if value == strings.TrimSpace(item) {
			return true
		}
	}
	return false
}

func (b *deviceRegistry) boundary(r *http.Request) bool {
	if b.cfg.Origin != "" {
		return r.Header.Get("Origin") == b.cfg.Origin &&
			r.Host == net.JoinHostPort(b.cfg.Host, strconv.Itoa(b.cfg.Port))
	}
	_, local := socketAddresses(r)
	hosts := os.Getenv("RAGFLOW_BRIDGE_ALLOWED_HOSTS")
	origins := os.Getenv("RAGFLOW_BRIDGE_ALLOWED_ORIGINS")
	port := strconv.Itoa(b.cfg.Port)
	uiPort := desktopUIPort()
	if b.cfg.Host == "0.0.0.0" {
		name := local
		if local == "127.0.0.1" && (r.Host == "localhost:"+port || r.Host == "0.0.0.0:"+port) {
			name, _, _ = net.SplitHostPort(r.Host)
		}
		if hosts == "" {
			hosts = name + ":" + port
		}
		if origins == "" {
			origins = "http://" + name + ":" + uiPort
		}
	}
	if hosts == "" {
		hosts = b.cfg.Host + ":" + port
		if b.cfg.Host == "127.0.0.1" {
			hosts += ",localhost:" + port
		}
	}
	if origins == "" {
		origins = "http://127.0.0.1:" + uiPort + ",http://localhost:" + uiPort
	}
	return listed(r.Host, hosts) && listed(r.Header.Get("Origin"), origins)
}

func desktopUIPort() string {
	if port := os.Getenv("RAGFLOW_DEV_UI_PORT"); port != "" {
		return port
	}
	return "15173"
}

func (b *deviceRegistry) pairedDevelopment() bool {
	return b.cfg.Origin == "" && b.cfg.Host == "0.0.0.0"
}

func (b *deviceRegistry) registerDevice(r *http.Request, approvalOnly bool) *device {
	remote, local := socketAddresses(r)
	secret := make([]byte, 32)
	if _, err := rand.Read(secret); err != nil {
		panic(err)
	}
	d := &device{
		id: opaque("device"), address: remote, origin: r.Header.Get("Origin"),
		approvalOnly: approvalOnly,
		local:        !approvalOnly && (remote == "127.0.0.1" || remote == "::1" || (remote != "" && remote == local)),
		expires:      time.Now().Add(8 * time.Hour),
	}
	d.workspace = d.local
	if !approvalOnly && b.pairedDevelopment() {
		d.workspace = true
		d.apiTicket = opaque("api")
	}
	d.capability = d.id + "." + base64.RawURLEncoding.EncodeToString(secret)
	b.deviceMu.Lock()
	b.devices[d.id] = d
	d.timer = time.AfterFunc(time.Until(d.expires), func() { b.revokeDevice(d) })
	b.deviceMu.Unlock()
	return d
}

func (b *deviceRegistry) lookup(id string) *device {
	b.deviceMu.Lock()
	defer b.deviceMu.Unlock()
	return b.devices[id]
}

func (b *deviceRegistry) valid(d *device) bool {
	if d == nil {
		return false
	}
	b.deviceMu.Lock()
	defer b.deviceMu.Unlock()
	return b.devices[d.id] == d && time.Now().Before(d.expires)
}

func secureEqual(a, c string) bool {
	return len(a) == len(c) && subtle.ConstantTimeCompare([]byte(a), []byte(c)) == 1
}

func (b *deviceRegistry) currentDevice(r *http.Request, companionOrigin string) *device {
	auth := r.Header.Get("Authorization")
	if !strings.HasPrefix(auth, "Bearer ") {
		return nil
	}
	presented := strings.TrimPrefix(auth, "Bearer ")
	d := b.lookup(strings.SplitN(presented, ".", 2)[0])
	remote, _ := socketAddresses(r)
	origin := r.Header.Get("Origin")
	if companionOrigin != "" {
		origin = companionOrigin
	}
	if !b.valid(d) || d.approvalOnly != (companionOrigin != "") || d.address != remote ||
		d.origin != origin || !secureEqual(presented, d.capability) {
		return nil
	}
	return d
}

func (b *deviceRegistry) revokeDevice(d *device) {
	b.deviceMu.Lock()
	if d == nil || b.devices[d.id] != d {
		b.deviceMu.Unlock()
		return
	}
	delete(b.devices, d.id)
	if d.timer != nil {
		d.timer.Stop()
	}
	b.deviceMu.Unlock()
	b.revoked(d)
}

func (b *deviceRegistry) allowRemoteBrowser(w http.ResponseWriter, r *http.Request, approvalOnly bool) bool {
	remote, local := socketAddresses(r)
	if !approvalOnly && (remote == local || remote == "127.0.0.1" || remote == "::1") {
		return true
	}
	b.deviceMu.Lock()
	if b.pairing {
		b.deviceMu.Unlock()
		fail(w, http.StatusTooManyRequests, "Another connection is waiting for approval. Reconnect shortly.")
		return false
	}
	b.pairing = true
	b.deviceMu.Unlock()
	defer func() {
		b.deviceMu.Lock()
		b.pairing = false
		b.deviceMu.Unlock()
	}()
	text := "Allow " + remote + " to run your signed-in harnesses and respond to their permission requests for up to 8 hours?"
	if b.pairedDevelopment() {
		text = "Allow " + remote + " full access to RAGFlow Desktop for up to 8 hours? This includes running signed-in agents, approving actions, reading and changing chats, files, knowledge bases, models and settings. Only approve a trusted device and network."
	}
	if approvalOnly {
		text = "Pair " + remote + " for approvals only for up to 8 hours? Select a live chat separately to share its proposed actions."
	}
	ctx, cancel := context.WithTimeout(r.Context(), 32*time.Second)
	defer cancel()
	err := exec.CommandContext(ctx, "/usr/bin/zenity", "--question", "--default-cancel", "--timeout=30",
		"--title=RAGFlow Desktop", "--text="+text).Run()
	if err != nil {
		fail(w, http.StatusForbidden, "Connection was not approved on the desktop. Click Reconnect to try again.")
		return false
	}
	return r.Context().Err() == nil
}

func (b *deviceRegistry) authorize(w http.ResponseWriter, r *http.Request) *device {
	if b.boundary(r) {
		w.Header().Set("Access-Control-Allow-Origin", r.Header.Get("Origin"))
		w.Header().Set("Vary", "Origin")
		w.Header().Set("Access-Control-Allow-Credentials", "true")
		w.Header().Set("Access-Control-Allow-Headers", "Authorization, Content-Type")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
	}
	if r.Method == http.MethodGet && r.URL.Path == "/health" {
		writeJSON(w, http.StatusOK, object{"ok": true, "service": "ragflow-desktop-harness-bridge"})
		return nil
	}
	if !strings.HasPrefix(r.URL.Path, "/v1/") && r.Method != http.MethodOptions {
		fail(w, http.StatusNotFound, "Unknown route")
		return nil
	}
	if !b.boundary(r) {
		fail(w, http.StatusForbidden, "bridge boundary rejected")
		return nil
	}
	if r.Method == http.MethodOptions {
		w.Header().Set("Cache-Control", "no-store")
		w.WriteHeader(http.StatusNoContent)
		return nil
	}
	d := b.currentDevice(r, "")
	if r.Method == http.MethodPost && r.URL.Path == "/v1/bootstrap" {
		if d == nil {
			if !b.allowRemoteBrowser(w, r, false) {
				return nil
			}
			d = b.registerDevice(r, false)
		}
		if d.apiTicket != "" {
			for _, path := range []string{"/api", "/v1"} {
				http.SetCookie(w, &http.Cookie{
					Name: "ragflow_dev_" + desktopUIPort(), Value: d.id + "." + d.apiTicket,
					HttpOnly: true, SameSite: http.SameSiteStrictMode, Path: path, Expires: d.expires,
				})
			}
		}
		writeJSON(w, http.StatusOK, object{"capability": d.capability, "local": d.local, "workspaceAccess": d.workspace})
		return nil
	}
	if d == nil {
		fail(w, http.StatusUnauthorized, "Reconnect to the bridge")
	}
	return d
}

// Vite checks each Desktop API request against the live pairing. Its ticket
// cannot be used as a bridge capability or by an approval-only companion.
func (b *deviceRegistry) checkWorkspace(w http.ResponseWriter, r *http.Request) {
	peer, _ := socketAddresses(r)
	if b.pairedDevelopment() && peer == "127.0.0.1" && r.Method == http.MethodPost {
		id, ticket, ok := strings.Cut(r.Header.Get("X-Desktop-Ticket"), ".")
		d := b.lookup(id)
		if ok && b.valid(d) && d.workspace && d.apiTicket != "" && secureEqual(ticket, d.apiTicket) &&
			d.address == r.Header.Get("X-Desktop-Address") && d.origin == r.Header.Get("X-Desktop-Origin") {
			w.WriteHeader(http.StatusNoContent)
			return
		}
	}
	w.WriteHeader(http.StatusForbidden)
}

func (b *deviceRegistry) handleDevices(w http.ResponseWriter, r *http.Request, d *device) {
	if !d.workspace {
		fail(w, http.StatusForbidden, "bridge boundary rejected")
		return
	}
	if r.Method == http.MethodGet {
		items := []object{}
		b.deviceMu.Lock()
		for _, remote := range b.devices {
			if !remote.local && remote != d {
				items = append(items, object{"id": remote.id, "address": remote.address,
					"expires": remote.expires.UnixMilli(), "approvalOnly": remote.approvalOnly})
			}
		}
		b.deviceMu.Unlock()
		writeJSON(w, http.StatusOK, object{"devices": items})
		return
	}
	parts := strings.Split(strings.Trim(r.URL.Path, "/"), "/")
	if r.Method == http.MethodDelete && len(parts) == 3 {
		if target := b.lookup(parts[2]); target != nil && !target.local && target != d {
			b.revokeDevice(target)
			w.Header().Set("Cache-Control", "no-store")
			w.WriteHeader(http.StatusNoContent)
			return
		}
	}
	fail(w, http.StatusNotFound, "Device unavailable")
}
