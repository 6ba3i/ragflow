package bridge

import (
	"crypto/rand"
	"crypto/tls"
	_ "embed"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
	"unicode/utf8"
)

//go:embed companion.html
var companionPage string

func (b *Bridge) startCompanion() (*http.Server, error) {
	originValue := os.Getenv("RAGFLOW_APPROVAL_ORIGIN")
	cert := os.Getenv("RAGFLOW_APPROVAL_CERT")
	key := os.Getenv("RAGFLOW_APPROVAL_KEY")
	host := os.Getenv("RAGFLOW_APPROVAL_HOST")
	if originValue == "" && cert == "" && key == "" && host == "" {
		return nil, nil
	}
	if originValue == "" || cert == "" || key == "" || host == "" {
		return nil, errors.New("approval companion requires ORIGIN, CERT, KEY and HOST")
	}
	origin, err := url.Parse(originValue)
	if err != nil || origin.Scheme != "https" || origin.Host == "" || origin.User != nil ||
		(origin.Path != "" && origin.Path != "/") || origin.RawQuery != "" || origin.Fragment != "" {
		return nil, errors.New("approval ORIGIN must be an HTTPS origin")
	}
	pair, err := tls.LoadX509KeyPair(cert, key)
	if err != nil {
		return nil, errors.New("approval companion TLS certificate or key unavailable")
	}
	port := origin.Port()
	if port == "" {
		port = "443"
	}
	if origin.Port() == "443" {
		origin.Host = strings.TrimSuffix(origin.Host, ":443")
	}
	listener, err := net.Listen("tcp", net.JoinHostPort(host, port))
	if err != nil {
		return nil, fmt.Errorf("approval companion listener: %w", err)
	}
	canonicalOrigin := "https://" + origin.Host
	server := &http.Server{
		Handler:           http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { b.handleCompanion(w, r, canonicalOrigin, origin.Host) }),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       40 * time.Second,
		IdleTimeout:       40 * time.Second,
		MaxHeaderBytes:    8192,
		TLSConfig:         &tls.Config{MinVersion: tls.VersionTLS12, Certificates: []tls.Certificate{pair}},
	}
	b.companionOrigin = canonicalOrigin
	go func() {
		if err := server.Serve(tls.NewListener(listener, server.TLSConfig)); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Print("Approval companion listener failed")
		}
	}()
	return server, nil
}

func (b *Bridge) handleCompanion(w http.ResponseWriter, r *http.Request, origin, host string) {
	nonceBytes := make([]byte, 18)
	if _, err := rand.Read(nonceBytes); err != nil {
		fail(w, http.StatusInternalServerError, "Approval request failed")
		return
	}
	nonce := base64.StdEncoding.EncodeToString(nonceBytes)
	h := w.Header()
	h.Set("Cache-Control", "no-store")
	h.Set("X-Content-Type-Options", "nosniff")
	h.Set("Referrer-Policy", "no-referrer")
	h.Set("X-Frame-Options", "DENY")
	h.Set("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
	h.Set("Content-Security-Policy", "default-src 'none'; script-src 'nonce-"+nonce+"'; style-src 'nonce-"+nonce+"'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
	if r.Host != host || (r.Header.Get("Origin") != "" && r.Header.Get("Origin") != origin) {
		fail(w, http.StatusForbidden, "Approval boundary rejected")
		return
	}
	if r.Method == http.MethodGet && r.URL.RequestURI() == "/" {
		h.Set("Content-Type", "text/html; charset=utf-8")
		_, _ = io.WriteString(w, strings.ReplaceAll(companionPage, "{{NONCE}}", nonce))
		return
	}
	inboxRead := r.Method == http.MethodGet && r.URL.RequestURI() == "/v1/approval-inbox" &&
		(r.Header.Get("Origin") == origin || r.Header.Get("Sec-Fetch-Site") == "same-origin")
	contentType := strings.TrimSpace(strings.SplitN(r.Header.Get("Content-Type"), ";", 2)[0])
	if !inboxRead && (r.Method != http.MethodPost || r.Header.Get("Origin") != origin || contentType != "application/json") {
		fail(w, http.StatusForbidden, "Same-origin JSON request required")
		return
	}
	payload := object{}
	if !inboxRead {
		data, err := io.ReadAll(io.LimitReader(r.Body, 16*1024+1))
		if err != nil {
			fail(w, http.StatusBadRequest, "Invalid request body")
			return
		}
		if len(data) > 16*1024 {
			fail(w, http.StatusRequestEntityTooLarge, "Request too large")
			return
		}
		if !utf8.Valid(data) || json.Unmarshal(data, &payload) != nil || payload == nil {
			fail(w, http.StatusBadRequest, "Expected a JSON object")
			return
		}
	}
	if r.URL.RequestURI() == "/pair" {
		if !b.allowRemoteBrowser(w, r, true) {
			return
		}
		d := b.registerDevice(r, true)
		writeJSON(w, http.StatusOK, object{"capability": d.capability, "label": d.id[len(d.id)-8:]})
		return
	}
	d := b.currentDevice(r, origin)
	if d == nil {
		fail(w, http.StatusUnauthorized, "Connect again to request desktop approval")
		return
	}
	if inboxRead {
		writeJSON(w, http.StatusOK, b.inbox(d))
		return
	}
	if strings.HasPrefix(r.URL.Path, "/v1/approval-inbox/") && r.URL.RawQuery == "" {
		id := strings.TrimPrefix(r.URL.Path, "/v1/approval-inbox/")
		if id != "" && !strings.Contains(id, "/") {
			if err := b.respondDelegated(d, id, payload["decision"]); err != nil {
				fail(w, http.StatusBadRequest, err.Error())
				return
			}
			writeJSON(w, http.StatusOK, object{})
			return
		}
	}
	if r.URL.RequestURI() == "/disconnect" {
		b.revokeDevice(d)
		writeJSON(w, http.StatusOK, object{})
		return
	}
	fail(w, http.StatusNotFound, "Not found")
}
