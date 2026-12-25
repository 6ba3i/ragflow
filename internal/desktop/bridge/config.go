// Package bridge connects the desktop UI to the user's installed agent processes.
package bridge

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"
)

type Config struct {
	Home, Host, Origin string
	Revision, Version  string
	Port, APIPort      int
}

type object = map[string]any

type command struct {
	executable string
	args       []string
}

var providers = []string{"codex", "codebuddy", "dsh", "claude"}

func commands(discover bool) (map[string]command, error) {
	defaults := map[string][]string{"codex": {"app-server"}, "codebuddy": {"--acp"}, "dsh": {"--profile", "acp"}}
	result := make(map[string]command)
	for _, name := range providers {
		prefix := "RAGFLOW_BRIDGE_" + strings.ToUpper(name)
		executable := os.Getenv(prefix + "_BIN")
		if discover && executable == "" {
			executable, _ = exec.LookPath(name)
		}
		args := defaults[name]
		if raw := os.Getenv(prefix + "_ARGS"); raw != "" {
			if json.Unmarshal([]byte(raw), &args) != nil || args == nil {
				return nil, fmt.Errorf("%s_ARGS must be a JSON array of strings", prefix)
			}
		}
		result[name] = command{executable, args}
	}
	return result, nil
}

func (c command) available() bool {
	if !filepath.IsAbs(c.executable) {
		return false
	}
	info, err := os.Stat(c.executable)
	if err != nil || !info.Mode().IsRegular() {
		return false
	}
	_, err = exec.LookPath(c.executable)
	return err == nil
}

// Only the npm distribution uses the Node runtime on PATH.
func (c command) dshWarning(ctx context.Context) string {
	path, err := filepath.EvalSymlinks(c.executable)
	if err != nil {
		return ""
	}
	data, err := os.ReadFile(filepath.Join(filepath.Dir(path), "..", "package.json"))
	var pkg struct {
		Name    string
		Engines struct{ Node string }
	}
	if err != nil || json.Unmarshal(data, &pkg) != nil || pkg.Name != "@deepseek-ai/dsh" || pkg.Engines.Node != "^24.22.3 || >=26.13.1" {
		return ""
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "node", "--version")
	cmd.Env = []string{"PATH=" + os.Getenv("PATH")}
	out, err := cmd.Output()
	var major, minor, patch int
	if err != nil {
		return "The installed DSH package requires Node " + pkg.Engines.Node
	}
	if _, err := fmt.Sscanf(string(out), "v%d.%d.%d", &major, &minor, &patch); err != nil {
		return ""
	}
	if major > 26 || major == 26 && (minor > 13 || minor == 13 && patch >= 1) || major == 24 && (minor > 22 || minor == 22 && patch >= 3) {
		return ""
	}
	return "Node " + strings.TrimSpace(string(out)) + " is outside the DSH requirement " + pkg.Engines.Node + ". Startup or tools may fail."
}

func opaque(prefix string) string {
	var id [12]byte
	rand.Read(id[:])
	return prefix + "_" + hex.EncodeToString(id[:])
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	if status != http.StatusNoContent {
		_ = json.NewEncoder(w).Encode(value)
	}
}
func fail(w http.ResponseWriter, status int, msg string) { writeJSON(w, status, object{"error": msg}) }

func decode(r *http.Request, v any) error {
	const limit = 1 << 20
	raw, err := io.ReadAll(io.LimitReader(r.Body, limit+1))
	if err != nil || len(raw) > limit || !utf8.Valid(raw) {
		return errors.New("invalid request body")
	}
	if len(raw) == 0 {
		raw = []byte("{}")
	}
	return json.Unmarshal(raw, v)
}
