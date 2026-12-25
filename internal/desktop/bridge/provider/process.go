// Package provider runs user-installed harnesses over their native stdio protocols.
package provider

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

type Event = map[string]any

type Config struct {
	Provider, Executable, Root, Temp, ResumeID, SavedModel string
	Args                                                   []string
	Persist                                                bool
	MCP                                                    map[string]any
	Emit                                                   func(Event)
	Fail                                                   func(error)
}

type Client interface {
	Send(context.Context, string, string) error
	Cancel() error
	SelectModel(context.Context, string, bool) error
	Close() error
	Wait() error
}

const frameLimit = 1024 * 1024

type response struct {
	result map[string]any
	err    error
}

type protocolError struct {
	Code    any
	Message string
	Reason  string
}

func (e *protocolError) Error() string { return e.Message }

type process struct {
	cmd       *exec.Cmd
	input     io.WriteCloser
	writes    chan struct{}
	mu        sync.Mutex
	requests  map[string]chan response
	nextID    int
	done      chan struct{}
	result    error
	closeOnce sync.Once
	failOnce  sync.Once
	handle    func(map[string]any)
	fail      func(error)
}

func launch(ctx context.Context, c Config, args []string, handle func(map[string]any), onExit func(error)) (*process, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !filepath.IsAbs(c.Executable) {
		return nil, errors.New("configure an executable absolute path for this provider")
	}
	info, err := os.Stat(c.Executable)
	if err != nil || !info.Mode().IsRegular() {
		return nil, errors.New("provider executable is unavailable")
	}
	cmd := exec.Command(c.Executable, args...)
	cmd.Dir = c.Root
	cmd.Env = environment(c)
	configureProcess(cmd)
	input, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	output, outputWriter, err := os.Pipe()
	if err != nil {
		input.Close()
		return nil, err
	}
	diagnostics, diagnosticWriter, err := os.Pipe()
	if err != nil {
		input.Close()
		output.Close()
		outputWriter.Close()
		return nil, err
	}
	cmd.Stdout, cmd.Stderr = outputWriter, diagnosticWriter
	p := &process{cmd: cmd, input: input, requests: map[string]chan response{}, done: make(chan struct{}), writes: make(chan struct{}, 1), handle: handle, fail: c.Fail}
	if err := cmd.Start(); err != nil {
		input.Close()
		output.Close()
		outputWriter.Close()
		diagnostics.Close()
		diagnosticWriter.Close()
		return nil, errors.New("provider process failed to start")
	}
	outputWriter.Close()
	diagnosticWriter.Close()
	var readers sync.WaitGroup
	readers.Add(2)
	go func() { defer readers.Done(); defer output.Close(); p.read(output) }()
	go func() {
		defer readers.Done()
		defer diagnostics.Close()
		window, count := time.Now(), 0
		buffer := make([]byte, 8192)
		for {
			n, err := diagnostics.Read(buffer)
			if time.Since(window) >= time.Second {
				window, count = time.Now(), 0
			}
			count += n
			if count > 256*1024 {
				p.failed(errors.New("diagnostic limit exceeded"))
				return
			}
			if err != nil {
				return
			}
		}
	}()
	go func() {
		err := cmd.Wait()
		terminateProcess(cmd, true)
		drained := make(chan struct{})
		go func() { readers.Wait(); close(drained) }()
		select {
		case <-drained:
		case <-time.After(time.Second):
			// Descendants must not hold a dead provider's session open through inherited pipes.
			output.Close()
			diagnostics.Close()
			<-drained
		}
		p.mu.Lock()
		p.result = err
		for id, waiting := range p.requests {
			waiting <- response{err: errors.New("harness stopped")}
			delete(p.requests, id)
		}
		p.mu.Unlock()
		close(p.done)
		if onExit != nil {
			onExit(err)
		}
	}()
	go func() {
		select {
		case <-ctx.Done():
			p.Close()
		case <-p.done:
		}
	}()
	return p, nil
}

func (p *process) read(output io.Reader) {
	scanner := bufio.NewScanner(output)
	scanner.Buffer(make([]byte, 8192), frameLimit+1)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) > frameLimit || !utf8.Valid(line) {
			p.failed(errors.New("invalid protocol frame"))
			return
		}
		if len(strings.TrimSpace(string(line))) == 0 {
			continue
		}
		var message map[string]any
		if json.Unmarshal(line, &message) != nil || message == nil {
			p.failed(errors.New("malformed protocol event"))
			return
		}
		id, result, failure, isResponse := message["id"], object(message["result"]), object(message["error"]), false
		if _, ok := message["result"]; ok {
			isResponse = true
		}
		if failure != nil {
			isResponse = true
		}
		if id != nil && isResponse {
			p.deliver(idKey(id), result, failure)
			continue
		}
		if message["type"] == "control_response" {
			r := object(message["response"])
			var failure map[string]any
			if r["subtype"] != "success" {
				failure = map[string]any{"message": "Claude rejected the control request"}
			}
			p.deliver(text(r["request_id"]), object(r["response"]), failure)
			continue
		}
		p.handle(message)
	}
	if scanner.Err() != nil {
		p.failed(errors.New("protocol output failed or frame limit exceeded"))
	}
}

func (p *process) deliver(id string, result, failure map[string]any) {
	p.mu.Lock()
	waiting := p.requests[id]
	delete(p.requests, id)
	p.mu.Unlock()
	if waiting == nil {
		return
	}
	if failure != nil {
		message := text(failure["message"])
		if message == "" {
			message = "provider request failed"
		}
		waiting <- response{err: &protocolError{Code: failure["code"], Message: message}}
	} else {
		waiting <- response{result: result}
	}
}

func (p *process) write(message map[string]any) error {
	return p.writeContext(context.Background(), message)
}

func (p *process) writeContext(ctx context.Context, message map[string]any) error {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	line, err := json.Marshal(message)
	if err != nil {
		return err
	}
	if len(line)+1 > frameLimit {
		return errors.New("protocol frame limit exceeded")
	}
	select {
	case p.writes <- struct{}{}:
		defer func() { <-p.writes }()
	case <-ctx.Done():
		return ctx.Err()
	case <-p.done:
		return errors.New("harness stopped")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	deadline := time.Now().Add(5 * time.Second)
	if until, ok := ctx.Deadline(); ok && until.Before(deadline) {
		deadline = until
	}
	if input, ok := p.input.(interface{ SetWriteDeadline(time.Time) error }); ok {
		if err := input.SetWriteDeadline(deadline); err != nil {
			return errors.New("provider input deadline could not be enforced")
		}
	}
	_, err = p.input.Write(append(line, '\n'))
	if err != nil {
		return errors.New("provider input closed")
	}
	return nil
}

func (p *process) request(ctx context.Context, method string, params map[string]any, claude bool) (map[string]any, error) {
	p.mu.Lock()
	p.nextID++
	id := fmt.Sprint(p.nextID)
	message := map[string]any{"jsonrpc": "2.0", "id": p.nextID, "method": method, "params": params}
	if claude {
		id = opaqueID()
		request := map[string]any{"subtype": method}
		for key, value := range params {
			request[key] = value
		}
		message = map[string]any{"type": "control_request", "request_id": id, "request": request}
	}
	waiting := make(chan response, 1)
	p.requests[id] = waiting
	p.mu.Unlock()
	defer func() { p.mu.Lock(); delete(p.requests, id); p.mu.Unlock() }()
	if err := p.writeContext(ctx, message); err != nil {
		return nil, err
	}
	select {
	case result := <-waiting:
		return result.result, result.err
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-p.done:
		return nil, errors.New("harness stopped")
	}
}

func (p *process) respond(id any, result map[string]any) error {
	return p.write(map[string]any{"jsonrpc": "2.0", "id": id, "result": result})
}

func (p *process) notify(method string, params map[string]any) error {
	return p.write(map[string]any{"jsonrpc": "2.0", "method": method, "params": params})
}

func (p *process) failed(err error) {
	p.failOnce.Do(func() {
		if p.fail != nil {
			p.fail(err)
		}
		p.Close()
	})
}

func (p *process) Close() error {
	p.closeOnce.Do(func() {
		p.input.Close()
		terminateProcess(p.cmd, false)
		go func() {
			select {
			case <-p.done:
			case <-time.After(5 * time.Second):
				terminateProcess(p.cmd, true)
			}
		}()
	})
	return nil
}

func (p *process) Wait() error { <-p.done; p.mu.Lock(); defer p.mu.Unlock(); return p.result }

func environment(c Config) []string {
	env := map[string]string{
		"PATH": os.Getenv("PATH"), "LANG": os.Getenv("LANG"), "LC_ALL": os.Getenv("LC_ALL"),
		"TERM": "dumb", "HOME": os.Getenv("HOME"), "TMPDIR": c.Temp,
	}
	if env["LANG"] == "" {
		env["LANG"] = "C"
	}
	if env["LC_ALL"] == "" {
		env["LC_ALL"] = "C"
	}
	allowed := map[string][]string{
		"claude":    {"CLAUDE_CONFIG_DIR", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_MODEL"},
		"codex":     {"CODEX_HOME", "OPENAI_API_KEY"},
		"codebuddy": {"CODEBUDDY_CONFIG_DIR", "CODEBUDDY_AUTH_FILE_PATH", "CODEBUDDY_API_KEY"},
		"dsh":       {"DSH_HOME", "DSH_AGENTS_HOME", "DEEPSEEK_API_KEY"},
	}
	for _, key := range allowed[c.Provider] {
		if value := os.Getenv(key); value != "" {
			env[key] = value
		}
	}
	result := make([]string, 0, len(env))
	for key, value := range env {
		result = append(result, key+"="+value)
	}
	return result
}

var authenticationError = regexp.MustCompile(`(?i)unauthorized|unauthenticated|authentication[_ ](?:required|failed)|not logged in|please (?:log|sign) in|invalid.api.key|\b401\b`)
var limitError = regexp.MustCompile(`(?i)rate.limit|usage.limit|quota|\b429\b`)
var modelError = regexp.MustCompile(`(?i)model.{0,40}(unavailable|not found|not supported|access denied)|modelnotfound`)

func Recovery(err error) string {
	var protocol *protocolError
	if errors.As(err, &protocol) && protocol.Reason != "" {
		return protocol.Reason
	}
	if err == nil {
		return "interrupted"
	}
	detail := err.Error()
	if authenticationError.MatchString(detail) {
		return "sign_in"
	}
	if limitError.MatchString(detail) {
		return "limit"
	}
	if modelError.MatchString(detail) {
		return "model"
	}
	return "interrupted"
}

func object(value any) map[string]any { result, _ := value.(map[string]any); return result }
func array(value any) []any           { result, _ := value.([]any); return result }
func text(value any) string           { result, _ := value.(string); return result }
func truth(value any) bool            { result, _ := value.(bool); return result }
func idKey(value any) string          { return fmt.Sprint(value) }
func opaqueID() string {
	var bytes [16]byte
	if _, err := rand.Read(bytes[:]); err != nil {
		panic("system random source unavailable")
	}
	bytes[6], bytes[8] = bytes[6]&0x0f|0x40, bytes[8]&0x3f|0x80
	encoded := hex.EncodeToString(bytes[:])
	return encoded[:8] + "-" + encoded[8:12] + "-" + encoded[12:16] + "-" + encoded[16:20] + "-" + encoded[20:]
}

func bounded(value any, limit int) bool {
	encoded, err := json.Marshal(value)
	return err == nil && len(encoded) <= limit
}

func contains(values []any, target any) bool {
	for _, value := range values {
		if reflect.DeepEqual(value, target) {
			return true
		}
	}
	return false
}

func emit(c Config, kind string, fields Event) {
	if fields == nil {
		fields = Event{}
	}
	fields["type"] = kind
	if c.Emit != nil {
		c.Emit(fields)
	}
}
