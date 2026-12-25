package bridge

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"ragflow/internal/desktop/bridge/store"
)

const (
	mcpMaxBytes      = 1024 * 1024
	mcpMaxReplyBytes = 7*mcpMaxBytes + 8192
)

var (
	mcpSessionPath = regexp.MustCompile(`^/v1/sessions/session_[a-f0-9]{24}/mcp$`)
	mcpDatasetID   = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,128}$`)
)

type scope struct {
	ctx        context.Context
	memory     *store.Memory
	pages      []string
	datasets   []string
	endpoint   string
	capability string
	apiPort    int
}

func newScope(ctx context.Context, memory *store.Memory, pages, datasets []string, port, apiPort int, sessionID string) (*scope, error) {
	for _, ids := range [][]string{pages, datasets} {
		if len(ids) > 50 {
			return nil, errors.New("invalid MCP resource scope")
		}
		for _, id := range ids {
			if id == "" || len(id) > 160 {
				return nil, errors.New("invalid MCP resource scope")
			}
		}
	}
	for _, id := range datasets {
		if !mcpDatasetID.MatchString(id) {
			return nil, errors.New("invalid dataset ID")
		}
	}
	for _, id := range pages {
		page, err := memory.Get(id)
		if err != nil {
			return nil, err
		}
		if !page.Exists {
			return nil, errors.New("selected Memory page no longer exists")
		}
	}
	key := make([]byte, 32)
	if _, err := rand.Read(key); err != nil {
		return nil, err
	}
	s := &scope{
		ctx: ctx, memory: memory, pages: uniqueIDs(pages), datasets: uniqueIDs(datasets),
		endpoint:   fmt.Sprintf("http://127.0.0.1:%d/v1/sessions/%s/mcp", port, sessionID),
		capability: base64.RawURLEncoding.EncodeToString(key), apiPort: apiPort,
	}
	if err := validateMCPEndpoint(s.endpoint, s.capability); err != nil {
		return nil, err
	}
	return s, nil
}

func uniqueIDs(ids []string) []string {
	result := make([]string, 0, len(ids))
	for _, id := range ids {
		if !slices.Contains(result, id) {
			result = append(result, id)
		}
	}
	return result
}

func (s *scope) descriptor() map[string]any {
	executable, _ := os.Executable()
	return map[string]any{
		"command": executable, "args": []string{"--harness-mcp"},
		"env": object{"RAGFLOW_MCP_ENDPOINT": s.endpoint, "RAGFLOW_MCP_CAPABILITY": s.capability},
	}
}

func (s *scope) tools() []object {
	tools := make([]object, 0, 3)
	add := func(name, description, key string, property object) {
		tools = append(tools, object{
			"name": name, "description": description,
			"inputSchema": object{"type": "object", "properties": object{key: property}, "required": []string{key}, "additionalProperties": false},
			"annotations": object{"readOnlyHint": true, "destructiveHint": false, "openWorldHint": false},
		})
	}
	if len(s.pages) > 0 {
		add("ragflow_memory_read", "Read a Memory page explicitly selected for this session.", "id", object{"type": "string", "enum": s.pages})
		add("ragflow_memory_search", "Find cited lines within Memory pages explicitly selected for this session.", "query", object{"type": "string", "minLength": 1, "maxLength": 512})
	}
	if len(s.datasets) > 0 {
		add("ragflow_knowledge_search", "Search Knowledge datasets explicitly selected for this session.", "query", object{"type": "string", "minLength": 1, "maxLength": 2000})
	}
	return tools
}

func mcpError(id any, code int, message string) object {
	return object{"jsonrpc": "2.0", "id": id, "error": object{"code": code, "message": message}}
}

func mcpText(value any) (object, error) {
	text, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	result := object{"content": []object{{"type": "text", "text": string(text)}}}
	encoded, err := json.Marshal(result)
	if err != nil {
		return nil, err
	}
	if len(encoded) > mcpMaxReplyBytes-4096 {
		return nil, errors.New("MCP result exceeds the response limit")
	}
	return result, nil
}

func (s *scope) dispatch(ctx context.Context, message json.RawMessage) any {
	var request map[string]json.RawMessage
	if json.Unmarshal(message, &request) != nil || request == nil {
		return mcpError(nil, -32600, "Invalid Request")
	}
	var version string
	var method *string
	id, hasID := request["id"]
	if json.Unmarshal(request["jsonrpc"], &version) != nil || version != "2.0" ||
		json.Unmarshal(request["method"], &method) != nil || method == nil {
		if !hasID {
			id = json.RawMessage("null")
		}
		return mcpError(id, -32600, "Invalid Request")
	}
	if !hasID {
		return nil
	}
	response := object{"jsonrpc": "2.0", "id": id}
	switch *method {
	case "initialize":
		var params struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		_ = json.Unmarshal(request["params"], &params)
		versions := []string{"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}
		if !slices.Contains(versions, params.ProtocolVersion) {
			params.ProtocolVersion = versions[len(versions)-1]
		}
		response["result"] = object{"protocolVersion": params.ProtocolVersion, "capabilities": object{"tools": object{}}, "serverInfo": object{"name": "ragflow-session-context", "version": "0.1.0"}}
	case "ping":
		response["result"] = object{}
	case "tools/list":
		response["result"] = object{"tools": s.tools()}
	case "tools/call":
		result, err := s.call(ctx, request["params"])
		if err != nil {
			result, _ = mcpText(object{"error": "Context unavailable, invalid arguments, or resource outside the approved session scope."})
			result["isError"] = true
		}
		response["result"] = result
	default:
		return mcpError(id, -32601, "Method not found")
	}
	return response
}

func (s *scope) call(ctx context.Context, raw json.RawMessage) (object, error) {
	var params struct {
		Name      string                     `json:"name"`
		Arguments map[string]json.RawMessage `json:"arguments"`
	}
	if json.Unmarshal(raw, &params) != nil || len(params.Arguments) != 1 {
		return nil, errors.New("invalid MCP arguments")
	}
	key, limit := "query", 2000
	if params.Name == "ragflow_memory_read" {
		key = "id"
	} else if params.Name == "ragflow_memory_search" {
		limit = 512
	}
	var value string
	if json.Unmarshal(params.Arguments[key], &value) != nil || strings.TrimSpace(value) == "" || utf8.RuneCountInString(value) > limit {
		return nil, errors.New("invalid MCP arguments")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var result any
	var err error
	switch {
	case params.Name == "ragflow_memory_read" && slices.Contains(s.pages, value):
		result, err = s.memory.Get(value)
	case params.Name == "ragflow_memory_search" && len(s.pages) > 0:
		result, err = s.memory.Search(value, s.pages)
	case params.Name == "ragflow_knowledge_search" && len(s.datasets) > 0:
		result, err = s.searchKnowledge(ctx, value)
	default:
		return nil, errors.New("invalid MCP tool call")
	}
	if err != nil {
		return nil, err
	}
	return mcpText(result)
}

func (s *scope) searchKnowledge(ctx context.Context, question string) (any, error) {
	ctx, cancel := context.WithTimeout(ctx, 25*time.Second)
	defer cancel()
	body, err := json.Marshal(object{"dataset_ids": s.datasets, "question": question, "page_size": 5})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/api/v1/retrieval", s.apiPort), bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	client := mcpClient()
	defer client.CloseIdleConnections()
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, errors.New("Knowledge retrieval unavailable")
	}
	raw, err := readMCPResponse(resp.Body, mcpMaxBytes)
	if err != nil {
		return nil, err
	}
	var result struct {
		Code *int `json:"code"`
		Data struct {
			Chunks []object `json:"chunks"`
		} `json:"data"`
	}
	if json.Unmarshal(raw, &result) != nil || result.Code == nil || *result.Code != 0 || result.Data.Chunks == nil {
		return nil, errors.New("invalid retrieval response")
	}
	chunks := make([]object, 0, 5)
	for _, chunk := range result.Data.Chunks {
		datasetID, _ := chunk["dataset_id"].(string)
		if datasetID == "" {
			datasetID, _ = chunk["kb_id"].(string)
		}
		if !slices.Contains(s.datasets, datasetID) {
			continue
		}
		documentName := chunk["document_keyword"]
		if documentName == nil {
			documentName = chunk["document_name"]
		}
		chunks = append(chunks, object{"dataset_id": datasetID, "id": chunk["id"], "document_id": chunk["document_id"], "document_name": documentName, "content": chunk["content"]})
		if len(chunks) == 5 {
			break
		}
	}
	return chunks, nil
}

func validateMCPEndpoint(endpoint, capability string) error {
	u, err := url.Parse(endpoint)
	if err != nil || u.Scheme != "http" || u.Hostname() != "127.0.0.1" || u.User != nil ||
		u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || !mcpSessionPath.MatchString(u.EscapedPath()) || len(capability) < 32 {
		return errors.New("MCP requires a loopback session endpoint and capability")
	}
	return nil
}

func mcpClient() *http.Client {
	return &http.Client{
		Transport: &http.Transport{Proxy: nil},
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return errors.New("MCP redirects are not allowed")
		},
	}
}

func readMCPResponse(reader io.Reader, limit int64) (json.RawMessage, error) {
	raw, err := io.ReadAll(io.LimitReader(reader, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) > limit || !utf8.Valid(raw) || !json.Valid(raw) {
		return nil, errors.New("invalid or oversized MCP response")
	}
	return raw, nil
}

func RunMCP(ctx context.Context) error {
	endpoint, capability := os.Getenv("RAGFLOW_MCP_ENDPOINT"), os.Getenv("RAGFLOW_MCP_CAPABILITY")
	if err := validateMCPEndpoint(endpoint, capability); err != nil {
		return err
	}
	stop := context.AfterFunc(ctx, func() { _ = os.Stdin.Close() })
	defer stop()
	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 4096), mcpMaxBytes+2)
	output := json.NewEncoder(os.Stdout)
	client := mcpClient()
	defer client.CloseIdleConnections()
	for scanner.Scan() {
		frame := scanner.Bytes()
		if len(frame) > mcpMaxBytes {
			return errors.New("MCP frame exceeds the request limit")
		}
		if len(frame) == 0 {
			continue
		}
		var message map[string]json.RawMessage
		if !utf8.Valid(frame) || !json.Valid(frame) {
			if err := output.Encode(mcpError(nil, -32700, "Parse error")); err != nil {
				return err
			}
			continue
		}
		if json.Unmarshal(frame, &message) != nil {
			continue
		}
		id, hasID := message["id"]
		if !hasID {
			continue
		}
		callCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
		req, err := http.NewRequestWithContext(callCtx, http.MethodPost, endpoint, bytes.NewReader(frame))
		var reply any
		if err == nil {
			req.Header.Set("Authorization", "Bearer "+capability)
			req.Header.Set("Content-Type", "application/json")
			var response *http.Response
			response, err = client.Do(req)
			if err == nil {
				if response.StatusCode >= 200 && response.StatusCode < 300 {
					reply, err = readMCPResponse(response.Body, mcpMaxReplyBytes)
				} else {
					err = errors.New("MCP endpoint unavailable")
				}
				response.Body.Close()
			}
		}
		cancel()
		if err != nil {
			reply = mcpError(id, -32603, "Session context unavailable")
		}
		if raw, ok := reply.(json.RawMessage); ok && bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
			continue
		}
		if err := output.Encode(reply); err != nil {
			return err
		}
	}
	return scanner.Err()
}
