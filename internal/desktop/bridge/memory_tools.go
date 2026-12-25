package bridge

import (
	"bytes"
	"context"
	"encoding/json"
	"path"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// MemoryService owns the trusted binding, page-kind checks and immediate revocation.
// Integration is intentionally unconnected until that service is available.
type memoryToolService interface {
	CallMemoryTool(context.Context, string, memoryToolArguments) (any, error)
}

type memoryToolPolicy struct {
	MemoryID     string
	Mode         string
	PageWrite    bool
	PageKinds    []string
	EnabledTools []string
}

type memoryToolArguments struct {
	Query        string  `json:"query,omitempty"`
	Limit        int     `json:"limit,omitempty"`
	PreviewChars int     `json:"preview_chars,omitempty"`
	Host         string  `json:"host,omitempty"`
	AgentID      string  `json:"agent_id,omitempty"`
	SessionID    string  `json:"session_id,omitempty"`
	UserID       string  `json:"user_id,omitempty"`
	ID           string  `json:"id,omitempty"`
	Kind         string  `json:"kind,omitempty"`
	PathPrefix   string  `json:"path_prefix,omitempty"`
	Mode         string  `json:"mode,omitempty"`
	Cursor       string  `json:"cursor,omitempty"`
	PageID       string  `json:"page_id,omitempty"`
	Path         string  `json:"path,omitempty"`
	ContentMD    *string `json:"content_md,omitempty"`
	Op           string  `json:"op,omitempty"`
	SectionID    string  `json:"section_id,omitempty"`
}

type memoryToolError struct{ code, message string }

func (e *memoryToolError) Error() string { return e.message }

func invalidMemoryArguments() error {
	return &memoryToolError{"INVALID_ARGUMENT", "Arguments do not match the selected tool schema."}
}

var memoryPageKinds = []string{"concept", "entity", "topic", "decision", "gotcha", "session", "note"}

func memoryToolDefinitions() []object {
	text := object{"type": "string"}
	nonempty := object{"type": "string", "minLength": 1}
	limit := object{"type": "integer", "minimum": 1, "maximum": 100, "default": 10}
	kind := object{"type": "string", "enum": memoryPageKinds}
	definitions := []object{}
	add := func(name, description string, properties object, required []string, write bool) {
		schema := object{"type": "object", "properties": properties, "additionalProperties": false}
		if len(required) > 0 {
			schema["required"] = required
		}
		if name == "memory_read_page" || name == "memory_write_page" {
			schema["oneOf"] = []object{{"required": []string{"page_id"}, "not": object{"required": []string{"path"}}}, {"required": []string{"path"}, "not": object{"required": []string{"page_id"}}}}
		}
		if name == "memory_write_page" {
			schema["allOf"] = []object{{"if": object{"required": []string{"page_id"}}, "then": object{"not": object{"required": []string{"kind"}}}}}
		}
		if name == "memory_patch_page" {
			schema["oneOf"] = []object{
				{"properties": object{"op": object{"const": "append"}}, "not": object{"required": []string{"section_id"}}},
				{"properties": object{"op": object{"const": "replace_section"}}, "required": []string{"section_id"}},
			}
		}
		definitions = append(definitions, object{"name": name, "description": description, "inputSchema": schema,
			"annotations": object{"readOnlyHint": !write, "destructiveHint": write, "openWorldHint": false}})
	}
	for _, entry := range []struct{ name, description string }{
		{"memory_search_facts", "Search facts and observations in the trusted session Memory."},
		{"memory_search_messages", "Search original messages in the trusted session Memory."},
	} {
		add(entry.name, entry.description, object{"query": text, "limit": limit,
			"preview_chars": object{"type": "integer", "minimum": 1, "default": 500},
			"host":          text, "agent_id": text, "session_id": text, "user_id": text}, nil, false)
	}
	add("memory_read_record", "Read a complete fact, observation or raw message by ID.", object{"id": nonempty}, []string{"id"}, false)
	add("memory_search_pages", "Search authorized Knowledge pages in the trusted session Memory.",
		object{"query": nonempty, "kind": kind, "path_prefix": text,
			"mode": object{"type": "string", "enum": []string{"keyword", "semantic", "hybrid"}}, "limit": limit, "cursor": text},
		[]string{"query"}, false)
	add("memory_read_page", "Read a page by page_id or exact relative Markdown path.",
		object{"page_id": nonempty, "path": nonempty}, nil, false)
	add("memory_write_page", "Create or replace a page through MemoryService.",
		object{"page_id": nonempty, "path": nonempty, "kind": kind, "content_md": text}, []string{"content_md"}, true)
	add("memory_patch_page", "Append exact text or replace the body of a named section through MemoryService.",
		object{"page_id": nonempty, "op": object{"type": "string", "enum": []string{"append", "replace_section"}}, "section_id": nonempty, "content_md": text},
		[]string{"page_id", "op", "content_md"}, true)
	return definitions
}

func (s *scope) memoryToolPolicy() memoryToolPolicy {
	if s.toolsPolicy != nil {
		return s.toolsPolicy()
	}
	if len(s.pages) > 0 {
		return memoryToolPolicy{Mode: "read_only", PageKinds: []string{"note"},
			EnabledTools: []string{"memory_search_pages", "memory_read_page"}}
	}
	return memoryToolPolicy{}
}

func (s *scope) memoryToolAllowed(name string, policy memoryToolPolicy) bool {
	if !slices.Contains(policy.EnabledTools, name) || (policy.Mode != "read_only" && policy.Mode != "read_capture") {
		return false
	}
	if policy.MemoryID == "" && len(s.pages) == 0 {
		return false
	}
	switch name {
	case "memory_search_facts", "memory_search_messages", "memory_read_record":
		return policy.MemoryID != ""
	case "memory_search_pages", "memory_read_page":
		return policy.PageKinds == nil || len(policy.PageKinds) > 0
	case "memory_write_page", "memory_patch_page":
		return policy.MemoryID != "" && policy.Mode == "read_capture" && policy.PageWrite &&
			(policy.PageKinds == nil || len(policy.PageKinds) > 0)
	}
	return false
}

func (s *scope) callMemoryTool(ctx context.Context, name string, raw map[string]json.RawMessage) (object, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	policy := s.memoryToolPolicy()
	if !s.memoryToolAllowed(name, policy) {
		return nil, &memoryToolError{"PERMISSION_DENIED", "The tool is not enabled for the current session permissions."}
	}
	args, err := validateMemoryArguments(name, raw)
	if err != nil {
		return nil, err
	}
	if args.Kind != "" && policy.PageKinds != nil && !slices.Contains(policy.PageKinds, args.Kind) {
		return nil, &memoryToolError{"PERMISSION_DENIED", "The requested page kind is not authorized."}
	}
	if s.toolsService != nil && policy.MemoryID != "" {
		result, err := s.toolsService.CallMemoryTool(ctx, name, args)
		if err != nil {
			return nil, err
		}
		return mcpText(result)
	}
	if policy.MemoryID != "" || (name != "memory_read_page" && name != "memory_search_pages") {
		return nil, &memoryToolError{"SERVICE_UNAVAILABLE", "MemoryService is not connected."}
	}
	return s.callSelectedPages(name, args)
}

func validateMemoryArguments(name string, raw map[string]json.RawMessage) (memoryToolArguments, error) {
	var args memoryToolArguments
	var schema object
	for _, tool := range memoryToolDefinitions() {
		if tool["name"] == name {
			schema = tool["inputSchema"].(object)
			break
		}
	}
	if schema == nil {
		return args, invalidMemoryArguments()
	}
	if raw == nil {
		raw = map[string]json.RawMessage{}
	}
	properties := schema["properties"].(object)
	for key, value := range raw {
		property, ok := properties[key].(object)
		if !ok || bytes.Equal(bytes.TrimSpace(value), []byte("null")) {
			return args, invalidMemoryArguments()
		}
		switch property["type"] {
		case "string":
			var text string
			if json.Unmarshal(value, &text) != nil || !utf8.ValidString(text) {
				return args, invalidMemoryArguments()
			}
			if property["minLength"] != nil && strings.TrimSpace(text) == "" {
				return args, invalidMemoryArguments()
			}
			if enum, ok := property["enum"].([]string); ok && !slices.Contains(enum, text) {
				return args, invalidMemoryArguments()
			}
		case "integer":
			var valueInt int
			if json.Unmarshal(value, &valueInt) != nil || valueInt < 1 || (key == "limit" && valueInt > 100) {
				return args, invalidMemoryArguments()
			}
		}
	}
	required, _ := schema["required"].([]string)
	for _, key := range required {
		if _, ok := raw[key]; !ok {
			return args, invalidMemoryArguments()
		}
	}
	encoded, err := json.Marshal(raw)
	if err != nil || json.Unmarshal(encoded, &args) != nil {
		return args, invalidMemoryArguments()
	}
	if properties["limit"] != nil && args.Limit == 0 {
		args.Limit = 10
	}
	if properties["preview_chars"] != nil && args.PreviewChars == 0 {
		args.PreviewChars = 500
	}
	if (args.Path != "" && !validMemoryPath(args.Path, true)) || (args.PathPrefix != "" && !validMemoryPath(args.PathPrefix, false)) {
		return args, invalidMemoryArguments()
	}
	if name == "memory_read_page" || name == "memory_write_page" {
		if (args.Path == "") == (args.PageID == "") || (name == "memory_write_page" && args.PageID != "" && args.Kind != "") {
			return args, invalidMemoryArguments()
		}
	}
	if name == "memory_patch_page" && ((args.Op == "append" && args.SectionID != "") || (args.Op == "replace_section" && args.SectionID == "")) {
		return args, invalidMemoryArguments()
	}
	return args, nil
}

func validMemoryPath(value string, markdown bool) bool {
	clean := strings.TrimSuffix(value, "/")
	return clean != "" && clean != "." && clean != ".." && !strings.HasPrefix(clean, "../") &&
		!strings.HasPrefix(clean, "/") && !strings.ContainsAny(value, "\\\x00") &&
		path.Clean(clean) == clean && (!markdown || strings.HasSuffix(value, ".md"))
}

func (s *scope) callSelectedPages(name string, args memoryToolArguments) (object, error) {
	// shortcut: selected Wiki pages retain path identities and content hashes until MemoryService owns them.
	if name == "memory_read_page" {
		id := args.Path
		if id == "" {
			id = args.PageID
		}
		if !slices.Contains(s.pages, id) {
			return nil, &memoryToolError{"PAGE_NOT_FOUND", "Page not found in the approved session scope."}
		}
		page, err := s.memory.Get(id)
		if err != nil {
			return nil, err
		}
		if !page.Exists {
			return nil, &memoryToolError{"PAGE_NOT_FOUND", "Page no longer exists."}
		}
		return mcpText(object{"page_id": page.Path, "path": page.Path, "title": strings.TrimSuffix(page.Path, ".md"),
			"kind": "note", "revision": page.Revision, "content_md": page.Content, "auto_update": false})
	}
	if args.Mode != "" && args.Mode != "keyword" {
		return nil, &memoryToolError{"MODE_UNAVAILABLE", "Only keyword search is available for selected Wiki pages."}
	}
	results := []object{}
	next := any(nil)
	if args.Kind != "" && args.Kind != "note" {
		return mcpText(object{"results": results, "next_cursor": next, "mode_used": "keyword"})
	}
	value, err := s.memory.Search(args.Query, s.pages)
	if err != nil {
		return nil, err
	}
	var hits []struct {
		Path, Revision, Snippet string
		Line                    int
	}
	encoded, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(encoded, &hits); err != nil {
		return nil, err
	}
	offset := 0
	if args.Cursor != "" {
		offset, err = strconv.Atoi(args.Cursor)
		if err != nil || offset < 0 || offset > len(hits) {
			return nil, invalidMemoryArguments()
		}
	}
	for i := offset; i < len(hits); i++ {
		hit := hits[i]
		if args.PathPrefix != "" && !strings.HasPrefix(hit.Path, args.PathPrefix) {
			continue
		}
		if len(results) == args.Limit {
			next = strconv.Itoa(i)
			break
		}
		results = append(results, object{"page_id": hit.Path, "path": hit.Path,
			"title": strings.TrimSuffix(hit.Path, ".md"), "kind": "note", "revision": hit.Revision,
			"line": hit.Line, "snippet": hit.Snippet, "source_ids": []string{}})
	}
	return mcpText(object{"results": results, "next_cursor": next, "mode_used": "keyword"})
}
