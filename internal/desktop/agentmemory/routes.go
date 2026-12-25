package agentmemory

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/netip"
	"net/url"
	"strconv"
	"strings"

	"github.com/gin-gonic/gin"

	"ragflow/internal/common"
)

// Register adds the contract to an /api/v1 group. It is intentionally not
// called by the application. authorize must verify trusted management authority,
// not merely loopback access or a host's agent token; nil denies all requests.
func Register(v1 *gin.RouterGroup, owner Service, authorize func(*gin.Context) bool) {
	h := handlers{owner: owner}
	group := v1.Group("", func(c *gin.Context) {
		if authorize == nil || !authorize(c) {
			common.Respond(c, http.StatusForbidden, common.CodeForbidden, nil, "trusted Desktop controls required")
			c.Abort()
			return
		}
		if owner == nil {
			common.Respond(c, http.StatusServiceUnavailable, common.CodeServerError, nil, "memory service is not connected")
			c.Abort()
		}
	})
	group.GET("/desktop/memories/:memory_id/vault", h.vault)
	group.GET("/desktop/memories/:memory_id/vault/changes", h.changes)
	group.GET("/system/agent-memory", h.settings)
	group.PUT("/system/agent-memory", h.updateSettings)
	group.GET("/system/agent-memory/mcp", h.mcp)
	group.PUT("/system/agent-memory/mcp", h.updateTools)
	group.GET("/system/agent-memory/access-log", h.accessLog)
}

type handlers struct{ owner Service }

func (h handlers) vault(c *gin.Context) {
	id := c.Param("memory_id")
	if !validText(id) {
		invalid(c, "memory_id is required")
		return
	}
	result, err := h.owner.Vault(c.Request.Context(), id)
	result.Writable = false
	respond(c, result, err)
}

func (h handlers) changes(c *gin.Context) {
	id, after := c.Param("memory_id"), c.Query("after")
	limit, err := queryLimit(c)
	if !validText(id) || !validText(after) || err != nil {
		invalid(c, "memory_id and after are required; limit must be 1-100")
		return
	}
	result, err := h.owner.Changes(c.Request.Context(), id, after, limit)
	if result.Items == nil {
		result.Items = []Change{}
	}
	respond(c, result, err)
}

func (h handlers) settings(c *gin.Context) {
	result, err := h.owner.Settings(c.Request.Context())
	respond(c, result, err)
}

func (h handlers) updateSettings(c *gin.Context) {
	var req SettingsUpdate
	if !decode(c, &req) {
		return
	}
	if req.DefaultMemoryID != nil && !validText(*req.DefaultMemoryID) {
		invalid(c, "default_memory_id must be nonempty")
		return
	}
	if req.DefaultHost != nil && !validHost(*req.DefaultHost) {
		invalid(c, "unknown default_host")
		return
	}
	for host, settings := range req.Hosts {
		if !validHost(host) || !validText(settings.MemoryID) {
			invalid(c, "hosts requires a known host and memory_id")
			return
		}
		switch settings.Mode {
		case "read_capture", "read_only", "disabled":
		default:
			invalid(c, "mode must be read_capture, read_only or disabled")
			return
		}
		if settings.PageWrite && settings.Mode != "read_capture" {
			invalid(c, "page_write requires read_capture")
			return
		}
		if settings.PageKinds != nil {
			for _, kind := range *settings.PageKinds {
				if !validText(kind) {
					invalid(c, "page_kinds must contain nonempty strings")
					return
				}
			}
		}
	}
	result, err := h.owner.UpdateSettings(c.Request.Context(), req)
	respond(c, result, err)
}

func (h handlers) mcp(c *gin.Context) {
	result, err := h.owner.MCP(c.Request.Context())
	if err == nil && result.Running && (result.Endpoint == nil || !localEndpoint(*result.Endpoint)) {
		err = errors.New("invalid local endpoint")
	}
	if !result.Running {
		result.Endpoint = nil
	}
	result.ClientConfig = map[string]string{"url": "${LOCAL_MCP_ENDPOINT}"}
	if result.Tools == nil {
		result.Tools = []string{}
	}
	if err == nil && !validTools(result.Tools) {
		err = errors.New("invalid tools")
	}
	respond(c, result, err)
}

func (h handlers) updateTools(c *gin.Context) {
	var req struct {
		EnabledTools *[]string `json:"enabled_tools"`
	}
	if !decode(c, &req) {
		return
	}
	if req.EnabledTools == nil || !validTools(*req.EnabledTools) {
		invalid(c, "enabled_tools must be an array of distinct supported memory tool names")
		return
	}
	result, err := h.owner.UpdateTools(c.Request.Context(), *req.EnabledTools)
	if result.EnabledTools == nil {
		result.EnabledTools = []string{}
	}
	respond(c, result, err)
}

func (h handlers) accessLog(c *gin.Context) {
	limit, err := queryLimit(c)
	query := AccessQuery{Host: c.Query("host"), Channel: c.Query("channel"), Limit: limit, Cursor: c.Query("cursor")}
	if err != nil || (query.Host != "" && !validHost(query.Host)) ||
		(query.Channel != "" && query.Channel != "mcp" && query.Channel != "hook") ||
		(query.Cursor != "" && !validText(query.Cursor)) {
		invalid(c, "invalid access-log filter or limit")
		return
	}
	result, err := h.owner.AccessLog(c.Request.Context(), query)
	if result.Items == nil {
		result.Items = []AccessEntry{}
	}
	respond(c, result, err)
}

func queryLimit(c *gin.Context) (int, error) {
	values, present := c.Request.URL.Query()["limit"]
	if !present {
		return 50, nil
	}
	if len(values) != 1 {
		return 0, errors.New("invalid limit")
	}
	limit, err := strconv.Atoi(values[0])
	if err != nil || limit < 1 || limit > 100 {
		return 0, errors.New("invalid limit")
	}
	return limit, nil
}

func decode(c *gin.Context, target any) bool {
	body, err := io.ReadAll(http.MaxBytesReader(c.Writer, c.Request.Body, 64<<10))
	body = bytes.TrimSpace(body)
	if err != nil || len(body) == 0 || body[0] != '{' {
		invalid(c, "expected a JSON object")
		return false
	}
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(target); err != nil {
		invalid(c, "invalid JSON request")
		return false
	}
	if err := decoder.Decode(new(any)); !errors.Is(err, io.EOF) {
		invalid(c, "expected one JSON object")
		return false
	}
	return true
}

func validText(value string) bool {
	return len(value) <= 4096 && strings.TrimSpace(value) != "" &&
		!strings.ContainsAny(value, "\x00\r\n")
}

func validHost(host string) bool {
	switch host {
	case "codex", "dsh", "codebuddy", "claude":
		return true
	}
	return false
}

func validTools(tools []string) bool {
	seen := make(map[string]bool, len(tools))
	for _, tool := range tools {
		switch tool {
		case "memory_search_facts", "memory_search_messages", "memory_read_record",
			"memory_search_pages", "memory_read_page", "memory_write_page", "memory_patch_page":
		default:
			return false
		}
		if seen[tool] {
			return false
		}
		seen[tool] = true
	}
	return true
}

func localEndpoint(value string) bool {
	endpoint, err := url.Parse(value)
	if err != nil || endpoint.Scheme != "http" || endpoint.User != nil ||
		endpoint.RawQuery != "" || endpoint.Fragment != "" {
		return false
	}
	address, err := netip.ParseAddr(endpoint.Hostname())
	return endpoint.Hostname() == "localhost" || (err == nil && address.IsLoopback())
}

func invalid(c *gin.Context, message string) {
	common.Respond(c, http.StatusBadRequest, common.CodeArgumentError, nil, message)
}

func respond(c *gin.Context, result any, err error) {
	if err != nil {
		common.Respond(c, http.StatusServiceUnavailable, common.CodeServerError, nil, "memory service request failed")
		return
	}
	common.RespondSuccess(c, result, "")
}
