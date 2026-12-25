// Package agentmemory defines the disconnected Desktop memory HTTP contract.
package agentmemory

import "context"

// Service is supplied by the memory owner. It must resolve identity from the
// trusted request context, authorize every memory, and enforce revocation and
// per-turn bindings. These handlers never read or write vault files.
type Service interface {
	Vault(context.Context, string) (Vault, error)
	Changes(context.Context, string, string, int) (Changes, error)
	Settings(context.Context) (Settings, error)
	UpdateSettings(context.Context, SettingsUpdate) (Settings, error)
	MCP(context.Context) (MCP, error)
	UpdateTools(context.Context, []string) (ToolSettings, error)
	AccessLog(context.Context, AccessQuery) (AccessLog, error)
}

type Vault struct {
	MemoryID     string `json:"memory_id"`
	RootPath     string `json:"root_path"`
	Writable     bool   `json:"writable"`
	ChangeCursor string `json:"change_cursor"`
}

type Change struct {
	Event      string `json:"event"`
	Origin     string `json:"origin"`
	PageID     string `json:"page_id"`
	Path       string `json:"path"`
	OldPath    string `json:"old_path,omitempty"`
	Revision   int64  `json:"revision"`
	AutoUpdate bool   `json:"auto_update"`
}

type Changes struct {
	Items         []Change `json:"items"`
	NextCursor    string   `json:"next_cursor"`
	ResetRequired bool     `json:"reset_required"`
}

type HostSettings struct {
	MemoryID      string    `json:"memory_id"`
	Mode          string    `json:"mode"`
	RemindEnabled bool      `json:"remind_enabled"`
	PageKinds     *[]string `json:"page_kinds,omitempty"`
	PageWrite     bool      `json:"page_write"`
}

type Settings struct {
	DefaultMemoryID string                  `json:"default_memory_id"`
	DefaultHost     string                  `json:"default_host"`
	Hosts           map[string]HostSettings `json:"hosts"`
}

type SettingsUpdate struct {
	DefaultMemoryID *string                 `json:"default_memory_id,omitempty"`
	DefaultHost     *string                 `json:"default_host,omitempty"`
	Hosts           map[string]HostSettings `json:"hosts,omitempty"`
}

type MCP struct {
	Running      bool              `json:"running"`
	Endpoint     *string           `json:"endpoint"`
	Tools        []string          `json:"tools"`
	ClientConfig map[string]string `json:"client_config"`
}

type ToolSettings struct {
	EnabledTools []string `json:"enabled_tools"`
}

type AccessQuery struct {
	Host    string
	Channel string
	Limit   int
	Cursor  string
}

type AccessEntry struct {
	At         string `json:"at"`
	Host       string `json:"host"`
	Channel    string `json:"channel"`
	Operation  string `json:"operation"`
	Status     string `json:"status"`
	DurationMS int64  `json:"duration_ms"`
}

type AccessLog struct {
	Items      []AccessEntry `json:"items"`
	NextCursor *string       `json:"next_cursor"`
}
