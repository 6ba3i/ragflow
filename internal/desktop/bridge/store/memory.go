package store

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

type Page struct {
	Path      string `json:"path"`
	Content   string `json:"content"`
	Revision  string `json:"revision"`
	Exists    bool   `json:"exists"`
	Protected bool   `json:"protected"`
	Warning   string `json:"warning,omitempty"`
	Skipped   bool   `json:"skipped,omitempty"`
	Reason    string `json:"reason,omitempty"`
	Omitted   int    `json:"omitted,omitempty"`
}

type memoryState struct {
	Protected bool         `json:"protected"`
	Revision  string       `json:"revision"`
	Previous  *memoryState `json:"previous,omitempty"`
}

type Memory struct {
	root    string
	archive string
	mu      sync.Mutex
}

var pagePattern = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,120}\.md$`)
var revisionPattern = regexp.MustCompile(`^[a-f0-9]{64}$`)
var searchTerms = regexp.MustCompile(`[\p{L}\p{N}_-]+`)

func NewMemory(home string) *Memory {
	return &Memory{root: filepath.Join(home, "memory"), archive: filepath.Join(home, "memory-history")}
}

func pageName(name string) (string, error) {
	if name == "" {
		name = "MEMORY.md"
	}
	if !pagePattern.MatchString(name) {
		return "", failure(400, "invalid memory page name")
	}
	return name, nil
}

func (m *Memory) Get(name string) (Page, error) {
	name, err := pageName(name)
	if err != nil {
		return Page{}, err
	}
	content, err := readFile(m.root, name, maxBytes)
	if err != nil {
		return Page{}, err
	}
	page := Page{Path: name, Content: string(content), Revision: digest(string(content)), Exists: content != nil}
	raw, err := readFile(m.archive, name+".state.json", 4096)
	if err != nil {
		return Page{}, err
	}
	var state *memoryState
	if raw != nil {
		if err := json.Unmarshal(raw, &state); err != nil {
			return Page{}, err
		}
	}
	if state != nil && state.Revision != page.Revision && state.Previous != nil && state.Previous.Revision == page.Revision {
		state = state.Previous
	}
	page.Protected = page.Exists && (state == nil || state.Protected || state.Revision != page.Revision)
	return page, nil
}

func directoryNames(path string) ([]os.DirEntry, error) {
	root, err := openDirectory(path, false)
	if errors.Is(err, os.ErrNotExist) {
		return []os.DirEntry{}, nil
	}
	if err != nil {
		return nil, err
	}
	defer root.Close()
	file, err := root.Open(".")
	if err != nil {
		return nil, err
	}
	defer file.Close()
	return file.ReadDir(-1)
}

func (m *Memory) names() ([]string, error) {
	entries, err := directoryNames(m.root)
	if err != nil {
		return nil, err
	}
	names := []string{}
	for _, entry := range entries {
		if entry.Type().IsRegular() && pagePattern.MatchString(entry.Name()) {
			names = append(names, entry.Name())
		}
	}
	sort.Strings(names)
	return names, nil
}

func (m *Memory) List() ([]map[string]any, error) {
	names, err := m.names()
	if err != nil {
		return nil, err
	}
	pages := []map[string]any{}
	for _, name := range names {
		page, err := m.Get(name)
		if err != nil {
			return nil, err
		}
		pages = append(pages, map[string]any{"path": page.Path, "revision": page.Revision, "exists": page.Exists,
			"protected": page.Protected, "bytes": len(page.Content)})
	}
	return pages, nil
}

func (m *Memory) recordState(name string, state memoryState) error {
	content, err := json.Marshal(state)
	if err != nil {
		return err
	}
	return atomicWrite(m.archive, name+".state.json", content, false)
}

func (m *Memory) snapshot(page Page, source string) error {
	if !page.Exists {
		return nil
	}
	content, err := json.Marshal(struct {
		Page
		Source  string `json:"source"`
		SavedAt string `json:"savedAt"`
	}{page, source, time.Now().UTC().Format(time.RFC3339Nano)})
	if err != nil {
		return err
	}
	err = atomicWrite(m.archive, page.Path+"."+page.Revision+".json", content, true)
	var conflict *Error
	if errors.As(err, &conflict) && conflict.Status == 409 {
		return nil
	}
	return err
}

func (m *Memory) Save(name, content, revision string) (Page, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.write(name, content, revision, "manual")
}

func (m *Memory) write(name, content, revision, source string) (Page, error) {
	name, err := pageName(name)
	if err != nil {
		return Page{}, err
	}
	if len(content) > maxBytes {
		return Page{}, failure(413, "memory content too large")
	}
	current, err := m.Get(name)
	if err != nil {
		return Page{}, err
	}
	conflict := func(revision string) (Page, error) {
		return Page{}, &Error{Status: 409, Message: "memory revision conflict", Revision: revision}
	}
	if current.Revision != revision {
		return conflict(current.Revision)
	}
	if !current.Exists {
		names, err := m.names()
		if err != nil {
			return Page{}, err
		}
		if len(names) >= 512 {
			return Page{}, failure(413, "memory page limit reached; update an existing page")
		}
	}
	if err := m.snapshot(current, "previous"); err != nil {
		return Page{}, err
	}
	latest, err := m.Get(name)
	if err != nil {
		return Page{}, err
	}
	if latest.Revision != revision || latest.Exists != current.Exists {
		return conflict(latest.Revision)
	}
	saved := Page{Path: name, Content: content, Revision: digest(content), Exists: true, Protected: source != "compiled"}
	state := memoryState{Protected: saved.Protected, Revision: saved.Revision}
	pending := state
	pending.Previous = &memoryState{Protected: current.Protected, Revision: current.Revision}
	if err := m.recordState(name, pending); err != nil {
		return Page{}, err
	}
	// shortcut: external editors cannot join this lock; use bridge saves for coordinated edits.
	if err := atomicWrite(m.root, name, []byte(content), !current.Exists); err != nil {
		actual, readErr := readFile(m.root, name, maxBytes)
		if readErr != nil || actual == nil || string(actual) != content {
			return Page{}, err
		}
		saved.Warning = "The saved content was confirmed on disk after a write error. "
	}
	if err := m.snapshot(saved, source); err != nil {
		saved.Warning += "The page was saved, but its new history entry could not be archived. "
	}
	if err := m.recordState(name, state); err != nil {
		saved.Warning += "The page was saved, but its protection metadata still needs finalization."
	}
	saved.Warning = strings.TrimSpace(saved.Warning)
	return saved, nil
}

func (m *Memory) History(name string) ([]map[string]any, error) {
	name, err := pageName(name)
	if err != nil {
		return nil, err
	}
	entries, err := directoryNames(m.archive)
	if err != nil {
		return nil, err
	}
	versions := []map[string]any{}
	for _, entry := range entries {
		revision, ok := strings.CutPrefix(entry.Name(), name+".")
		revision, suffix := strings.CutSuffix(revision, ".json")
		if !ok || !suffix || !revisionPattern.MatchString(revision) {
			continue
		}
		raw, err := readFile(m.archive, entry.Name(), 6*maxBytes+4096)
		if err != nil {
			return nil, err
		}
		if raw == nil {
			continue
		}
		var version map[string]any
		if err := json.Unmarshal(raw, &version); err != nil {
			return nil, err
		}
		content, ok := version["content"].(string)
		if !ok {
			return nil, failure(409, "memory history is inconsistent")
		}
		version["bytes"] = len(content)
		delete(version, "content")
		versions = append(versions, version)
	}
	sort.Slice(versions, func(i, j int) bool {
		left, _ := versions[i]["savedAt"].(string)
		right, _ := versions[j]["savedAt"].(string)
		return left > right
	})
	return versions, nil
}

func (m *Memory) Restore(name, revision, targetRevision string) (Page, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	name, err := pageName(name)
	if err != nil {
		return Page{}, err
	}
	if !revisionPattern.MatchString(targetRevision) {
		return Page{}, failure(400, "invalid memory history revision")
	}
	raw, err := readFile(m.archive, name+"."+targetRevision+".json", 6*maxBytes+4096)
	if err != nil {
		return Page{}, err
	}
	if raw == nil {
		return Page{}, failure(404, "memory history revision not found")
	}
	var stored Page
	if json.Unmarshal(raw, &stored) != nil || stored.Path != name || digest(stored.Content) != targetRevision {
		return Page{}, failure(409, "memory history is inconsistent")
	}
	return m.write(name, stored.Content, revision, "restore")
}

func (m *Memory) Compile(chat *Chat) (Page, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if chat.ID == "" || len(chat.ID) > 512 || len(chat.Provider) > 100 || len(chat.Messages) > 512 {
		return Page{}, failure(400, "memory source session and provider are required")
	}
	selected := []Message{}
	size, omitted := 0, 0
	for _, message := range chat.Messages {
		if message.Role != "user" && message.Role != "assistant" {
			continue
		}
		if message.Status != "" {
			omitted++
			continue
		}
		size += len(message.Text)
		if len(message.Text) > maxBytes {
			return Page{}, failure(400, "invalid memory source text")
		}
		selected = append(selected, message)
	}
	if size > maxBytes {
		return Page{}, failure(413, "memory source content too large")
	}
	if len(selected) == 0 {
		return Page{Skipped: true, Reason: "no conversation messages", Omitted: omitted}, nil
	}
	name := "conversation-" + digest(chat.ID)[:24] + ".md"
	current, err := m.Get(name)
	if err != nil {
		return Page{}, err
	}
	if current.Exists && current.Protected {
		current.Skipped, current.Reason, current.Omitted = true, "manual edits are protected", omitted
		return current, nil
	}
	var text strings.Builder
	fmt.Fprintf(&text, "# Conversation memory\n\nSource session %s\n\nProvider %s\n\nCreated %s\n\nCompilation preserves the opted-in conversation verbatim and makes no inferred claims.\n\n",
		plain(chat.ID), plain(chat.Provider), plain(chat.CreatedAt))
	for i, message := range selected {
		if i > 0 {
			text.WriteString("\n\n")
		}
		role := "Assistant"
		if message.Role == "user" {
			role = "User"
		}
		id := message.ID
		if id == "" {
			id = fmt.Sprint(i + 1)
		}
		fmt.Fprintf(&text, "## %s\n\nSource message %s", role, plain(id))
		if message.TurnID != "" {
			fmt.Fprintf(&text, ", turn %s", plain(message.TurnID))
		}
		fmt.Fprintf(&text, "\n\n%s", message.Text)
	}
	text.WriteByte('\n')
	if text.Len() > maxBytes {
		return Page{}, failure(413, "compiled Memory page exceeds 1 MiB including provenance")
	}
	if text.String() == current.Content {
		current.Omitted = omitted
		return current, nil
	}
	page, err := m.write(name, text.String(), current.Revision, "compiled")
	page.Omitted = omitted
	return page, err
}

func plain(value string) string {
	return truncate(strings.NewReplacer("\r", " ", "\n", " ", "`", " ").Replace(value), 512)
}

type SearchHit struct {
	Path     string `json:"path"`
	Revision string `json:"revision"`
	Line     int    `json:"line"`
	Citation string `json:"citation"`
	Snippet  string `json:"snippet"`
	Score    int    `json:"score"`
}

func (m *Memory) Search(query string, pages []string) ([]SearchHit, error) {
	if strings.TrimSpace(query) == "" || len([]rune(query)) > 512 {
		return nil, failure(400, "memory query is required and must not exceed 512 characters")
	}
	terms, seen := []string{}, map[string]bool{}
	for _, term := range searchTerms.FindAllString(strings.ToLower(query), -1) {
		if !seen[term] {
			terms, seen[term] = append(terms, term), true
		}
	}
	if len(terms) == 0 || len(terms) > 32 {
		return nil, failure(400, "memory query must contain between 1 and 32 terms")
	}
	if pages == nil {
		var err error
		pages, err = m.names()
		if err != nil {
			return nil, err
		}
	}
	if len(pages) > 512 {
		return nil, failure(413, "too many memory pages in search scope")
	}
	results, visited := []SearchHit{}, map[string]bool{}
	for _, name := range pages {
		if visited[name] {
			continue
		}
		visited[name] = true
		page, err := m.Get(name)
		if err != nil {
			return nil, err
		}
		if !page.Exists {
			continue
		}
		for line, value := range strings.Split(page.Content, "\n") {
			score, lower := 0, strings.ToLower(value)
			for _, term := range terms {
				if strings.Contains(lower, term) {
					score++
				}
			}
			if score == 0 {
				continue
			}
			results = append(results, SearchHit{name, page.Revision, line + 1, fmt.Sprintf("%s:%d", name, line+1), truncate(value, 500), score})
			sort.Slice(results, func(i, j int) bool {
				if results[i].Score != results[j].Score {
					return results[i].Score > results[j].Score
				}
				if results[i].Path != results[j].Path {
					return results[i].Path < results[j].Path
				}
				return results[i].Line < results[j].Line
			})
			if len(results) > 20 {
				results = results[:20]
			}
		}
	}
	return results, nil
}

func (m *Memory) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	action := strings.TrimPrefix(r.URL.Path, "/v1/memory")
	name := r.URL.Query().Get("page")
	var result any
	var err error
	switch {
	case r.Method == http.MethodGet && action == "":
		result, err = m.Get(name)
	case r.Method == http.MethodGet && action == "/pages":
		var pages []map[string]any
		pages, err = m.List()
		result = map[string]any{"pages": pages}
	case r.Method == http.MethodGet && action == "/history":
		var versions []map[string]any
		versions, err = m.History(name)
		result = map[string]any{"versions": versions}
	case r.Method == http.MethodGet && action == "/search":
		var results []SearchHit
		results, err = m.Search(r.URL.Query().Get("q"), nil)
		result = map[string]any{"results": results}
	case (r.Method == http.MethodPut && action == "") || (r.Method == http.MethodPost && action == "/restore"):
		var input struct {
			Path           string  `json:"path"`
			Content        *string `json:"content"`
			Revision       *string `json:"revision"`
			TargetRevision string  `json:"targetRevision"`
		}
		reader := http.MaxBytesReader(w, r.Body, 6*maxBytes+4096)
		decoder := json.NewDecoder(reader)
		err = decoder.Decode(&input)
		if err == nil {
			var extra any
			if decoder.Decode(&extra) != io.EOF {
				err = failure(400, "invalid request body")
			}
		}
		if err != nil {
			var tooLarge *http.MaxBytesError
			if errors.As(err, &tooLarge) {
				err = failure(413, "request body too large")
			} else {
				err = failure(400, "invalid request body")
			}
		} else if input.Revision == nil || (action == "" && input.Content == nil) {
			err = failure(400, "memory content and revision are required")
		} else if action == "/restore" {
			result, err = m.Restore(input.Path, *input.Revision, input.TargetRevision)
		} else {
			result, err = m.Save(input.Path, *input.Content, *input.Revision)
		}
	default:
		err = failure(404, "Not found")
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	if err != nil {
		var status *Error
		if !errors.As(err, &status) {
			status = &Error{Status: 500, Message: "Could not access desktop Memory."}
		}
		w.WriteHeader(status.Status)
		_ = json.NewEncoder(w).Encode(status)
		return
	}
	_ = json.NewEncoder(w).Encode(result)
}
