package changes

import (
	"encoding/json"
	"regexp"
	"slices"
	"strconv"

	"ragflow/internal/desktop/bridge/store"
)

const (
	maxActions      = 128
	maxHistoryBytes = 512 * 1024
)

type activity struct {
	ID     string           `json:"id"`
	At     string           `json:"at,omitempty"`
	Tool   string           `json:"tool"`
	Status string           `json:"status"`
	Files  []map[string]any `json:"files"`
}

type savedHistory struct {
	Activity          []*activity `json:"activity"`
	ActivityTruncated bool        `json:"activityTruncated"`
	References        []string    `json:"references"`
}

type action struct {
	row     *activity
	before  *Snapshot
	targets *Targets
	turnID  string
}

// History is session-owned. Its caller serializes operations with session events.
type History struct {
	saved         savedHistory
	active        map[string]*action
	activeOrder   []string
	missingTarget bool
}

func outcome(status string) bool {
	return slices.Contains([]string{"completed", "failed", "declined", "cancelled"}, status)
}

func encodedBytes(value any) int {
	content, _ := json.Marshal(value)
	return len(content)
}

func earlierActivity(messages []store.Message) savedHistory {
	history := savedHistory{Activity: make([]*activity, 0), References: []string{}}
	for _, message := range messages {
		for _, decision := range message.Decisions {
			if decision.Status != "approved" {
				continue
			}
			status := decision.Outcome
			if !outcome(status) {
				status = "unknown"
			}
			history.Activity = append(history.Activity, &activity{
				ID: "prior-" + strconv.Itoa(len(history.Activity)), Tool: "Earlier approval",
				Status: status, Files: []map[string]any{},
			})
		}
	}
	if len(history.Activity) > maxActions {
		history.Activity = history.Activity[len(history.Activity)-maxActions:]
		history.ActivityTruncated = true
	}
	if len(history.Activity) != 0 {
		addReferences(&history, messages)
	}
	return history
}

func validHistory(raw json.RawMessage) bool {
	var history map[string]any
	if len(raw) > maxHistoryBytes || json.Unmarshal(raw, &history) != nil {
		return false
	}
	activity, actionsOK := history["activity"].([]any)
	references, referencesOK := history["references"].([]any)
	if !actionsOK || len(activity) > maxActions || !referencesOK || len(references) > 32 {
		return false
	}
	for _, reference := range references {
		if !visiblePath(stringValue(reference)) {
			return false
		}
	}
	for _, value := range activity {
		row := object(value)
		for _, key := range []string{"id", "tool", "status"} {
			if _, ok := row[key].(string); !ok {
				return false
			}
		}
		if value, present := row["at"]; present {
			if _, ok := value.(string); !ok {
				return false
			}
		}
		files, ok := row["files"].([]any)
		if !ok || len(files) > 32 {
			return false
		}
		for _, value := range files {
			file := object(value)
			if !visiblePath(stringValue(file["path"])) {
				return false
			}
			if _, ok := file["kind"].(string); !ok {
				return false
			}
			if value, present := file["verified"]; present {
				if _, ok := value.(bool); !ok {
					return false
				}
			}
			for _, key := range []string{"before", "after", "diff"} {
				if value, present := file[key]; present {
					text, ok := value.(string)
					if !ok || !visibleText(text) {
						return false
					}
				}
			}
		}
	}
	return true
}

func New(raw json.RawMessage, messages []store.Message) *History {
	history := &History{active: make(map[string]*action)}
	if len(raw) == 0 || string(raw) == "null" {
		history.saved = earlierActivity(messages)
		return history
	}
	if !validHistory(raw) || json.Unmarshal(raw, &history.saved) != nil {
		history.saved = earlierActivity(messages)
		history.saved.ActivityTruncated = true
		return history
	}
	for _, row := range history.saved.Activity {
		if row.Status == "pending" {
			row.Status = "unknown"
		}
	}
	return history
}

var referenceLink = regexp.MustCompile(`\]\((~?/[^()\r\n]+)\)`)

func addReferences(history *savedHistory, messages []store.Message) {
	for _, message := range messages {
		if message.Role != "assistant" || len(history.References) >= 32 {
			continue
		}
		for _, match := range referenceLink.FindAllStringSubmatch(message.Text, -1) {
			if visiblePath(match[1]) && !slices.Contains(history.References, match[1]) {
				history.References = append(history.References, match[1])
			}
			if len(history.References) >= 32 {
				break
			}
		}
	}
}

func (h *History) trim() {
	if len(h.saved.Activity) <= maxActions && encodedBytes(h.saved) <= maxHistoryBytes {
		return
	}
	h.saved.ActivityTruncated = true
	base := h.saved
	base.Activity = []*activity{}
	remaining := maxHistoryBytes - encodedBytes(base)
	for i := len(h.saved.Activity) - 1; i >= 0; i-- {
		row := h.saved.Activity[i]
		if encodedBytes(row)+1 > remaining {
			for j, file := range row.Files {
				stripped := map[string]any{"path": file["path"], "kind": file["kind"]}
				if verified, exists := file["verified"]; exists {
					stripped["verified"] = verified
				}
				row.Files[j] = stripped
			}
		}
		remaining -= encodedBytes(row) + 1
		if remaining < 0 || len(h.saved.Activity)-i > maxActions {
			h.saved.Activity = h.saved.Activity[i+1:]
			break
		}
	}
}

func (h *History) Approve(event map[string]any, targets *Targets, before *Snapshot) {
	itemID, requestID := stringValue(event["itemId"]), stringValue(event["requestId"])
	status := "unknown"
	if itemID != "" {
		status = "pending"
	}
	row := &activity{ID: requestID, At: timestamp(), Tool: targets.tool, Status: status, Files: targets.files}
	if len(row.Files) == 0 {
		h.missingTarget = true
	}
	h.saved.Activity = append(h.saved.Activity, row)
	h.trim()
	key := itemID
	if key == "" {
		key = requestID
	}
	if previous, exists := h.active[key]; exists {
		h.removeAction(key)
		h.settle(previous, "unknown")
	}
	if len(h.active) >= 32 {
		row.Status = "unknown"
		h.saved.ActivityTruncated = true
		return
	}
	h.active[key] = &action{row: row, before: before, targets: targets, turnID: stringValue(event["turnId"])}
	h.activeOrder = append(h.activeOrder, key)
}

func (h *History) removeAction(key string) {
	delete(h.active, key)
	h.activeOrder = slices.DeleteFunc(h.activeOrder, func(candidate string) bool { return candidate == key })
}

func (h *History) Finish() {
	for _, key := range h.activeOrder {
		h.settle(h.active[key], "unknown")
	}
	clear(h.active)
	h.activeOrder = nil
}

func (h *History) Update(event map[string]any) {
	if event["type"] == "turn_completed" {
		h.Finish()
		return
	}
	status := stringValue(event["status"])
	if event["type"] != "tool_update" || !outcome(status) {
		return
	}
	key := stringValue(event["itemId"])
	action := h.active[key]
	turnID := stringValue(event["turnId"])
	if action == nil || action.turnID != "" && turnID != "" && action.turnID != turnID {
		return
	}
	h.removeAction(key)
	h.settle(action, status)
}

func (h *History) settle(action *action, status string) {
	action.row.Status = status
	if action.before == nil || len(action.before.records) == 0 {
		return
	}
	after := action.targets.Capture()
	for i, file := range action.row.Files {
		path := stringValue(file["path"])
		old, oldKnown := action.before.records[path]
		current, currentKnown := after.records[path]
		if !oldKnown || !currentKnown {
			continue
		}
		same := old == nil && current == nil || old != nil && current != nil && old.Signature == current.Signature
		kind := "modified"
		switch {
		case same:
			kind = "unchanged"
		case old == nil:
			kind = "added"
		case current == nil:
			kind = "deleted"
		}
		result := map[string]any{"path": path, "verified": true, "kind": kind}
		if !same && (old == nil || old.Text != nil) && (current == nil || current.Text != nil) {
			result["before"], result["after"] = "", ""
			if old != nil {
				result["before"] = *old.Text
			}
			if current != nil {
				result["after"] = *current.Text
			}
		}
		action.row.Files[i] = result
	}
	h.trim()
}

func (h *History) CompleteTurn(messages []store.Message, turnID string) {
	if h.missingTarget && turnID != "" {
		current := make([]store.Message, 0)
		for _, message := range messages {
			if message.TurnID == turnID {
				current = append(current, message)
			}
		}
		addReferences(&h.saved, current)
		h.trim()
	}
	h.missingTarget = false
}

func (h *History) Report() json.RawMessage {
	content, _ := json.Marshal(h.saved)
	return content
}
