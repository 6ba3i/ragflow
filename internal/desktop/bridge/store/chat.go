package store

import (
	"encoding/json"
	"errors"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

type Decision struct {
	Status  string `json:"status"`
	Outcome string `json:"outcome,omitempty"`
}

type Message struct {
	ID           string     `json:"id"`
	Role         string     `json:"role"`
	Text         string     `json:"text"`
	TurnID       string     `json:"turnId,omitempty"`
	Status       string     `json:"status,omitempty"`
	SubmissionID string     `json:"submissionId,omitempty"`
	Fingerprint  string     `json:"fingerprint,omitempty"`
	Decisions    []Decision `json:"decisions,omitempty"`
}

type Agent struct {
	ID          string `json:"id"`
	ParentID    string `json:"parentId,omitempty"`
	ParentTool  string `json:"parentToolId,omitempty"`
	TurnID      string `json:"turnId,omitempty"`
	Name        string `json:"name,omitempty"`
	Description string `json:"description,omitempty"`
	Status      string `json:"status"`
	Activity    string `json:"activity,omitempty"`
}

type Chat struct {
	ID        string          `json:"id"`
	Provider  string          `json:"provider"`
	CreatedAt string          `json:"createdAt"`
	NativeID  string          `json:"nativeId,omitempty"`
	Model     string          `json:"model,omitempty"`
	Messages  []Message       `json:"messages"`
	Agents    []Agent         `json:"agents,omitempty"`
	Changes   json.RawMessage `json:"changes,omitempty"`
}

var chatID = regexp.MustCompile(`^session_[a-f0-9]{24}$`)

func Get(home, id string) (*Chat, error) {
	if !chatID.MatchString(id) {
		return nil, failure(400, "Invalid chat ID")
	}
	raw, err := readFile(filepath.Join(home, "chats"), id+".json", 8*maxBytes)
	if err != nil {
		return nil, err
	}
	if len(raw) == 0 {
		return nil, failure(404, "Saved chat unavailable")
	}
	var chat Chat
	if json.Unmarshal(raw, &chat) != nil || chat.ID != id || len(chat.Messages) > 512 || len(chat.Agents) > 64 {
		return nil, failure(409, "Invalid saved chat")
	}
	var stored struct {
		Provider *string `json:"provider"`
		NativeID *string `json:"nativeId"`
		Messages *[]struct {
			Role      *string `json:"role"`
			Text      *string `json:"text"`
			Decisions []struct {
				Status *string `json:"status"`
			} `json:"decisions"`
		} `json:"messages"`
	}
	if json.Unmarshal(raw, &stored) != nil || stored.Provider == nil || stored.Messages == nil {
		return nil, failure(409, "Invalid saved chat")
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return nil, failure(409, "Invalid saved chat")
	}
	if _, present := fields["nativeId"]; present && (stored.NativeID == nil || *stored.NativeID == "") {
		return nil, failure(409, "Invalid saved chat")
	}
	for _, message := range *stored.Messages {
		if message.Role == nil || message.Text == nil {
			return nil, failure(409, "Invalid saved chat")
		}
		for _, decision := range message.Decisions {
			if decision.Status == nil {
				return nil, failure(409, "Invalid saved chat")
			}
		}
	}
	if _, err := time.Parse(time.RFC3339Nano, chat.CreatedAt); err != nil {
		return nil, failure(409, "Invalid saved chat")
	}
	if len(chat.NativeID) > 1024 {
		return nil, failure(409, "Invalid saved chat")
	}
	for _, message := range chat.Messages {
		if (message.Role != "user" && message.Role != "assistant") || len(message.Decisions) > 32 {
			return nil, failure(409, "Invalid saved chat")
		}
	}
	for _, agent := range chat.Agents {
		if agent.ID == "" || len(agent.ID) > 1024 || len(agent.ParentID) > 1024 || len(agent.ParentTool) > 1024 ||
			len(agent.TurnID) > 1024 || len(agent.Name) > 200 || len(agent.Description) > 2000 || len(agent.Activity) > 500 {
			return nil, failure(409, "Invalid saved chat")
		}
	}
	return &chat, nil
}

func List(home string) (any, error) {
	root, err := openDirectory(filepath.Join(home, "chats"), true)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	directory, err := root.Open(".")
	if err != nil {
		return nil, err
	}
	defer directory.Close()
	names, err := directory.Readdirnames(-1)
	if err != nil {
		return nil, err
	}
	type summary struct {
		ID        string `json:"id"`
		Provider  string `json:"provider"`
		CreatedAt string `json:"createdAt"`
		Count     int    `json:"count"`
		Title     string `json:"title,omitempty"`
	}
	rows := []summary{}
	unreadable := 0
	for _, name := range names {
		id, ok := strings.CutSuffix(name, ".json")
		if !ok || !chatID.MatchString(id) {
			continue
		}
		chat, err := Get(home, id)
		if err != nil {
			unreadable++
			continue
		}
		row := summary{ID: id, Provider: chat.Provider, CreatedAt: chat.CreatedAt, Count: len(chat.Messages)}
		for _, message := range chat.Messages {
			if message.Role == "user" {
				row.Title = truncate(message.Text, 100)
				break
			}
		}
		rows = append(rows, row)
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].CreatedAt > rows[j].CreatedAt })
	return map[string]any{"chats": rows, "unreadable": unreadable}, nil
}

// Recorder belongs to a session; its caller serializes Record and Save.
type Recorder struct {
	chat       *Chat
	actions    map[string][2]int
	nextSave   time.Time
	size       int
	limitError error
}

func NewRecorder(chat *Chat) *Recorder {
	r := &Recorder{chat: chat, actions: make(map[string][2]int)}
	for _, message := range chat.Messages {
		r.size += len(message.Text)
	}
	if chat.Messages == nil {
		chat.Messages = []Message{}
	}
	return r
}

func (r *Recorder) Record(event map[string]any, turnID string) bool {
	text, hasText := event["text"].(string)
	kind, _ := event["type"].(string)
	status, _ := event["status"].(string)
	itemID, _ := event["itemId"].(string)
	if kind == "agent_update" {
		id, _ := event["agentId"].(string)
		if id == "" || len(id) > 1024 {
			return false
		}
		agent := Agent{ID: id, TurnID: turnID}
		agent.ParentID, _ = event["parentAgentId"].(string)
		agent.ParentTool, _ = event["parentToolId"].(string)
		agent.Name, _ = event["name"].(string)
		agent.Description, _ = event["description"].(string)
		agent.Status, _ = event["status"].(string)
		agent.Activity, _ = event["activity"].(string)
		if len(agent.ParentID) > 1024 || len(agent.ParentTool) > 1024 || len(agent.Name) > 200 ||
			len(agent.Description) > 2000 || len(agent.Activity) > 500 {
			return false
		}
		for i := range r.chat.Agents {
			if r.chat.Agents[i].ID == id && r.chat.Agents[i].TurnID == turnID {
				if agent.ParentID == "" {
					agent.ParentID = r.chat.Agents[i].ParentID
				}
				if agent.ParentTool == "" {
					agent.ParentTool = r.chat.Agents[i].ParentTool
				}
				if agent.Name == "" {
					agent.Name = r.chat.Agents[i].Name
				}
				if agent.Description == "" {
					agent.Description = r.chat.Agents[i].Description
				}
				if agent.Status == "" {
					agent.Status = r.chat.Agents[i].Status
				}
				if agent.Activity == "" {
					agent.Activity = r.chat.Agents[i].Activity
				}
				r.chat.Agents[i] = agent
				return true
			}
		}
		if len(r.chat.Agents) >= 64 {
			return false
		}
		if agent.Status == "" {
			agent.Status = "running"
		}
		r.chat.Agents = append(r.chat.Agents, agent)
		return true
	}
	if kind == "request_resolved" && event["kind"] == "approval" && turnID != "" {
		for i := len(r.chat.Messages) - 1; i >= 0; i-- {
			message := &r.chat.Messages[i]
			if message.TurnID == turnID && message.Role == "user" {
				if len(message.Decisions) >= 32 {
					return false
				}
				message.Decisions = append(message.Decisions, Decision{Status: status})
				if status == "approved" && itemID != "" {
					r.actions[itemID] = [2]int{i, len(message.Decisions) - 1}
				}
				return true
			}
		}
	}
	if kind == "tool_update" && terminalStatus(status) {
		if index, exists := r.actions[itemID]; exists {
			r.chat.Messages[index[0]].Decisions[index[1]].Outcome = status
			delete(r.actions, itemID)
			return true
		}
	}
	if kind == "turn_completed" || kind == "terminal" {
		clear(r.actions)
		if turnID == "" {
			return false
		}
		if kind == "terminal" {
			status = "interrupted"
		} else if status == "" {
			status = "failed"
		} else if status == "completed" || status == "end_turn" {
			status = ""
		}
		for i := range r.chat.Messages {
			if r.chat.Messages[i].TurnID == turnID {
				r.chat.Messages[i].Status = status
			}
		}
		return true
	}
	if kind == "models" {
		return len(r.chat.Messages) > 0 && turnID == ""
	}
	if r.limitError != nil || turnID == "" || !hasText ||
		(kind != "user_message" && kind != "assistant_delta" && kind != "assistant_message") {
		return false
	}
	role, id := "assistant", turnID+":"+itemID
	if itemID == "" {
		id = turnID + ":assistant"
	}
	if kind == "user_message" {
		role = "user"
		id, _ = event["id"].(string)
	}
	index := -1
	for i := range r.chat.Messages {
		if r.chat.Messages[i].ID == id {
			index = i
			break
		}
	}
	size := r.size + len(text)
	if index >= 0 && kind != "assistant_delta" {
		size -= len(r.chat.Messages[index].Text)
	}
	if size > maxBytes || (index < 0 && len(r.chat.Messages) >= 512) {
		r.limitError = failure(413, "Chat save limit reached. Earlier saved turns are still available.")
		return true
	}
	r.size = size
	if index >= 0 {
		if kind == "assistant_delta" {
			r.chat.Messages[index].Text += text
		} else {
			r.chat.Messages[index].Text = text
		}
	} else {
		message := Message{ID: id, TurnID: turnID, Role: role, Text: text}
		if role == "user" {
			message.SubmissionID, _ = event["submissionId"].(string)
			message.Fingerprint, _ = event["fingerprint"].(string)
		}
		r.chat.Messages = append(r.chat.Messages, message)
	}
	if role == "user" || time.Now().After(r.nextSave) {
		r.nextSave = time.Now().Add(5 * time.Second)
		return true
	}
	return false
}

func (r *Recorder) Save(home, checkpointTurn string) error {
	if r.limitError != nil {
		return r.limitError
	}
	if !chatID.MatchString(r.chat.ID) {
		return failure(400, "Invalid chat ID")
	}
	snapshot := *r.chat
	snapshot.Messages = append([]Message{}, r.chat.Messages...)
	snapshot.Agents = append([]Agent{}, r.chat.Agents...)
	if checkpointTurn != "" {
		for i := range snapshot.Messages {
			if snapshot.Messages[i].TurnID == checkpointTurn {
				snapshot.Messages[i].Status = "interrupted"
			}
		}
	}
	content, err := json.Marshal(snapshot)
	if err != nil {
		return err
	}
	if len(content) > 8*maxBytes {
		return failure(413, "Chat save limit reached.")
	}
	if err := atomicWrite(filepath.Join(home, "chats"), snapshot.ID+".json", content, false); err != nil {
		return errors.New("Could not save chat. Check the desktop data folder.")
	}
	return nil
}

func terminalStatus(status string) bool {
	return status == "completed" || status == "failed" || status == "declined" || status == "cancelled"
}

func truncate(value string, limit int) string {
	runes := []rune(value)
	if len(runes) > limit {
		return string(runes[:limit])
	}
	return value
}
