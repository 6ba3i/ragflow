package bridge

import (
	"strings"

	"ragflow/internal/desktop/bridge/store"
)

func (s *session) updateAgent(event object) {
	id, _ := event["agentId"].(string)
	if s.turn == "" || event["turnId"] != s.nativeTurn || id == "" || len(id) > 1024 {
		return
	}
	a := s.agents[id]
	if a == nil {
		if len(s.agents) >= 64 {
			return
		}
		a = &store.Agent{ID: id, TurnID: s.turn, Status: "unknown"}
		s.agents[id] = a
	}
	field := func(key string, limit int) string {
		value, _ := event[key].(string)
		if len(value) > limit {
			return strings.ToValidUTF8(value[:limit], "")
		}
		return value
	}
	status := field("status", 48)
	if event["type"] == "agent_update" {
		if name := field("name", 200); name != "" {
			a.Name = name
		}
		if desc := field("description", 2000); desc != "" {
			a.Description = desc
		}
		if parent := field("parentAgentId", 1024); parent != "" && parent != s.nativeID {
			a.ParentID = parent
		}
		if tool := field("parentToolId", 1024); tool != "" {
			a.ParentTool = tool
		}
		if output := field("output", 4096); output != "" {
			a.Output = output
		}
		activity := field("activity", 500)
		if activity == "Writing response" && (a.Activity == activity || a.Status == "completed" || a.Status == "failed" || a.Status == "interrupted") {
			return
		}
		if status != "" {
			a.Status = status
		}
		if activity != "" {
			a.Activity = activity
		}
	} else {
		item := field("itemId", 128)
		if item == "" {
			return
		}
		index := 0
		for index < len(a.Tools) && a.Tools[index].ID != item {
			index++
		}
		if index == len(a.Tools) {
			if index == 16 {
				a.Tools = a.Tools[1:]
				index--
			}
			a.Tools = append(a.Tools, store.AgentTool{ID: item})
		}
		if name := field("tool", 128); name != "" {
			a.Tools[index].Name = name
		}
		a.Tools[index].Status = status
		// Claude reports approvals for nested tools on the main session.
		if s.provider == "claude" && event["type"] == "tool_update" {
			if s.activity != nil {
				s.activity.Update(event)
			}
			s.record(event)
		}
	}
	s.publishAgent(a)
}

func (s *session) publishAgent(a *store.Agent) {
	event := object{"type": "agent_update", "turnId": s.turn, "agentId": a.ID, "name": a.Name, "status": a.Status, "description": a.Description,
		"parentAgentId": a.ParentID, "parentToolId": a.ParentTool, "activity": a.Activity, "output": a.Output, "tools": a.Tools}
	s.emitLocked(event)
	if s.chat == nil {
		return
	}
	for i, existing := range s.chat.Agents {
		if existing.ID == a.ID && existing.TurnID == a.TurnID {
			s.chat.Agents[i] = *a
			return
		}
	}
	if len(s.chat.Agents) < 64 {
		s.chat.Agents = append(s.chat.Agents, *a)
	}
}
