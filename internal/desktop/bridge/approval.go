package bridge

import (
	"encoding/json"
	"errors"
	"time"
)

// A request belongs to one turn. Its native response functions never enter
// the replay log, persisted chat, or delegated inbox.
type request struct {
	kind, turn string
	event      object
	expires    time.Time
	timer      *time.Timer
	respond    func(any) error
	deny       func() error
}

func (p *request) decision(value any) (string, error) {
	if p.kind == "user_input" {
		if _, ok := value.(object); !ok {
			return "", errors.New("answers must be keyed by question ID")
		}
		return "answered", nil
	}
	params, _ := p.event["params"].(object)
	var choices struct {
		Options            []struct{ OptionID, Kind string }
		AvailableDecisions []string
		ReviewIncomplete   bool
	}
	raw, err := json.Marshal(params)
	if err != nil || json.Unmarshal(raw, &choices) != nil {
		return "", errors.New("invalid approval proposal")
	}
	var status string
	if action, ok := value.(string); ok {
		if action == "cancel" {
			return "cancelled", nil
		}
		for _, allowed := range choices.AvailableDecisions {
			if action != allowed {
				continue
			}
			switch action {
			case "accept":
				status = "approved"
			case "decline":
				status = "declined"
			}
		}
	} else if option, ok := value.(object); ok {
		for _, allowed := range choices.Options {
			if allowed.OptionID == "" || allowed.OptionID != option["optionId"] {
				continue
			}
			switch allowed.Kind {
			case "allow_once":
				status = "approved"
			case "reject_once":
				status = "declined"
			}
		}
	}
	if status == "" {
		return "", errors.New("unsupported approval choice")
	}
	if choices.ReviewIncomplete && status == "approved" {
		return "", errors.New("incomplete proposal")
	}
	return status, nil
}
