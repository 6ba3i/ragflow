package bridge

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"slices"
	"strings"
	"unicode/utf8"

	"ragflow/internal/desktop/bridge/store"
)

type submission struct {
	fingerprint, state string
}

// Existing receipts hash JSON.stringify([message, includeHistory]). Go escapes
// HTML and JS line separators by default, which would change delivery identity.
func fingerprint(text string, history bool) string {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	_ = enc.Encode([]any{text, history})
	raw := bytes.TrimSuffix(buf.Bytes(), []byte{'\n'})
	if strings.ContainsAny(text, "\u2028\u2029") {
		var out bytes.Buffer
		for i := 0; i < len(raw); i++ {
			if raw[i] == '\\' && i+1 < len(raw) {
				if i+6 <= len(raw) && (string(raw[i:i+6]) == "\\u2028" || string(raw[i:i+6]) == "\\u2029") {
					out.WriteRune('\u2028' + rune(raw[i+5]-'8'))
					i += 5
					continue
				}
				out.WriteByte(raw[i])
				i++
			}
			out.WriteByte(raw[i])
		}
		raw = out.Bytes()
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func historyText(messages []store.Message) (string, bool) {
	rows := make([]string, 0, len(messages))
	size := 0
	truncated := false
	for i := len(messages) - 1; i >= 0; i-- {
		m := messages[i]
		if m.Status != "" {
			continue
		}
		row, _ := json.Marshal(object{"role": m.Role, "text": m.Text})
		if size+len(row) > 32000 {
			truncated = true
			if len(rows) == 0 {
				text := m.Text
				if utf8.RuneCountInString(text) > 4000 {
					runes := []rune(text)
					text = string(runes[len(runes)-4000:])
				}
				row, _ = json.Marshal(object{"role": m.Role, "text": text})
				rows = append(rows, string(row))
			}
			break
		}
		size += len(row)
		rows = append(rows, string(row))
	}
	slices.Reverse(rows)
	return strings.Join(rows, "\n"), truncated
}
