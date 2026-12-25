package changes

import (
	"crypto/sha256"
	"encoding/hex"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

const (
	maxFileBytes     = 32 * 1024
	maxSnapshotBytes = 1024 * 1024
	maxFiles         = 500
	maxEntries       = 3000
)

var (
	textFile         = regexp.MustCompile(`(?i)\.(?:[cm]?[jt]sx?|json|md|txt|css|less|scss|html|go|rs|toml|yaml|yml|sh|sql|xml|svg)$`)
	sensitiveName    = regexp.MustCompile(`(?i)(?:^|[._-])(?:env|secrets?|credentials?|tokens?|passwords?|private|auth|oauth|accounts?|api[_-]?keys?|keyring|keychain|id_rsa|id_ed25519)(?:$|[._-])|\.(?:pem|key|p12|pfx|keystore)$`)
	sensitiveContent = regexp.MustCompile("(?i)-----BEGIN [^\\n]*PRIVATE KEY-----|(?:api[_-]?key|password|secret|access[_-]?token)\\s*[:=]\\s*[\"'][^\"'\\s]{8,}[\"']")
)

type record struct {
	Size      int64
	Signature string
	Text      *string
	Omitted   string
}

// Workspace holds bounded, in-memory evidence. It is never persisted as read authority.
type Workspace struct {
	files      map[string]*record
	order      []string
	complete   bool
	omitted    int
	capturedAt string
	Err        error
}

func excludedDirectory(name string) bool {
	return slices.Contains([]string{"node_modules", "vendor", "dist", "build", "target", "coverage", "deps"}, name) || strings.HasPrefix(name, "dist-")
}

func visiblePath(name string) bool {
	if name == "" || len(name) > 1024 {
		return false
	}
	for _, r := range name {
		if unicode.Is(unicode.Cc, r) || unicode.Is(unicode.Cf, r) {
			return false
		}
	}
	for _, part := range strings.Split(name, "/") {
		if strings.HasPrefix(part, ".") || sensitiveName.MatchString(part) || excludedDirectory(part) {
			return false
		}
	}
	return true
}

func visibleText(text string) bool {
	return len(text) <= maxFileBytes && utf8.ValidString(text) &&
		!strings.ContainsAny(text, "\x00\uFFFD") && !sensitiveContent.MatchString(text)
}

func timestamp() string {
	return time.Now().UTC().Format("2006-01-02T15:04:05.000Z")
}

func contentSignature(content []byte, mode uint32) string {
	digest := sha256.Sum256(content)
	return hex.EncodeToString(digest[:]) + ":" + strconv.FormatUint(uint64(mode), 10)
}

// Scan reads only visible single-link regular files under a pinned directory.
func Scan(root string) *Workspace {
	result := &Workspace{files: make(map[string]*record), complete: true}
	result.Err = scanWorkspace(root, result)
	if result.Err != nil {
		result.complete = false
	}
	result.capturedAt = timestamp()
	return result
}

func Compare(before, after *Workspace) map[string]any {
	changes := make([]map[string]any, 0)
	remaining := maxSnapshotBytes
	incomplete := !before.complete || !after.complete
	truncated := incomplete
	names := slices.Clone(before.order)
	for _, name := range after.order {
		if _, exists := before.files[name]; !exists {
			names = append(names, name)
		}
	}
	for _, name := range names {
		previous, current := before.files[name], after.files[name]
		if previous != nil && current != nil && previous.Signature == current.Signature {
			continue
		}
		if (previous == nil || current == nil) && incomplete {
			continue
		}
		if len(changes) >= maxFiles {
			truncated = true
			break
		}
		kind := "modified"
		if previous == nil {
			kind = "added"
		} else if current == nil {
			kind = "deleted"
		}
		change := map[string]any{"path": name, "kind": kind, "beforeSize": int64(0), "afterSize": int64(0)}
		oldText, newText := "", ""
		oldVisible, newVisible := previous == nil, current == nil
		if previous != nil {
			change["beforeSize"] = previous.Size
			if previous.Text != nil {
				oldText, oldVisible = *previous.Text, true
			}
		}
		if current != nil {
			change["afterSize"] = current.Size
			if current.Text != nil {
				newText, newVisible = *current.Text, true
			}
		}
		if oldVisible && newVisible && len(oldText)+len(newText) <= remaining {
			change["before"], change["after"] = oldText, newText
			remaining -= len(oldText) + len(newText)
		} else {
			omitted := "Content exceeded the response limit."
			if previous != nil && previous.Omitted != "" {
				omitted = previous.Omitted
			} else if current != nil && current.Omitted != "" {
				omitted = current.Omitted
			}
			change["omitted"] = omitted
		}
		changes = append(changes, change)
	}
	return map[string]any{
		"startedAt": before.capturedAt, "capturedAt": after.capturedAt, "changes": changes,
		"incomplete": truncated, "omitted": before.omitted + after.omitted,
		"warning": "Workspace changes can include edits made outside this chat. Hidden and sensitive paths, links and generated directories are excluded.",
	}
}
