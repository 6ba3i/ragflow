package changes

import (
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"unicode"
)

const maxTargets = 32

type target struct {
	Path   string  `json:"path"`
	Kind   string  `json:"kind"`
	Before *string `json:"before,omitempty"`
	After  *string `json:"after,omitempty"`
	Diff   *string `json:"diff,omitempty"`
}

type capturePath struct{ name, root, relative string }

type Targets struct {
	files []map[string]any
	paths []capturePath
	tool  string
}

type Snapshot struct{ records map[string]*record }

func (t *Targets) Paths() []string {
	paths := make([]string, 0, len(t.paths))
	for _, path := range t.paths {
		paths = append(paths, path.name)
	}
	return paths
}

func (t *Targets) Capture() *Snapshot {
	snapshot := &Snapshot{records: make(map[string]*record)}
	for _, path := range t.paths {
		if record, known := captureFile(path.root, path.relative); known {
			snapshot.records[path.name] = record
		}
	}
	return snapshot
}

func stringValue(value any) string {
	text, _ := value.(string)
	return text
}

func object(value any) map[string]any {
	result, _ := value.(map[string]any)
	return result
}

func proposalEntries(value any) []any {
	switch entries := value.(type) {
	case []any:
		return entries
	case []map[string]any:
		result := make([]any, len(entries))
		for i, entry := range entries {
			result[i] = entry
		}
		return result
	default:
		return nil
	}
}

func validPath(value string) bool {
	return strings.TrimSpace(value) != "" && len(value) <= 4096 &&
		!strings.ContainsFunc(value, func(r rune) bool { return unicode.Is(unicode.Cc, r) })
}

func proposalText(value any) *string {
	text, ok := value.(string)
	if !ok || len(text) > 64*1024 {
		return nil
	}
	return &text
}

func approvalTargets(params map[string]any) []target {
	targets := make([]target, 0)
	for _, key := range []string{"changes", "content"} {
		entries := proposalEntries(params[key])
		if len(entries) > maxTargets {
			continue
		}
		for _, entry := range entries {
			change := object(entry)
			path := stringValue(change["path"])
			if !validPath(path) || key == "content" && change["type"] != "diff" {
				continue
			}
			kind := stringValue(change["kind"])
			if kind == "" {
				kind = stringValue(object(change["kind"])["type"])
			}
			oldText, hasOld := change["oldText"]
			newText, hasNew := change["newText"]
			switch {
			case kind == "add":
				kind = "added"
			case kind == "delete" || hasNew && newText == nil:
				kind = "deleted"
			case kind == "Write or replace file" || hasOld && oldText == nil:
				kind = "write"
			default:
				kind = "modified"
			}
			row := target{Path: path, Kind: kind, Before: proposalText(oldText), After: proposalText(newText), Diff: proposalText(change["diff"])}
			destination := stringValue(object(change["kind"])["move_path"])
			if validPath(destination) {
				if len(targets)+2 > maxTargets {
					return targets
				}
				targets = append(targets, target{Path: path, Kind: "move source"})
				row.Path, row.Kind = destination, "move destination"
			}
			targets = append(targets, row)
			if len(targets) >= maxTargets {
				return targets[:maxTargets]
			}
		}
	}
	command := params["command"]
	if command == nil && params["tool"] == "Bash" {
		command = object(params["permissions"])["command"]
	}
	targets = append(targets, shellTargets(command)...)
	if len(targets) > maxTargets {
		targets = targets[:maxTargets]
	}
	return targets
}

// Review derives capture authority only from the live reviewed proposal.
func Review(root string, params map[string]any) *Targets {
	result := &Targets{files: make([]map[string]any, 0), tool: "Tool"}
	switch tool := stringValue(params["tool"]); {
	case slices.Contains([]string{"Edit", "Write", "Bash", "Read", "Glob", "Grep"}, tool):
		result.tool = tool
	case params["command"] != nil:
		result.tool = "Command"
	case params["changes"] != nil || params["content"] != nil:
		result.tool = "File operation"
	case params["permissions"] != nil:
		result.tool = "Permission grant"
	}
	home, _ := os.UserHomeDir()
	cwd := stringValue(params["cwd"])
	if !filepath.IsAbs(cwd) {
		cwd = root
	}
	pathIndexes := make(map[string]int)
	for _, target := range approvalTargets(params) {
		if slices.Contains(strings.Split(target.Path, "/"), "..") {
			continue
		}
		absolute := target.Path
		if strings.HasPrefix(absolute, "~/") {
			absolute = filepath.Join(home, absolute[2:])
		} else if !filepath.IsAbs(absolute) {
			absolute = filepath.Join(cwd, absolute)
		}
		absolute = filepath.Clean(absolute)
		internal := strings.HasPrefix(absolute, root+string(filepath.Separator))
		name := absolute
		if internal {
			name, _ = filepath.Rel(root, absolute)
		}
		if !visiblePath(name) {
			continue
		}
		file := map[string]any{"path": name, "kind": target.Kind}
		for key, value := range map[string]*string{"before": target.Before, "after": target.After, "diff": target.Diff} {
			if value != nil && visibleText(*value) {
				file[key] = *value
			}
		}
		result.files = append(result.files, file)
		if runtime.GOOS != "linux" || len(result.paths) >= 8 ||
			!internal && (home == "" || !strings.HasPrefix(absolute, home+"/")) {
			continue
		}
		path := capturePath{name: name, root: "/", relative: strings.TrimPrefix(absolute, "/")}
		if internal {
			path.root, path.relative = root, name
		}
		if index, exists := pathIndexes[name]; exists {
			result.paths[index] = path
		} else {
			pathIndexes[name] = len(result.paths)
			result.paths = append(result.paths, path)
		}
	}
	return result
}

type shellWord struct {
	text     string
	operator bool
	dynamic  bool
}

// Substitutions stay opaque. This parser recognizes only the existing literal-write subset.
func shellWords(command string) ([]shellWord, bool) {
	if len(command) > 64*1024 {
		return nil, false
	}
	var words []shellWord
	word := ""
	started, dynamic := false, false
	var quote byte
	endWord := func() {
		if started {
			words = append(words, shellWord{text: word, dynamic: dynamic})
		}
		word, started, dynamic = "", false, false
	}
	for i := 0; i < len(command); i++ {
		char := command[i]
		next := byte(0)
		if i+1 < len(command) {
			next = command[i+1]
		}
		if quote != 0 {
			switch {
			case char == quote:
				quote = 0
			case quote == '"' && char == '$' && next == '(':
				end := strings.IndexByte(command[i+2:], ')')
				if end < 0 {
					return nil, false
				}
				end += i + 2
				if end == i+2 || strings.ContainsAny(command[i+2:end], "()$\"`\\") {
					return nil, false
				}
				dynamic, i = true, end
			case quote == '"' && (char == '$' || char == '`'):
				return nil, false
			case quote == '"' && char == '\\' && strings.ContainsRune("$`\"\\", rune(next)):
				i++
				word += string(next)
			default:
				word += command[i : i+1]
			}
			continue
		}
		switch {
		case char == '\'' || char == '"':
			if !started && next == '~' || strings.HasPrefix(word, "~") && !strings.Contains(word, "/") {
				return nil, false
			}
			started, quote = true, char
		case char == ' ' || char == '\t':
			endWord()
		case char == '\\' && next == '\'':
			i++
			word += string(next)
			started = true
		case strings.ContainsRune(">|&;\n", rune(char)):
			endWord()
			operator := string(char)
			if next == char && char != '\n' {
				operator += string(char)
				i++
			}
			if operator == "&" || operator == "||" {
				return nil, false
			}
			words = append(words, shellWord{text: operator, operator: true})
		case strings.ContainsRune("$`\\()<\r", rune(char)) || char == '#' && !started:
			return nil, false
		default:
			dynamic = dynamic || strings.ContainsRune("*?[]{}", rune(char))
			started = true
			word += command[i : i+1]
		}
		if len(words) > 256 {
			return nil, false
		}
	}
	if quote != 0 {
		return nil, false
	}
	endWord()
	return words, true
}

var shellExecutable = regexp.MustCompile(`^(?:/(?:usr/)?bin/)?(?:bash|zsh|sh)$`)

func shellTargets(command any) []target {
	var words []shellWord
	array := false
	switch value := command.(type) {
	case string:
		var ok bool
		words, ok = shellWords(value)
		if !ok {
			return nil
		}
	case []any:
		array = true
		for _, value := range value {
			text, ok := value.(string)
			if !ok {
				return nil
			}
			words = append(words, shellWord{text: text})
		}
	case []string:
		array = true
		for _, text := range value {
			words = append(words, shellWord{text: text})
		}
	default:
		return nil
	}
	if len(words) == 0 {
		return nil
	}
	if len(words) == 3 && !slices.ContainsFunc(words, func(word shellWord) bool { return word.dynamic || word.operator }) &&
		shellExecutable.MatchString(words[0].text) &&
		slices.Contains([]string{"-c", "-lc"}, words[1].text) {
		var ok bool
		words, ok = shellWords(words[2].text)
		if !ok {
			return nil
		}
	} else if array {
		return nil
	}
	var targets []target
	start := 0
	for i := 0; i <= len(words); i++ {
		if i != len(words) && (!words[i].operator || !slices.Contains([]string{";", "\n", "&&", "|"}, words[i].text)) {
			continue
		}
		if start < i && slices.Contains([]string{"then", "else"}, words[start].text) {
			start++
		}
		part := words[start:i]
		if len(part) > 0 {
			if slices.Contains([]string{"cd", "pushd", "popd"}, part[0].text) {
				return nil
			}
			if !slices.ContainsFunc(part, func(word shellWord) bool { return word.dynamic }) {
				targets = append(targets, simpleTargets(part)...)
			}
		}
		start = i + 1
	}
	return targets
}

func simpleTargets(words []shellWord) []target {
	if len(words) == 0 {
		return nil
	}
	last := words[len(words)-1]
	if last.operator || !validPath(last.text) || strings.HasPrefix(last.text, "-") {
		return nil
	}
	operators := 0
	for _, word := range words {
		if word.operator {
			operators++
		}
	}
	if operators == 1 && len(words) >= 2 && words[len(words)-2].operator &&
		slices.Contains([]string{">", ">>"}, words[len(words)-2].text) &&
		(len(words) == 2 || slices.Contains([]string{"printf", "echo", "cat"}, words[0].text)) {
		return []target{{Path: last.text, Kind: "write"}}
	}
	if operators != 0 {
		return nil
	}
	command := words[0].text
	args := words[1:]
	if slices.Contains([]string{"tee", "touch", "rm"}, command) {
		if len(args) > 0 && slices.Contains([]string{"-a", "-f"}, args[0].text) {
			if command == "tee" && args[0].text != "-a" || command == "rm" && args[0].text != "-f" || command == "touch" {
				return nil
			}
			args = args[1:]
		}
		if len(args) > 0 && args[0].text == "--" {
			args = args[1:]
		}
		if len(args) == 1 {
			kind := "write"
			if command == "rm" {
				kind = "deleted"
			}
			return []target{{Path: last.text, Kind: kind}}
		}
	}
	if command == "sed" && len(args) == 3 && args[0].text == "-i" {
		expression := args[1].text
		if len(expression) < 2 || expression[0] != 's' {
			return nil
		}
		delimiter := expression[1]
		if delimiter >= 'a' && delimiter <= 'z' || delimiter >= 'A' && delimiter <= 'Z' ||
			delimiter >= '0' && delimiter <= '9' || delimiter == '\\' || unicode.IsSpace(rune(delimiter)) {
			return nil
		}
		parts := strings.Split(expression[2:], string(delimiter))
		if len(parts) == 3 && strings.Trim(parts[2], "gi") == "" {
			return []target{{Path: last.text, Kind: "modified"}}
		}
	}
	return nil
}
