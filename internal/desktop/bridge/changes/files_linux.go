//go:build linux

package changes

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"golang.org/x/sys/unix"
)

const directoryFlags = unix.O_RDONLY | unix.O_DIRECTORY | unix.O_NOFOLLOW | unix.O_CLOEXEC

func readRecord(parent int, name string, remaining int64) (*record, error) {
	fd, err := unix.Openat(parent, name, unix.O_RDONLY|unix.O_NOFOLLOW|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	file := os.NewFile(uintptr(fd), name)
	defer file.Close()
	var stat unix.Stat_t
	if err := unix.Fstat(fd, &stat); err != nil {
		return nil, err
	}
	if stat.Mode&unix.S_IFMT != unix.S_IFREG || stat.Nlink != 1 {
		return nil, nil
	}
	result := &record{
		Size: stat.Size,
		Signature: fmt.Sprintf("%d:%d.%09d:%d.%09d:%d", stat.Size,
			stat.Mtim.Sec, stat.Mtim.Nsec, stat.Ctim.Sec, stat.Ctim.Nsec, stat.Mode),
	}
	if !textFile.MatchString(name) {
		result.Omitted = "Content unavailable for this file type."
		return result, nil
	}
	if stat.Size > maxFileBytes || stat.Size > remaining {
		result.Omitted = "Content exceeded the snapshot limit."
		return result, nil
	}
	content, err := io.ReadAll(io.LimitReader(file, maxFileBytes+1))
	if err != nil {
		return nil, err
	}
	var after unix.Stat_t
	if err := unix.Fstat(fd, &after); err != nil {
		return nil, err
	}
	if after.Nlink != 1 || int64(len(content)) != stat.Size ||
		after.Size != stat.Size || after.Mtim != stat.Mtim || after.Ctim != stat.Ctim {
		return nil, errors.New("file changed during capture")
	}
	if strings.IndexByte(string(content), 0) >= 0 {
		result.Omitted = "Binary content omitted."
		return result, nil
	}
	text := string(content)
	if !visibleText(text) {
		result.Omitted = "Content omitted for privacy or unsupported encoding."
		return result, nil
	}
	result.Text = &text
	result.Signature = contentSignature(content, stat.Mode)
	return result, nil
}

func captureFile(root, name string) (*record, bool) {
	if !visiblePath(name) || strings.HasPrefix(name, "/") {
		return nil, false
	}
	parts := strings.Split(name, "/")
	if parts[len(parts)-1] == "" || len(parts)-1 > 32 {
		return nil, false
	}
	directory, err := unix.Open(root, directoryFlags, 0)
	if err != nil {
		return nil, errors.Is(err, unix.ENOENT)
	}
	defer func() { unix.Close(directory) }()
	for _, part := range parts[:len(parts)-1] {
		next, err := unix.Openat(directory, part, directoryFlags, 0)
		if err != nil {
			return nil, errors.Is(err, unix.ENOENT)
		}
		unix.Close(directory)
		directory = next
	}
	result, err := readRecord(directory, parts[len(parts)-1], maxFileBytes)
	return result, err == nil && result != nil || errors.Is(err, unix.ENOENT)
}

func scanWorkspace(root string, result *Workspace) error {
	fd, err := unix.Open(root, directoryFlags, 0)
	if err != nil {
		return err
	}
	rootFile := os.NewFile(uintptr(fd), root)
	defer rootFile.Close()
	deadline := time.Now().Add(2 * time.Second)
	var bytes int64
	entries := 0
	bounded := func() bool {
		return len(result.files) >= maxFiles || entries >= maxEntries || !time.Now().Before(deadline)
	}
	var scan func(*os.File, string, int)
	scan = func(directory *os.File, relative string, depth int) {
		for {
			if bounded() {
				result.complete = false
				return
			}
			batch, err := directory.ReadDir(1)
			if errors.Is(err, io.EOF) {
				return
			}
			if err != nil {
				result.complete = false
				return
			}
			entry := batch[0]
			entries++
			if strings.HasPrefix(entry.Name(), ".") || sensitiveName.MatchString(entry.Name()) {
				result.omitted++
				continue
			}
			name := relative + entry.Name()
			if len(name) > 1024 {
				result.complete = false
				continue
			}
			if entry.IsDir() {
				if excludedDirectory(entry.Name()) {
					result.omitted++
					continue
				}
				if depth >= 12 {
					result.complete = false
					continue
				}
				child, err := unix.Openat(int(directory.Fd()), entry.Name(), directoryFlags, 0)
				if err != nil {
					result.complete = false
					continue
				}
				file := os.NewFile(uintptr(child), name)
				scan(file, name+"/", depth+1)
				file.Close()
				continue
			}
			if !entry.Type().IsRegular() {
				result.omitted++
				continue
			}
			record, err := readRecord(int(directory.Fd()), entry.Name(), maxSnapshotBytes-bytes)
			if err != nil {
				result.complete = false
				continue
			}
			if record == nil {
				result.omitted++
				continue
			}
			result.files[name] = record
			result.order = append(result.order, name)
			if record.Text != nil {
				bytes += record.Size
			}
		}
	}
	scan(rootFile, "", 0)
	return nil
}
