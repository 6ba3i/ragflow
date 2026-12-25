package store

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"os"
	"path/filepath"
)

const maxBytes = 1024 * 1024

type Error struct {
	Status   int    `json:"-"`
	Message  string `json:"error"`
	Revision string `json:"revision,omitempty"`
}

func (e *Error) Error() string { return e.Message }

func failure(status int, message string) error {
	return &Error{Status: status, Message: message}
}

func digest(content string) string {
	sum := sha256.Sum256([]byte(content))
	return hex.EncodeToString(sum[:])
}

func openDirectory(path string, create bool) (*os.Root, error) {
	if create {
		if err := os.MkdirAll(path, 0700); err != nil {
			return nil, err
		}
	}
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return nil, failure(400, "unsafe storage directory")
	}
	return os.OpenRoot(path)
}

func readFile(directory, name string, limit int64) ([]byte, error) {
	root, err := openDirectory(directory, false)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer root.Close()
	info, err := root.Lstat(name)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, failure(400, "storage must be a regular file")
	}
	file, err := root.Open(name)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	opened, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if !os.SameFile(info, opened) || !opened.Mode().IsRegular() {
		return nil, failure(409, "storage file changed during read")
	}
	if opened.Size() > limit {
		return nil, failure(413, "stored content too large")
	}
	content, err := io.ReadAll(io.LimitReader(file, limit+1))
	if err == nil && int64(len(content)) > limit {
		err = failure(413, "stored content too large")
	}
	return content, err
}

func atomicWrite(directory, name string, content []byte, create bool) error {
	root, err := openDirectory(directory, true)
	if err != nil {
		return err
	}
	defer root.Close()
	temporary := "." + filepath.Base(name) + "." + rand.Text() + ".tmp"
	file, err := root.OpenFile(temporary, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	defer root.Remove(temporary)
	if _, err = file.Write(content); err != nil {
		file.Close()
		return err
	}
	if err = file.Sync(); err != nil {
		file.Close()
		return err
	}
	if err = file.Close(); err != nil {
		return err
	}
	if create {
		if err = root.Link(temporary, name); errors.Is(err, os.ErrExist) {
			return failure(409, "page already exists")
		}
		return err
	}
	return root.Rename(temporary, name)
}
