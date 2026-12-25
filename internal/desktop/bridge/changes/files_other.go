//go:build !linux

package changes

import "errors"

func captureFile(root, name string) (*record, bool) { return nil, false }

func scanWorkspace(root string, result *Workspace) error {
	return errors.New("workspace changes require Linux descriptor-relative file access")
}
