//go:build !linux

package bridge

import "errors"

func lockWorkspace(string) (func(), error) {
	return nil, errors.New("the desktop harness bridge requires Linux")
}
