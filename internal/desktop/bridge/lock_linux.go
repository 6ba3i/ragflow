package bridge

import (
	"errors"
	"os"
	"syscall"
)

func lockWorkspace(home string) (func(), error) {
	dir, err := os.Open(home)
	if err != nil {
		return nil, err
	}
	if err = syscall.Flock(int(dir.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		dir.Close()
		return nil, errors.New("cannot acquire exclusive access to the bridge workspace")
	}
	return func() { dir.Close() }, nil
}
