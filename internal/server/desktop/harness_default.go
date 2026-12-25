//go:build !desktop || !linux

package desktop

import (
	"context"
	"fmt"
	"os"

	"ragflow/internal/server/bootstrap"
)

func RunHarnessMCP(context.Context) (bool, error) {
	if len(os.Args) > 1 && os.Args[1] == "--harness-mcp" {
		return true, fmt.Errorf("harness MCP requires the Linux desktop build")
	}
	return false, nil
}

func PrepareHarness(context.Context, context.CancelFunc, *bootstrap.ServerArgs) error {
	if os.Getenv("RAGFLOW_DESKTOP_HARNESS") == "1" {
		return fmt.Errorf("native harness requires the Linux desktop build")
	}
	return nil
}

func startHarness(context.Context, string, int) (func() error, error) {
	return func() error { return nil }, nil
}
