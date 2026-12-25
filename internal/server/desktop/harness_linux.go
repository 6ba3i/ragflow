//go:build desktop && linux

package desktop

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"ragflow/internal/desktop/bridge"
	"ragflow/internal/server/bootstrap"
)

var HarnessRevision = "unknown"

func RunHarnessMCP(ctx context.Context) (bool, error) {
	if len(os.Args) < 2 || os.Args[1] != "--harness-mcp" {
		return false, nil
	}
	return true, bridge.RunMCP(ctx)
}

func PrepareHarness(ctx context.Context, cancel context.CancelFunc, args *bootstrap.ServerArgs) error {
	if os.Getenv("RAGFLOW_DESKTOP_HARNESS") != "1" {
		return nil
	}
	if args.UI == nil || !*args.UI {
		return fmt.Errorf("native harness requires --ui")
	}
	syscall.Umask(0o077)
	for key, value := range map[string]string{
		"RAGFLOW_INGESTOR_HOST": "127.0.0.1",
		"RAGFLOW_INGESTOR_PORT": "19393",
		"RAGFLOW_SYNCER_HOST":   "127.0.0.1",
		"RAGFLOW_SYNCER_PORT":   "19394",
	} {
		if err := os.Setenv(key, value); err != nil {
			return err
		}
	}
	port := 19391
	args.Port = &port
	resources := os.Getenv("RAGFLOW_HARNESS_RES")
	if resources == "" {
		return fmt.Errorf("native harness resource directory is not configured")
	}
	target := filepath.Join("internal", "rag", "res")
	if err := os.MkdirAll(target, 0o700); err != nil {
		return err
	}
	for _, name := range []string{"ner.json", "synonym.json"} {
		data, err := os.ReadFile(filepath.Join(resources, name))
		if err != nil {
			return fmt.Errorf("read harness resource %s: %w", name, err)
		}
		path := filepath.Join(target, name)
		if err := os.WriteFile(path+".tmp", data, 0o600); err != nil {
			return err
		}
		if err := os.Rename(path+".tmp", path); err != nil {
			return err
		}
	}
	// The shell owns this pipe; EOF also catches an ungraceful shell exit.
	go func() {
		_, _ = io.Copy(io.Discard, os.Stdin)
		cancel()
	}()
	return ctx.Err()
}

func startHarness(ctx context.Context, uiURL string, apiPort int) (func() error, error) {
	if os.Getenv("RAGFLOW_DESKTOP_HARNESS") != "1" {
		return func() error { return nil }, nil
	}
	home, err := filepath.Abs("bridge")
	if err != nil {
		return nil, err
	}
	running, err := bridge.Start(ctx, bridge.Config{
		Home: home, Host: "127.0.0.1", Port: 43190, APIPort: apiPort,
		Origin: strings.TrimSuffix(uiURL, "/"), Version: os.Getenv("RAGFLOW_HARNESS_VERSION"), Revision: HarnessRevision,
	})
	if err != nil {
		return nil, fmt.Errorf("start native harness bridge: %w", err)
	}
	return running.Close, nil
}
