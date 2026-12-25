//go:build linux

// Command desktop-bridge runs the native bridge without starting the desktop engine.
package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"syscall"

	"ragflow/internal/desktop/bridge"
)

func env(name, fallback string) string {
	if value := os.Getenv(name); value != "" {
		return value
	}
	return fallback
}

func run(ctx context.Context) error {
	if len(os.Args) == 2 && os.Args[1] == "--harness-mcp" {
		return bridge.RunMCP(ctx)
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return err
	}
	data := env("XDG_DATA_HOME", filepath.Join(home, ".local", "share"))
	port, err := strconv.Atoi(env("RAGFLOW_BRIDGE_PORT", "43174"))
	if err != nil {
		return err
	}
	apiPort, err := strconv.Atoi(env("RAGFLOW_DESKTOP_API_PORT", "19380"))
	if err != nil {
		return err
	}
	cfg := bridge.Config{
		Host: env("RAGFLOW_BRIDGE_HOST", "127.0.0.1"), Port: port, APIPort: apiPort,
		Home:     env("RAGFLOW_BRIDGE_HOME", filepath.Join(data, "ragflow-desktop-harness")),
		Revision: env("RAGFLOW_HARNESS_REVISION", "unknown"),
	}
	server, err := bridge.Start(ctx, cfg)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "RAGFlow bridge listening on %s:%d (%s)\n", cfg.Host, cfg.Port, cfg.Revision)
	<-ctx.Done()
	return server.Close()
}

func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	if err := run(ctx); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
