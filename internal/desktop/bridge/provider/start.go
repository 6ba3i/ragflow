package provider

import (
	"context"
	"errors"
)

func Start(ctx context.Context, c Config) (Client, error) {
	switch c.Provider {
	case "codex":
		return startCodex(ctx, c)
	case "codebuddy", "dsh":
		return startACP(ctx, c)
	case "claude":
		return startClaude(ctx, c)
	default:
		return nil, errors.New("unsupported provider")
	}
}
