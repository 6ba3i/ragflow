package bridge

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"sync"
	"time"
)

// Each subscriber has a cursor into the same bounded history. Slow readers
// never hold up a provider or accumulate a second unbounded copy of its output.
type eventLog struct {
	mu              sync.Mutex
	sequence, bytes int
	frames          [][]byte
	changed         chan struct{}
	closed          bool
}

func (l *eventLog) append(id, generation string, event object) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return io.ErrClosedPipe
	}
	seq := l.sequence + 1
	event["id"] = id + ":" + strconv.Itoa(seq)
	event["sequence"] = seq
	event["sessionId"] = id
	event["generation"] = generation
	data, err := json.Marshal(event)
	if err != nil || len(data) > 1<<20 {
		return errors.New("bridge event limit exceeded")
	}
	frame := fmt.Appendf(nil, "id: %s\ndata: %s\n\n", event["id"], data)
	l.frames = append(l.frames, frame)
	l.sequence = seq
	l.bytes += len(frame)
	for l.bytes > 8<<20 || len(l.frames) > 10000 {
		l.bytes -= len(l.frames[0])
		l.frames[0] = nil
		l.frames = l.frames[1:]
	}
	if l.changed != nil {
		close(l.changed)
		l.changed = nil
	}
	l.closed = event["type"] == "terminal"
	return nil
}

func (l *eventLog) available(since int) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	if since < 0 || since > l.sequence {
		return 400
	}
	if since < l.sequence-len(l.frames) {
		return 409
	}
	return 200
}

func (l *eventLog) stream(w http.ResponseWriter, r *http.Request, since int) {
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	ctrl := http.NewResponseController(w)
	if ctrl.Flush() != nil {
		return
	}
	heartbeat := time.NewTicker(15 * time.Second)
	defer heartbeat.Stop()
	for {
		l.mu.Lock()
		offset := since - (l.sequence - len(l.frames))
		if offset < 0 {
			l.mu.Unlock()
			return
		}
		if offset < len(l.frames) {
			frame := l.frames[offset]
			l.mu.Unlock()
			_ = ctrl.SetWriteDeadline(time.Now().Add(30 * time.Second))
			if _, err := w.Write(frame); err != nil || ctrl.Flush() != nil {
				return
			}
			since++
			continue
		}
		if l.closed {
			l.mu.Unlock()
			return
		}
		if l.changed == nil {
			l.changed = make(chan struct{})
		}
		changed := l.changed
		l.mu.Unlock()
		select {
		case <-changed:
		case <-r.Context().Done():
			return
		case <-heartbeat.C:
			_ = ctrl.SetWriteDeadline(time.Now().Add(30 * time.Second))
			if _, err := io.WriteString(w, ": keepalive\n\n"); err != nil || ctrl.Flush() != nil {
				return
			}
		}
	}
}
