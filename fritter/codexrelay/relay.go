package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
)

type direction string

const (
	toServer  direction = "to-server"
	toDesktop direction = "to-desktop"
)

func (d direction) opposite() direction {
	if d == toServer {
		return toDesktop
	}
	return toServer
}

func (d direction) valid() bool { return d == toServer || d == toDesktop }

type header struct {
	Method string          `json:"method"`
	ID     json.RawMessage `json:"id"`
	Error  json.RawMessage `json:"error"`
	Result json.RawMessage `json:"result"`
}

type event struct {
	Sequence  uint64          `json:"sequence"`
	Direction direction       `json:"direction"`
	Kind      string          `json:"kind"`
	Method    string          `json:"method,omitempty"`
	ID        json.RawMessage `json:"id,omitempty"`
	Bytes     int             `json:"bytes"`
	Injected  bool            `json:"injected,omitempty"`
	Payload   json.RawMessage `json:"payload,omitempty"`
}

type writer struct {
	sync.Mutex
	io.Writer
}

func (w *writer) send(data []byte) error {
	w.Lock()
	defer w.Unlock()
	n, err := w.Write(data)
	if err == nil && n != len(data) {
		return io.ErrShortWrite
	}
	return err
}

type awaiting struct {
	direction direction
	reply     chan json.RawMessage
}

type relay struct {
	server, desktop writer
	prefix          string
	sync.Mutex
	calls, sequence uint64
	pending         map[string]awaiting
	recent          []event
	watchers        map[chan event]bool
}

func newRelay(server, desktop io.Writer, prefix string) *relay {
	return &relay{
		server: writer{Writer: server}, desktop: writer{Writer: desktop}, prefix: prefix,
		pending: make(map[string]awaiting), watchers: make(map[chan event]bool),
	}
}

func (r *relay) destination(d direction) *writer {
	if d == toServer {
		return &r.server
	}
	return &r.desktop
}

// read one whole line at a time. The protocol can carry audio and attachments,
// so a Scanner's 64 KiB token limit would truncate valid traffic.
func (r *relay) copy(d direction, source io.Reader) error {
	lines := bufio.NewReader(source)
	for {
		frame, err := lines.ReadBytes('\n')
		if len(frame) > 0 {
			if writeErr := r.forward(d, frame); writeErr != nil {
				return writeErr
			}
		}
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

func (r *relay) forward(d direction, frame []byte) error {
	var h header
	decoded := json.Unmarshal(frame, &h) == nil
	// The relay owns this ID namespace. Late replies to expired calls still
	// belong here. A regular notification has no response and travels as-is.
	var id string
	owned := decoded && h.Method == "" && (h.Result != nil || h.Error != nil) &&
		json.Unmarshal(h.ID, &id) == nil && strings.HasPrefix(id, r.prefix)
	r.observe(d, h, frame, decoded, owned)
	if owned {
		r.Lock()
		call, waiting := r.pending[id]
		if waiting && call.direction.opposite() == d {
			delete(r.pending, id)
			call.reply <- frame
		}
		r.Unlock()
		return nil
	}
	return r.destination(d).send(frame)
}

func (r *relay) observe(d direction, h header, frame []byte, decoded, injected bool) {
	kind := "unparsed"
	switch {
	case decoded && h.Method != "" && h.ID != nil:
		kind = "request"
	case decoded && h.Method != "":
		kind = "notification"
	case decoded && h.Error != nil:
		kind = "error"
	case decoded && h.Result != nil:
		kind = "response"
	}
	r.Lock()
	defer r.Unlock()
	r.sequence++
	line := event{Sequence: r.sequence, Direction: d, Kind: kind, Method: h.Method,
		ID: h.ID, Bytes: len(frame), Injected: injected}
	const retained = 80
	if len(r.recent) == retained {
		copy(r.recent, r.recent[1:])
		r.recent = r.recent[:retained-1]
	}
	r.recent = append(r.recent, line)
	for subscriber, payload := range r.watchers {
		next := line
		if payload && decoded {
			next.Payload = frame
		}
		// A stopped observer must never block the Desktop protocol.
		select {
		case subscriber <- next:
		default:
			delete(r.watchers, subscriber)
			close(subscriber)
		}
	}
}

func (r *relay) subscribe(payload bool) ([]event, chan event, func()) {
	r.Lock()
	defer r.Unlock()
	start := append([]event(nil), r.recent...)
	updates := make(chan event, 16)
	r.watchers[updates] = payload
	return start, updates, func() {
		r.Lock()
		defer r.Unlock()
		if _, watching := r.watchers[updates]; watching {
			delete(r.watchers, updates)
			close(updates)
		}
	}
}

type command struct {
	Op        string          `json:"op"`
	Direction direction       `json:"direction,omitempty"`
	Method    string          `json:"method,omitempty"`
	Params    json.RawMessage `json:"params,omitempty"`
	Payload   bool            `json:"payload,omitempty"`
}

func (r *relay) inject(ctx context.Context, ctl command) (json.RawMessage, error) {
	if !ctl.Direction.valid() || ctl.Method == "" {
		return nil, errors.New("provide to-server or to-desktop and a JSON-RPC method")
	}
	message := struct {
		JSONRPC string          `json:"jsonrpc"`
		ID      string          `json:"id,omitempty"`
		Method  string          `json:"method"`
		Params  json.RawMessage `json:"params,omitempty"`
	}{JSONRPC: "2.0", Method: ctl.Method, Params: ctl.Params}
	var reply chan json.RawMessage
	if ctl.Op == "request" {
		reply = make(chan json.RawMessage, 1)
		r.Lock()
		r.calls++
		message.ID = fmt.Sprintf("%s%d", r.prefix, r.calls)
		r.pending[message.ID] = awaiting{ctl.Direction, reply}
		r.Unlock()
		defer func() {
			r.Lock()
			delete(r.pending, message.ID)
			r.Unlock()
		}()
	}
	frame, err := json.Marshal(message)
	if err != nil {
		return nil, err
	}
	var h header
	if err := json.Unmarshal(frame, &h); err != nil {
		return nil, err
	}
	frame = append(frame, '\n')
	r.observe(ctl.Direction, h, frame, true, true)
	if err := r.destination(ctl.Direction).send(frame); err != nil {
		return nil, err
	}
	if reply == nil {
		return json.RawMessage(`{"sent":true}`), nil
	}
	select {
	case answer := <-reply:
		return answer, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}
