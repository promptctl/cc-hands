package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"testing"
)

func TestCopyPreservesFramesAndUnknownTraffic(t *testing.T) {
	var server, desktop bytes.Buffer
	r := newRelay(&server, &desktop, "test-")
	fromDesktop := "  {\"id\":1,\"method\":\"turn/start\"} \r\n" +
		"{\"method\":\"thread/realtime/appendAudio\",\"params\":{\"audio\":\"" + strings.Repeat("A", 100000) + "\"}}\n"
	fromServer := "{\"id\":1,\"result\":{}}\nfuture protocol data without newline"
	if err := r.copy(toServer, strings.NewReader(fromDesktop)); err != nil {
		t.Fatal(err)
	}
	if err := r.copy(toDesktop, strings.NewReader(fromServer)); err != nil {
		t.Fatal(err)
	}
	if server.String() != fromDesktop || desktop.String() != fromServer {
		t.Fatal("relay changed the application streams")
	}
	log, _, unsubscribe := r.subscribe(true)
	defer unsubscribe()
	if len(log) != 4 || log[1].Method != "thread/realtime/appendAudio" || log[1].Payload != nil ||
		log[2].Kind != "response" || log[3].Kind != "unparsed" {
		t.Fatalf("unexpected event metadata: %+v", log)
	}
}

type tapped chan []byte

func (t tapped) Write(frame []byte) (int, error) {
	t <- bytes.Clone(frame)
	return len(frame), nil
}

type outcome struct {
	reply json.RawMessage
	err   error
}

func issue(r *relay, ctx context.Context, d direction) <-chan outcome {
	done := make(chan outcome, 1)
	go func() {
		reply, err := r.inject(ctx, command{Op: "request", Direction: d, Method: "test/read"})
		done <- outcome{reply, err}
	}()
	return done
}

func idOf(t *testing.T, frame []byte) json.RawMessage {
	t.Helper()
	var h header
	if err := json.Unmarshal(frame, &h); err != nil || h.ID == nil {
		t.Fatalf("request has no ID: %q, error %v", frame, err)
	}
	return h.ID
}

func TestRequestReplyComesBackToItsCallerInEitherDirection(t *testing.T) {
	for _, dir := range []direction{toServer, toDesktop} {
		t.Run(string(dir), func(t *testing.T) {
			asked := make(tapped, 1)
			var other bytes.Buffer
			r := newRelay(asked, &other, "test-")
			if dir == toDesktop {
				r = newRelay(&other, asked, "test-")
			}
			_, watcher, unsubscribe := r.subscribe(true)
			defer unsubscribe()
			result := issue(r, context.Background(), dir)
			id := idOf(t, <-asked)
			injected := <-watcher
			if !injected.Injected || injected.Method != "test/read" || injected.Payload == nil {
				t.Fatalf("watch missed the injected request: %+v", injected)
			}
			regular := []byte("{\"id\":23,\"result\":{\"regular\":true}}\n")
			personal := []byte("{\"id\":" + string(id) + ",\"result\":{\"injected\":true}}\n")
			for _, frame := range [][]byte{regular, personal} {
				if err := r.forward(dir.opposite(), frame); err != nil {
					t.Fatal(err)
				}
			}
			received := <-result
			if received.err != nil || !bytes.Equal(received.reply, personal) || !bytes.Equal(other.Bytes(), regular) {
				t.Fatalf("misrouted reply: %+v, other peer got %q", received, other.Bytes())
			}
		})
	}
}

func TestExpiredRequestCannotLeakItsLateReply(t *testing.T) {
	started := make(tapped, 1)
	var desktop bytes.Buffer
	r := newRelay(started, &desktop, "test-")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	pending := issue(r, ctx, toServer)
	id := idOf(t, <-started)
	cancel()
	if result := <-pending; !errors.Is(result.err, context.Canceled) {
		t.Fatalf("canceled request returned %v", result.err)
	}
	if err := r.forward(toDesktop, []byte("{\"id\":"+string(id)+",\"result\":null}\n")); err != nil {
		t.Fatal(err)
	}
	if desktop.Len() != 0 {
		t.Fatal("a late reply to the probe reached Desktop")
	}
}

func TestSlowObserverDoesNotBlockEitherStream(t *testing.T) {
	var server, desktop bytes.Buffer
	r := newRelay(&server, &desktop, "test-")
	_, events, unsubscribe := r.subscribe(false)
	defer unsubscribe()
	frame := []byte("{\"method\":\"thread/status/changed\"}\n")
	for i := 0; i < cap(events)+1; i++ {
		for _, d := range []direction{toServer, toDesktop} {
			if err := r.forward(d, frame); err != nil {
				t.Fatal(err)
			}
		}
	}
	if server.Len() != (cap(events)+1)*len(frame) || desktop.Len() != server.Len() {
		t.Fatal("observer prevented forwarding")
	}
	for range cap(events) {
		event := <-events
		if event.Payload != nil {
			t.Fatal("default observer saw a payload")
		}
	}
	if _, open := <-events; open {
		t.Fatal("observer that stopped reading was not disconnected")
	}
}

func TestInjectedNotificationHasNoRequestID(t *testing.T) {
	var desktop bytes.Buffer
	r := newRelay(io.Discard, &desktop, "test-")
	reply, err := r.inject(context.Background(), command{
		Op: "notify", Direction: toDesktop, Method: "test/event", Params: json.RawMessage(`{"status":"idle"}`),
	})
	if err != nil || string(reply) != `{"sent":true}` {
		t.Fatalf("notification not sent: %s, %v", reply, err)
	}
	var h header
	if err := json.Unmarshal(desktop.Bytes(), &h); err != nil || h.ID != nil || h.Method != "test/event" {
		t.Fatalf("unexpected notification %q", desktop.Bytes())
	}
}

func TestWrapOnlyStdioAppServer(t *testing.T) {
	for _, c := range []struct {
		args []string
		want bool
	}{
		{[]string{"-c", "features.code_mode_host=true", "app-server", "--analytics-default-enabled"}, true},
		{[]string{"app-server", "--listen", "stdio://"}, true},
		{[]string{"app-server", "--listen=stdio://"}, true},
		{[]string{"app-server", "proxy", "--sock", "/tmp/socket"}, false},
		{[]string{"app-server", "generate-json-schema", "--out", "/tmp/schema"}, false},
		{[]string{"app-server", "--listen=ws://127.0.0.1:9229"}, false},
		{[]string{"app-server", "--help"}, false},
		{[]string{"queue", "--message=app-server"}, false},
		{[]string{"--version"}, false},
	} {
		if got := stdioServer(c.args); got != c.want {
			t.Errorf("stdioServer(%q) = %v, want %v", c.args, got, c.want)
		}
	}
}
