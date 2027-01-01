package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"time"

	"github.com/bmf/cc-hands/fritter/internal/terminalinput"
)

// What a caller may ask fritter to put into the child's input.
//
// [LAW:types-are-the-program] Exactly one of text and key is meaningful for a given
// kind, and the kind says which, so there is no request that names both and no reader
// that has to guess.
type request struct {
	Notification bool   `json:"notification,omitempty"`
	Kept         string `json:"kept,omitempty"`
	Session      string `json:"session,omitempty"`
	Digest       string `json:"digest,omitempty"`
	Token        string `json:"token,omitempty"`
	Pid          int    `json:"pid"`     // the process the caller means to type into; see inject
	Kind         string `json:"kind"`    // "text", "command", "key", or "pasting", which types nothing
	Text         string `json:"text"`    // kinds "text" and "command": the characters to paste, already escaped by the caller
	Command      string `json:"command"` // kind "command": the command, typed as keys ahead of its text
	Key          string `json:"key"`     // kind "key": one of the names in keystrokes
	Submit       string `json:"submit"`  // kind "text": the name in keystrokes of the chord that sends the pasted text
}

type response struct {
	// Only a reviewed draft waits for a hook. This channel stays inside the
	// helper and belongs to one write, even for two prompts with equal text.
	submitted   <-chan struct{}
	Accepted    bool   `json:"accepted,omitempty"`
	Unconfirmed bool   `json:"unconfirmed,omitempty"`
	Screen      string `json:"screen,omitempty"`
	Token       string `json:"token,omitempty"`
	OK          bool   `json:"ok"`
	Reason      string `json:"reason,omitempty"`
}

// How long a caller has to send its request, and the most it may send. Without a bound, a
// client that connects and never finishes its line holds a goroutine for the rest of the
// session's life.
const (
	readDeadline  = 1 * time.Second
	askLimit      = 64 * 1024
	acceptBackoff = 50 * time.Millisecond
)

// serve answers control connections until the listener is closed.
func (w *Wrapped) serve(listener net.Listener) {
	for {
		connection, err := listener.Accept()
		if err != nil {
			// [LAW:no-silent-failure] Only a closed listener ends this loop. Returning on
			// any error at all would end it on a passing one - running out of file
			// descriptors, say - and leave the session running with a socket that still
			// accepts connections into a backlog nobody ever reads.
			if errors.Is(err, net.ErrClosed) {
				return
			}
			warn("cannot take a control connection: %v", err)
			time.Sleep(acceptBackoff)
			continue
		}
		go w.answer(connection)
	}
}

func (w *Wrapped) answer(connection net.Conn) {
	defer connection.Close()
	if err := connection.SetReadDeadline(time.Now().Add(readDeadline)); err != nil {
		warn("cannot put a deadline on a control connection: %v", err)
	}
	body, err := bufio.NewReader(io.LimitReader(connection, askLimit)).ReadBytes('\n')
	if err != nil {
		reply(connection, refuse(fmt.Sprintf("cannot read the request, which is one JSON object and a newline in at most %d bytes: %v", askLimit, err)))
		return
	}
	var asked request
	if err := json.Unmarshal(body, &asked); err != nil {
		reply(connection, refuse(fmt.Sprintf("cannot read the request: %v", err)))
		return
	}
	answer := w.inject(asked)
	// Wait outside writing. The UserPromptSubmit connection needs the same
	// lock as the write that triggered it [LAW:no-ambient-temporal-coupling].
	if answer.submitted != nil {
		answer = answer.afterSubmission(time.After(5 * time.Second))
	}
	reply(connection, answer)
}

func (r response) afterSubmission(timeout <-chan time.Time) response {
	select {
	case <-r.submitted:
		return response{OK: true, Accepted: true}
	case <-timeout:
		return response{Unconfirmed: true, Reason: "Claude did not confirm the submitted prompt."}
	}
}

func reply(connection net.Conn, answer response) {
	encoded, err := json.Marshal(answer)
	if err != nil {
		warn("cannot encode the reply: %v", err)
		return
	}
	if _, err := connection.Write(append(encoded, '\n')); err != nil {
		// [LAW:no-silent-failure] The caller is waiting to hear whether the text was typed.
		warn("cannot answer the control connection: %v", err)
	}
}

func refuse(reason string) response {
	return response{OK: false, Reason: reason}
}

// inject types a request into the child's input, or says why it did not.
func (w *Wrapped) inject(asked request) response {
	// [LAW:single-enforcer] The address reaches a caller by inheritance, and inheritance
	// does not stop at the process fritter wrapped: a second session started from inside
	// this one carries this address as its own. Only fritter knows which process it
	// wrapped, so this is where a request meant for some other session is turned away.
	if child := w.cmd.Process.Pid; asked.Pid != child {
		return refuse(fmt.Sprintf("this socket types into process %d and the request is for process %d. An address inherited from another session reaches that session, not this one", child, asked.Pid))
	}
	// [LAW:one-source-of-truth] Whether the child has turned bracketed paste on is read here,
	// where its output is: Claude Code turns it on once its input is up, so a caller about to
	// type a first prompt waits on the child's own word instead of a guess at how long it takes.
	if asked.Kind == "pasting" {
		if !w.paste.Enabled() {
			return refuse("this session has not turned bracketed paste on")
		}
		return response{OK: true}
	}
	w.writing.Lock()
	defer w.writing.Unlock()
	if w.guard != nil {
		return w.guarded(asked)
	}
	return w.send(asked)
}

func (w *Wrapped) send(asked request) response {
	keys, err := w.keys(asked)
	if err != nil {
		return refuse(err.Error())
	}
	return w.typeIn(keys)
}

// How long keys that end in ESC keep the child's input to themselves. Claude Code
// read an ESC followed within 40ms by another byte as one chord, and alone from 45ms on
// (measured 2026-09-30, hands-wire-6ic.ulk); this is vim's default for the same wait.
const loneEscape = 100 * time.Millisecond

// typeIn writes a request's keys into the child's input.
//
// [LAW:no-ambient-temporal-coupling] A terminal tells an Escape from the start of a chord
// only by the silence after it: an ESC followed at once by Ctrl-C is read as Alt+Ctrl-C,
// and the Escape that was to stop a turn stops nothing. fritter is the one writer into the
// child's input, so it owns that silence: whatever comes next, a request or the user's own
// keys, waits behind the ESC until it has been read alone.
func (w *Wrapped) typeIn(keys []byte) response {
	if n, err := w.master.Write(keys); err != nil {
		if n > 0 {
			return response{Unconfirmed: true, Reason: "Some input reached the terminal. Check the session before trying again."}
		}
		return refuse(fmt.Sprintf("cannot write to the session: %v", err))
	}
	if keys[len(keys)-1] == terminalinput.Escape {
		time.Sleep(loneEscape)
	}
	return response{OK: true}
}

// keys translates the input fields of a request after the socket has routed it.
func (w *Wrapped) keys(asked request) ([]byte, error) {
	return w.paste.Keys(terminalinput.Request{
		Kind:    asked.Kind,
		Text:    asked.Text,
		Command: asked.Command,
		Key:     asked.Key,
		Submit:  asked.Submit,
	})
}

// control is the socket callers reach this session through, and the private directory it
// lives in.
//
// [LAW:types-are-the-program] The address exists only alongside the listener and the
// directory that holds it, so there is no way to publish an address that nothing is
// listening on and no way to close the socket while leaving its directory behind.
type control struct {
	listener net.Listener
	address  string
	dir      string
}

// listen opens a session's control socket in a directory of its own under parent.
//
// The directory is the session's alone at 0700 and the socket inside it is 0600. Both are
// needed: parent defaults to whatever TMPDIR names, which is private for a login shell but
// is the world-writable /tmp under launchd and cron, and a socket anyone may dial is a
// socket anyone may type `!rm -rf ~` into.
func listen(parent string) (*control, error) {
	dir, err := os.MkdirTemp(parent, "fritter-")
	if err != nil {
		return nil, fmt.Errorf("cannot make a socket directory in %s: %w", parent, err)
	}
	address := filepath.Join(dir, "session.sock")
	// [LAW:no-silent-failure] macOS refuses a unix socket path over 104 bytes with a
	// bind error that names nothing useful, so the length is checked where the path is
	// chosen and reported with the path that was too long.
	if len(address) >= 104 {
		os.RemoveAll(dir)
		return nil, fmt.Errorf("the socket path is %d bytes, over the 104 macOS allows: %s", len(address), address)
	}
	listener, err := net.Listen("unix", address)
	if err != nil {
		os.RemoveAll(dir)
		return nil, fmt.Errorf("cannot listen on %s: %w", address, err)
	}
	if err := os.Chmod(address, 0o600); err != nil {
		listener.Close()
		os.RemoveAll(dir)
		return nil, fmt.Errorf("cannot make the socket %s private: %w", address, err)
	}
	return &control{listener: listener, address: address, dir: dir}, nil
}

// close stops answering and takes the socket and its directory away with it. A socket
// left behind outlives the session it addressed, and the next caller to dial it reaches
// nothing while believing it reached a session.
func (c *control) close() {
	c.listener.Close()
	if err := os.RemoveAll(c.dir); err != nil {
		warn("cannot remove the socket directory %s: %v", c.dir, err)
	}
}
