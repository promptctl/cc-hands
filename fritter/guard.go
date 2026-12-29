package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"hash"
	"io"
	"regexp"
	"strings"
	"sync"

	"charm.land/cvt"
	"github.com/bmf/cc-hands/fritter/internal/terminalinput"
	"golang.org/x/sys/unix"
)

// The output pump must be able to drain the child even during a blocking
// write to its input. Only the writer holds both locks, in writing, view order.
type guard struct {
	view     sync.Mutex
	emulator *cvt.Emulator
	sized    bool

	// Held under Wrapped.writing. A screen repaint cannot acknowledge a key.
	generation  uint64
	pending     bool
	session     string
	started     bool
	choice      bool
	startupText bool
	line        hash.Hash
	expected    string
	injected    bool
	submitted   chan struct{}
}

func observe() *guard {
	terminal := cvt.NewEmulator(80, 24)
	terminal.SetScrollbackSize(0)
	// Only the real terminal answers requests. A virtual answer reaching
	// the child would be indistinguishable from someone typing.
	go func() { _, _ = io.Copy(io.Discard, terminal) }()
	return &guard{emulator: terminal, line: sha256.New()}
}

func (g *guard) close() {
	g.view.Lock()
	defer g.view.Unlock()
	g.sized = false
	_ = g.emulator.Close()
}

func (g *guard) resize(cols, rows int) {
	g.view.Lock()
	defer g.view.Unlock()
	g.sized = cols > 0 && rows > 0 && cols <= 1024 && rows <= 512
	if g.sized {
		g.emulator.Resize(cols, rows)
	}
}

type display struct {
	*guard
	paste *terminalinput.Mode
}

func (g *guard) output(paste *terminalinput.Mode) io.Writer { return display{g, paste} }

func (d display) Write(output []byte) (int, error) {
	d.view.Lock()
	defer d.view.Unlock()
	_, _ = d.paste.Write(output)
	return d.emulator.Write(output)
}

// Focus changes, cursor positions and terminal identification are replies,
// not a draft. Treat an ambiguous or incomplete sequence as keyboard input.
var reports = regexp.MustCompile("^(?:\\x1b(?:\\[(?:[IO]|[0-9]+;[0-9]+R|[?>][0-9;]*c|\\?[0-9]+;[0-9]+\\$y)|\\](?:10|11);rgb:[0-9a-fA-F/]+(?:\\x07|\\x1b\\\\)))+$")

var arrows = regexp.MustCompile("^(?:\\x1b\\[[ABCD])*$")

func (g *guard) keyboard(input []byte) {
	if len(input) == 0 || reports.Match(input) {
		return
	}
	g.generation++
	g.pending = true
	g.expected = ""
	g.injected = false
	g.submitted = nil
	if !g.started {
		// Sign-in and the trust menu precede the first session. Never hash a
		// login response. A final menu selection can include navigation.
		for len(input) > 0 {
			part, rest, enter := bytes.Cut(input, []byte{'\r'})
			g.startupText = g.startupText || !arrows.Match(part)
			g.choice = enter && !g.startupText
			if enter {
				g.startupText = false
			}
			input = rest
		}
		return
	}
	// [LAW:parse-dont-validate] Only an accepted prompt with the actual
	// submitted words can release the keyboard. Repaints and background
	// prompts say nothing about edits still in the terminal. Discard the
	// digest on every subsequent key, even if the display has yet to move.
	for len(input) > 0 {
		part, rest, enter := bytes.Cut(input, []byte{'\r'})
		_, _ = g.line.Write(part)
		if enter {
			if len(rest) == 0 {
				g.expected = fmt.Sprintf("%x", g.line.Sum(nil))
			}
			g.line.Reset()
		}
		input = rest
	}
}

func (g *guard) acknowledge(asked request) {
	switch asked.Kind {
	case "started":
		if !g.started && g.choice {
			g.pending = false
		}
		g.submitted = nil
		g.started = true
		g.session = asked.Session
		g.generation++
	case "ended":
		if asked.Session == g.session {
			g.submitted = nil
			g.session = ""
			g.generation++
		}
	case "submitted":
		digest := asked.Digest
		if g.injected {
			digest = asked.Kept
		}
		if g.session == asked.Session && g.expected != "" && digest == g.expected {
			g.pending = false
			g.expected = ""
			if g.submitted != nil {
				close(g.submitted)
				g.submitted = nil
			}
		}
	}
}

func (w *Wrapped) guarded(asked request) response {
	g := w.guard
	if asked.Session == "" {
		return refuse("Start a new connected session from Hands setup.")
	}
	switch asked.Kind {
	case "started", "submitted", "ended":
		g.acknowledge(asked)
		return response{OK: true}
	}
	if g.session != asked.Session {
		return refuse("The session in this terminal changed. Check the intended conversation.")
	}
	draft := asked.Kind == "guarded_draft"
	switch asked.Kind {
	case "guarded_key":
		asked.Kind = "key"
	case "screen", "guarded_text", "guarded_draft", "guarded_command":
		if g.pending {
			return refuse("Finish the current input in Terminal. If the prompt is already empty, start a fresh session.")
		}
	default:
		return refuse("This session requires the Terminal connection in Hands.app.")
	}
	g.view.Lock()
	if asked.Kind != "key" {
		if !g.sized || !w.paste.Enabled() {
			g.view.Unlock()
			return refuse("Wait for the Claude Code prompt in Terminal.")
		}
		shown := g.emulator.Render()
		token := fmt.Sprintf("%d:%x", g.generation, sha256.Sum256([]byte(shown)))
		if asked.Kind == "screen" {
			g.view.Unlock()
			return response{OK: true, Screen: shown, Token: token}
		}
		if token != asked.Token {
			g.view.Unlock()
			return refuse("The terminal changed. Check the prompt before trying again.")
		}
		if draft || asked.Kind == "guarded_text" {
			asked.Kind = "text"
		} else {
			asked.Kind = "command"
		}
	}
	keys, err := w.keys(asked)
	g.view.Unlock()
	if err != nil {
		return refuse(err.Error())
	}
	// [LAW:single-enforcer] A subprocess can take the foreground without
	// changing the PID in the session's hook or closing this socket.
	group, err := unix.IoctlGetInt(int(w.master.Fd()), unix.TIOCGPGRP)
	if err != nil || group != asked.Pid {
		return refuse("Claude Code doesn’t have the keyboard. Return to its prompt in Terminal.")
	}
	g.generation++
	result := w.typeIn(keys)
	if asked.Kind == "text" {
		return g.wrote(asked.Text, draft, result)
	}
	return result
}

func (g *guard) wrote(text string, draft bool, result response) response {
	if !result.OK && !result.Unconfirmed {
		return result
	}
	g.pending = true
	g.injected = true
	g.expected = fmt.Sprintf("%x", sha256.Sum256([]byte(strings.TrimSpace(text))))
	if draft && result.OK {
		g.submitted = make(chan struct{})
		return response{submitted: g.submitted}
	}
	return result
}
