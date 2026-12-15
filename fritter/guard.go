package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"io"
	"regexp"
	"sync"

	"charm.land/cvt"
	"golang.org/x/sys/unix"
)

// The output pump must be able to drain the child even during a blocking
// write to its input. Only the writer holds both locks, in writing, view order.
type guard struct {
	view     sync.Mutex
	emulator *cvt.Emulator
	sized    bool

	// Held under Wrapped.writing. A screen repaint cannot acknowledge a key.
	generation      uint64
	pending         bool
	returns         int
	endedWithReturn bool
	started         bool
	initialReturn   bool
}

func observe() *guard {
	terminal := cvt.NewEmulator(80, 24)
	terminal.SetScrollbackSize(0)
	// Only the real terminal answers requests. A virtual answer reaching
	// the child would be indistinguishable from someone typing.
	go func() { _, _ = io.Copy(io.Discard, terminal) }()
	return &guard{emulator: terminal}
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
	paste *pasteMode
}

func (g *guard) output(paste *pasteMode) io.Writer { return display{g, paste} }

func (d display) Write(output []byte) (int, error) {
	d.view.Lock()
	defer d.view.Unlock()
	_, _ = d.paste.Write(output)
	return d.emulator.Write(output)
}

// Focus changes, cursor positions and terminal identification are replies,
// not a draft. Treat an ambiguous or incomplete sequence as keyboard input.
var reports = regexp.MustCompile("^(?:\\x1b(?:\\[(?:[IO]|[0-9]+;[0-9]+R|[?>][0-9;]*c|\\?[0-9]+;[0-9]+\\$y)|\\](?:10|11);rgb:[0-9a-fA-F/]+(?:\\x07|\\x1b\\\\)))+$")

func (g *guard) keyboard(input []byte) {
	if len(input) == 0 || reports.Match(input) {
		return
	}
	g.initialReturn = g.generation == 0 && bytes.Equal(input, []byte{'\r'})
	g.generation++
	g.pending = true
	g.returns += bytes.Count(input, []byte{'\r'})
	g.endedWithReturn = input[len(input)-1] == '\r'
}

// The first SessionStart can follow a trust decision. It cannot acknowledge
// later drafts or a queued prompt. A delayed submit pays off only one Return,
// never input that arrived after it. Ambiguous edits stay with the keyboard.
func (g *guard) acknowledge(kind string) {
	if kind == "started" {
		if g.started {
			return
		}
		g.started = true
		if !g.initialReturn || g.generation != 1 {
			return
		}
	}
	if g.returns == 0 {
		return
	}
	g.returns--
	if g.returns == 0 && g.endedWithReturn {
		g.pending = false
	}
}

func (w *Wrapped) guarded(asked request) response {
	g := w.guard
	switch asked.Kind {
	case "started", "submitted":
		g.acknowledge(asked.Kind)
		return response{OK: true}
	case "guarded_key":
		asked.Kind = "key"
	case "screen", "guarded_text", "guarded_command":
		if g.pending {
			return refuse("Finish the current input in Terminal before asking Hands to type. If it was cancelled, start a fresh session.")
		}
	default:
		return refuse("This session requires the Terminal connection in Hands.app.")
	}
	g.view.Lock()
	if asked.Kind != "key" {
		if !g.sized || !w.paste.enabled() {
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
		if asked.Kind == "guarded_text" {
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
	if asked.Kind == "text" {
		g.returns++
		g.pending = true
		g.endedWithReturn = true
	}
	if err := w.typeIn(keys); err != nil {
		return refuse(fmt.Sprintf("cannot write to the session: %v", err))
	}
	return response{OK: true}
}
