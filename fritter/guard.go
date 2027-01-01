package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"hash"
	"io"
	"regexp"
	"slices"
	"strings"
	"sync"

	"charm.land/cvt"
	"github.com/bmf/cc-hands/fritter/internal/terminalinput"
	uv "github.com/charmbracelet/ultraviolet"
	"golang.org/x/sys/unix"
)

// The output pump must be able to drain the child even during a blocking
// write to its input. Only the writer holds both locks, in writing, view order.
type guard struct {
	view     sync.Mutex
	emulator *cvt.Emulator
	sized    bool
	frame    uint64

	// Held under Wrapped.writing. A screen repaint cannot acknowledge a key.
	generation  uint64
	pending     bool
	session     string
	started     bool
	choice      bool
	startupText bool
	line        hash.Hash // nil once the prompt was edited
	afterKeys   uint64
	manual      []manualReceipt
	expected    string
	submitted   chan struct{}
}

type manualReceipt struct {
	digest     string
	generation uint64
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
	d.frame++
	return d.emulator.Write(output)
}

// Focus changes, cursor positions and terminal identification are replies,
// not a draft. Treat an ambiguous or incomplete sequence as keyboard input.
var reports = regexp.MustCompile("^(?:\\x1b(?:\\[(?:[IO]|[0-9]+;[0-9]+R|[?>][0-9;]*c|\\?[0-9]+;[0-9]+\\$y)|\\](?:10|11);rgb:[0-9a-fA-F/]+(?:\\x07|\\x1b\\\\)))+$")

var (
	arrows     = regexp.MustCompile("^(?:\\x1b\\[[ABCD])*$")
	horizontal = regexp.MustCompile("^(?:\\x1b\\[[CD])+$")
	emptyLine  = sha256.Sum256(nil)
)

func (g *guard) keyboard(input []byte) {
	if len(input) == 0 || reports.Match(input) {
		return
	}
	g.generation++
	g.pending = true
	g.expected = ""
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
	for len(input) > 0 {
		part, rest, enter := bytes.Cut(input, []byte{'\r'})
		if len(part) != 0 {
			g.view.Lock()
			g.afterKeys = g.frame
			g.view.Unlock()
			// Literal text can still provide exact evidence when its repaint
			// is batched with Return. Editing keys are the editor's business.
			// A cursor move within an empty line leaves it empty.
			if g.line != nil && horizontal.Match(part) && bytes.Equal(g.line.Sum(nil), emptyLine[:]) {
				part = nil
			}
			if bytes.IndexFunc(part, func(r rune) bool { return r < ' ' || r == '\x7f' }) >= 0 {
				g.line = nil
			}
			if g.line != nil {
				_, _ = g.line.Write(part)
			}
		}
		if enter {
			// Claude treats Return with trailing bytes in a paste as a
			// newline. It cannot acknowledge the input behind that Return.
			if len(rest) == 0 {
				g.manualReturn()
			}
			if g.line == nil {
				g.line = sha256.New()
			} else {
				g.line.Reset()
			}
		}
		input = rest
	}
}

// [LAW:one-source-of-truth] The editor owns the words it drew. This recovers
// an identity for a rendered one-row edit, not an opinion about where keys
// go. The caller still checks the fresh screen for an empty input box.
func (g *guard) manualReturn() {
	g.view.Lock()
	defer g.view.Unlock()
	if !g.sized || g.emulator.Width() < 2 {
		return
	}
	for row := g.emulator.Height() - 1; row > 0; row-- {
		column := 0
		for column < g.emulator.Width()-2 && g.emulator.CellAt(column, row).Content == " " {
			column++
		}
		if g.emulator.CellAt(column, row).Content != "❯" ||
			g.emulator.CellAt(column+1, row).Content != "\u00a0" {
			continue
		}
		if g.emulator.CellAt(column, row-1).Content != "─" {
			return
		}
		digest := ""
		if g.line != nil {
			literal := g.line.Sum(nil)
			if bytes.Equal(literal, emptyLine[:]) {
				return
			}
			digest = fmt.Sprintf("%x", literal)
		} else if g.frame > g.afterKeys && row+1 < g.emulator.Height() &&
			g.emulator.CellAt(column, row+1).Content == "─" {
			digest = g.drawnWords(column+2, row)
		}
		g.manual = append(g.manual, manualReceipt{digest: digest, generation: g.generation})
		return
	}
}

func (g *guard) drawnWords(column, row int) string {
	var words strings.Builder
	for x := column; x < g.emulator.Width(); x++ {
		cell := g.emulator.CellAt(x, row)
		if cell.Style.Attrs&uv.AttrFaint != 0 {
			return ""
		}
		words.WriteString(cell.Content)
	}
	if text := strings.TrimRight(words.String(), " "); text != "" {
		return fmt.Sprintf("%x", sha256.Sum256([]byte(text)))
	}
	return ""
}

func (g *guard) acknowledge(asked request) {
	switch asked.Kind {
	case "started":
		if !g.started && g.choice {
			g.pending = false
		}
		g.submitted = nil
		if g.session != asked.Session {
			g.manual = nil
			g.expected = ""
		}
		g.started = true
		g.session = asked.Session
		g.generation++
	case "ended":
		if asked.Session == g.session {
			g.submitted = nil
			g.session = ""
			g.manual = nil
			g.expected = ""
			g.generation++
		}
	case "submitted":
		if g.session != asked.Session || asked.Notification {
			return
		}
		for i, receipt := range g.manual {
			if receipt.digest != "" && receipt.digest != asked.Digest {
				continue
			}
			// [LAW:no-ambient-temporal-coupling] A hook that could be
			// for an earlier Return cannot confirm the latest one.
			g.manual = slices.Delete(g.manual, i, i+1)
			if receipt.digest != "" && receipt.generation == g.generation {
				g.pending = false
			}
			return
		}
		if g.expected != "" && g.expected == asked.Kept {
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
	g.expected = fmt.Sprintf("%x", sha256.Sum256([]byte(strings.TrimSpace(text))))
	if draft && result.OK {
		g.submitted = make(chan struct{})
		return response{submitted: g.submitted}
	}
	return result
}
