package terminalinput

import (
	"errors"
	"fmt"
	"strings"
)

// Request is the terminal input portion of a control request after routing.
type Request struct {
	Kind    string
	Text    string
	Command string
	Key     string
	Submit  string
}

// The named chords hands can ask for, and the bytes a terminal sends for each.
//
// This mapping is terminal knowledge and so it lives here rather than in hands' core.
// What a leading slash or at-sign means to Claude Code is the opposite: that is the
// caller's domain, and fritter types the text it is given without re-deciding it
// `[LAW:single-enforcer]`.
var keystrokes = map[string]string{
	"escape": "\x1b",
	"enter":  "\r",
	"ctrl_c": "\x03",
	"ctrl_e": "\x05",
	"ctrl_h": "\x08",
	"ctrl_k": "\x0b",
	"ctrl_u": "\x15",
	// Ctrl-Q is XON: it reaches a child whose terminal is raw, as Claude Code's is while it
	// draws its prompt. The brain binds it to submitting its prompt, a chord no dialog binds.
	"ctrl_q":    "\x11",
	"up":        "\x1b[A",
	"down":      "\x1b[B",
	"tab":       "\t",
	"shift_tab": "\x1b[Z",
}

// Keys returns the terminal bytes for a request.
//
// A text request is the text and the chord it names to send it, as someone at the keyboard
// would type them, pasted when the child asked for bracketing so that a newline inside it
// stays a newline. It goes as one write: the child reads the paste and the chord behind it
// together, and the chord sends what is in the box. Which chord sends is the caller's to
// say: Return for a session on Claude Code's defaults, the brain's own submit chord for the
// brain, whose Return a dialog would take as yes.
func (p *Mode) Keys(asked Request) ([]byte, error) {
	switch asked.Kind {
	case "text":
		pasted, err := p.pasted(asked.Text)
		if err != nil {
			return nil, err
		}
		// Only a chord that sends a prompt: a trailing ESC, or an arrow, read with the paste
		// would be a chord of its own and send nothing.
		if asked.Submit != "enter" && asked.Submit != "ctrl_q" {
			return nil, fmt.Errorf("a text request names the chord that sends it, enter or ctrl_q, and %q is neither", asked.Submit)
		}
		submit := keystrokes[asked.Submit]
		return append(pasted, submit...), nil
	case "command":
		// A command is typed, and only its text pasted. A program that folds a long paste
		// into a placeholder folds whatever the paste began with: a command pasted with its
		// text reaches Claude Code as "[Pasted text #1]", which is a prompt, not a command.
		if asked.Command == "" || strings.ContainsAny(asked.Command, " \n") {
			return nil, fmt.Errorf("a command is one word, got %q", asked.Command)
		}
		if offending, at := controlByte(asked.Command); at >= 0 {
			return nil, fmt.Errorf("this command holds the control byte %#02x at offset %d", offending, at)
		}
		if asked.Text == "" {
			return append([]byte(asked.Command), keystrokes["enter"]...), nil
		}
		pasted, err := p.pasted(asked.Text)
		if err != nil {
			return nil, err
		}
		return append(append([]byte(asked.Command+" "), pasted...), keystrokes["enter"]...), nil
	case "key":
		chord, known := keystrokes[asked.Key]
		if !known {
			return nil, fmt.Errorf("no key named %q", asked.Key)
		}
		return []byte(chord), nil
	default:
		return nil, fmt.Errorf("no request kind named %q", asked.Kind)
	}
}

// pasted is text as a paste into the child: bracketed when the child asked for it.
func (p *Mode) pasted(text string) ([]byte, error) {
	// [LAW:parse-dont-validate] Text is characters and newlines. A control byte in it
	// is a keystroke wearing text's clothes: an ESC ends the bracketing early, and a
	// 0x03 is a Ctrl-C.
	if offending, at := controlByte(text); at >= 0 {
		return nil, fmt.Errorf("this text holds the control byte %#02x at offset %d, which is a keystroke and not a character; send a key request for it", offending, at)
	}
	pasted, bracketed := p.encode(text)
	// [LAW:no-silent-failure] Bare newlines are Returns, so without bracketing a
	// multi-line message arrives as several submitted prompts.
	if !bracketed && strings.Contains(text, "\n") {
		return nil, errors.New("this session has not turned bracketed paste on, so the newlines in this text would submit it as several separate prompts")
	}
	return pasted, nil
}

// controlByte finds the first byte in text that is a keystroke rather than a character,
// and where it is. A newline is neither: bracketing carries it into the message.
func controlByte(text string) (byte, int) {
	for i := 0; i < len(text); i++ {
		if b := text[i]; (b < 0x20 && b != '\n') || b == del {
			return b, i
		}
	}
	return 0, -1
}
