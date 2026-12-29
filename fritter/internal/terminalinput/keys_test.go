package terminalinput

import (
	"strings"
	"testing"
)

func TestKeysEncodeInput(t *testing.T) {
	for _, c := range []struct {
		name      string
		announced string
		request   Request
		want      string
	}{
		{"bracketed draft sent by Enter", "\x1b[?2004h", Request{Kind: "text", Text: "two\nlines", Submit: "enter"}, "\x1b[200~two\nlines\x1b[201~\r"},
		{"bracketed draft sent by Ctrl-Q", "\x1b[?2004h", Request{Kind: "text", Text: "two\nlines", Submit: "ctrl_q"}, "\x1b[200~two\nlines\x1b[201~\x11"},
		{"bare single line", "", Request{Kind: "text", Text: "one line", Submit: "enter"}, "one line\r"},
		{"only the command argument is pasted", "\x1b[?2004h", Request{Kind: "command", Command: "/btw", Text: "two\nlines"}, "/btw \x1b[200~two\nlines\x1b[201~\r"},
		{"command without an argument", "\x1b[?2004h", Request{Kind: "command", Command: "/clear"}, "/clear\r"},
		{"named control key", "", Request{Kind: "key", Key: "ctrl_c"}, "\x03"},
	} {
		t.Run(c.name, func(t *testing.T) {
			var mode Mode
			_, _ = mode.Write([]byte(c.announced))
			got, err := mode.Keys(c.request)
			if err != nil || string(got) != c.want {
				t.Fatalf("terminal input was %q, %v; want %q", got, err, c.want)
			}
		})
	}
}

func TestInvalidRequestsReturnNoTerminalInput(t *testing.T) {
	for _, c := range []struct {
		name      string
		announced string
		request   Request
		reason    string
	}{
		{"unbracketed newlines would submit separate prompts", "", Request{Kind: "text", Text: "first\nsecond", Submit: "enter"}, "bracketed paste"},
		{"a paste terminator in a draft", "\x1b[?2004h", Request{Kind: "text", Text: "look at \x1b[201~ this", Submit: "enter"}, "control byte"},
		{"an interrupt in a draft", "\x1b[?2004h", Request{Kind: "text", Text: "a\x03b", Submit: "enter"}, "control byte"},
		{"a carriage return in a draft", "\x1b[?2004h", Request{Kind: "text", Text: "first\rsecond", Submit: "enter"}, "control byte"},
		{"a tab in a draft", "\x1b[?2004h", Request{Kind: "text", Text: "a\tb", Submit: "enter"}, "control byte"},
		{"an interrupt in a command argument", "\x1b[?2004h", Request{Kind: "command", Command: "/btw", Text: "a\x03b"}, "control byte"},
		{"an escape in a command", "\x1b[?2004h", Request{Kind: "command", Command: "/b\x1btw", Text: "a"}, "control byte"},
		{"unknown key", "", Request{Kind: "key", Key: "f13"}, "no key named"},
		{"unknown kind", "", Request{Kind: "shout", Text: "hi"}, "no request kind named"},
		{"missing command", "", Request{Kind: "command", Text: "hi"}, "one word"},
		{"two-word command", "", Request{Kind: "command", Command: "/btw hi", Text: "there"}, "one word"},
		{"missing submit chord", "", Request{Kind: "text", Text: "hi"}, "names the chord that sends it"},
		{"unknown submit chord", "", Request{Kind: "text", Text: "hi", Submit: "f13"}, "is neither"},
		{"Escape as a submit chord", "", Request{Kind: "text", Text: "hi", Submit: "escape"}, "is neither"},
	} {
		t.Run(c.name, func(t *testing.T) {
			var mode Mode
			_, _ = mode.Write([]byte(c.announced))
			got, err := mode.Keys(c.request)
			if len(got) != 0 || err == nil || !strings.Contains(err.Error(), c.reason) {
				t.Fatalf("terminal input was %q, %v; want no bytes and a refusal naming %q", got, err, c.reason)
			}
		})
	}
}
