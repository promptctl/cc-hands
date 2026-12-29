package terminalinput

import "testing"

func TestPasteModeReadsWhatTheChildAnnounced(t *testing.T) {
	mode := new(Mode)
	if mode.Enabled() {
		t.Fatal("bracketed paste must be off until the child asks for it")
	}
	mode.Write([]byte("some output\x1b[?2004hmore"))
	if !mode.Enabled() {
		t.Fatal("the child turned bracketed paste on and it was not noticed")
	}
	mode.Write([]byte("\x1b[?2004l"))
	if mode.Enabled() {
		t.Fatal("the child turned bracketed paste off and it was not noticed")
	}
}

func TestPasteModeSurvivesASequenceSplitAcrossReads(t *testing.T) {
	// A pty read can end anywhere, including the middle of the sequence that announces
	// the mode. Missing it would mean injecting bare newlines into a session that would
	// have taken a paste, which submits a half-written message.
	mode := new(Mode)
	mode.Write([]byte("output\x1b[?20"))
	mode.Write([]byte("04h"))
	if !mode.Enabled() {
		t.Fatal("a split mode sequence was missed")
	}
}

func TestEncodeBracketsOnlyWhenTheChildAcceptsItAndSaysWhichItDid(t *testing.T) {
	// The caller needs the same reading of the mode that the bytes were made with. Asked
	// twice - once to decide whether multi-line text is safe, once to encode it - the
	// child can turn bracketing off in between, and a message accepted as one paste goes
	// as several submitted prompts under an ok.
	mode := new(Mode)
	pasted, bracketed := mode.encode("a\nb")
	if string(pasted) != "a\nb" || bracketed {
		t.Fatalf("with paste off, text must go as it is and say so, got %q bracketed=%v", pasted, bracketed)
	}
	mode.Write([]byte("\x1b[?2004h"))
	pasted, bracketed = mode.encode("a\nb")
	if string(pasted) != "\x1b[200~a\nb\x1b[201~" || !bracketed {
		t.Fatalf("with paste on, text must be bracketed and say so, got %q bracketed=%v", pasted, bracketed)
	}
}

func TestTheModeIsReadFromCommandsAndNotFromWhatTheChildPrints(t *testing.T) {
	// A string sequence - a window title, a tmux passthrough - carries text the terminal
	// shows or forwards, not commands it obeys. Matching the mode bytes inside one lets a
	// title turn bracketing off on a session that still has it on, and a passthrough turn
	// it on where nothing did - after which an injection puts a literal ESC[200~ into the
	// input box.
	for _, c := range []struct {
		name   string
		writes []string
		on     bool
	}{
		{"the child turns it on", []string{"\x1b[?2004h"}, true},
		{"a title that happens to contain the off sequence", []string{"\x1b[?2004h", "\x1b]0;claude \x1b[?2004l here\x07"}, true},
		{"a tmux passthrough that contains the on sequence", []string{"\x1bPtmux;\x1b\x1b[?2004h\x1b\\"}, false},
		{"a title split across two writes", []string{"\x1b[?2004h", "\x1b]0;claude \x1b[?20", "04l here\x07"}, true},
		{"the child really does turn it off after a title", []string{"\x1b[?2004h", "\x1b]0;claude\x07", "\x1b[?2004l"}, false},
		// An opener with no terminator, printed as part of something rendered. A payload
		// is printable, so the line break after it says it was never a string, and the
		// mode changes that follow are still commands.
		{"a stray opener does not hide the mode for good", []string{"output \x1b] more\r\n", "\x1b[?2004h"}, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			mode := new(Mode)
			for _, w := range c.writes {
				mode.Write([]byte(w))
			}
			if mode.Enabled() != c.on {
				t.Fatalf("after %q: enabled=%v, want %v", c.writes, mode.Enabled(), c.on)
			}
		})
	}
}

// wrap runs argv under fritter on a pty of its own and returns a way to ask it things.
