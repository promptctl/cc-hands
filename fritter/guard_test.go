package main

import (
	"strings"
	"testing"
)

func TestOnlyTheLatestSubmissionReleasesTheKeyboard(t *testing.T) {
	g := observe()
	defer g.close()
	g.keyboard([]byte("\x1b[I\x1b[20;30R\x1b[?1;2c\x1b[O"))
	if g.pending {
		t.Fatal("a terminal report took the keyboard")
	}
	g.keyboard([]byte("\r"))
	g.acknowledge("started")
	if g.pending {
		t.Fatal("the initial trust choice survived SessionStart")
	}

	g.keyboard([]byte("first\r"))
	g.keyboard([]byte("second"))
	g.acknowledge("submitted")
	g.acknowledge("started")
	if !g.pending {
		t.Fatal("an older hook released a new draft")
	}
	g.keyboard([]byte("\r"))
	g.keyboard([]byte("third\r"))
	g.acknowledge("submitted")
	if !g.pending {
		t.Fatal("a delayed confirmation paid for a later Return")
	}
	g.acknowledge("submitted")
	if g.pending {
		t.Fatal("three acknowledged submissions held the keyboard")
	}
}

func TestDelayedStartIsNotASubmit(t *testing.T) {
	g := observe()
	defer g.close()
	g.keyboard([]byte("first\r"))
	g.acknowledge("started")
	if !g.pending {
		t.Fatal("a late startup event acknowledged an unrelated prompt")
	}
}

func TestRepaintCannotAcknowledgeKeysOrReviveTheLastCapture(t *testing.T) {
	w := &Wrapped{guard: observe(), paste: newPasteMode()}
	defer w.guard.close()
	w.guard.resize(80, 24)
	output := w.guard.output(w.paste)
	draw := func(prompt string) {
		t.Helper()
		if _, err := output.Write([]byte("\x1b[?2004h\x1b[2J\x1b[H────\r\n❯\u00a0" + prompt + "\r\n────")); err != nil {
			t.Fatal(err)
		}
	}
	draw("\x1b[2mTry a question\x1b[0m")
	empty := w.guarded(request{Kind: "screen"})
	if !empty.OK || !strings.Contains(empty.Screen, "Try a question") || !strings.Contains(empty.Screen, "\x1b[2m") {
		t.Fatal("lost the styled prompt")
	}
	send := request{Kind: "guarded_text", Token: empty.Token, Text: " test", Submit: "enter"}
	draw("restored")
	if w.guarded(send).OK {
		t.Fatal("wrote after redraw")
	}
	draw("\x1b[2mTry a question\x1b[0m")
	w.guard.keyboard([]byte("a"))
	if w.guarded(send).OK {
		t.Fatal("wrote with a key pending before repaint")
	}
	draw("a")
	w.guard.keyboard([]byte("\r"))
	w.guard.acknowledge("submitted")
	draw("\x1b[2mTry a question\x1b[0m")
	if w.guarded(send).OK {
		t.Fatal("accepted a capture predating the keyboard submission")
	}
	if _, err := output.Write(pasteOff); err != nil {
		t.Fatal(err)
	}
	if w.guarded(request{Kind: "screen"}).OK {
		t.Fatal("captured without paste mode")
	}
}
