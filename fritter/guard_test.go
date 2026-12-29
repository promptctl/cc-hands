package main

import (
	"crypto/sha256"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/bmf/cc-hands/fritter/internal/terminalinput"
)

func submitted(message string) request {
	return request{Kind: "submitted", Session: "shop", Digest: fmt.Sprintf("%x", sha256.Sum256([]byte(message)))}
}

func TestOnlyTheLatestSubmissionReleasesTheKeyboard(t *testing.T) {
	g := observe()
	defer g.close()
	g.keyboard([]byte("\x1b[I\x1b[20;30R\x1b[?1;2c\x1b[O"))
	if g.pending {
		t.Fatal("a terminal report took the keyboard")
	}
	g.keyboard([]byte("login\r"))
	g.keyboard([]byte("\r\x1b[A\r"))
	g.acknowledge(request{Kind: "started", Session: "shop"})
	if g.pending {
		t.Fatal("a completed startup menu kept the keyboard")
	}
	g.keyboard([]byte("first\r"))
	g.keyboard([]byte("second"))
	g.acknowledge(submitted("first"))
	g.acknowledge(request{Kind: "started", Session: "shop"})
	if !g.pending {
		t.Fatal("an older hook released a new draft")
	}
	g.keyboard([]byte("\r"))
	g.keyboard([]byte("third\r"))
	g.acknowledge(submitted("second"))
	if !g.pending {
		t.Fatal("a delayed confirmation paid for a later Return")
	}
	g.acknowledge(submitted("third"))
	if g.pending {
		t.Fatal("the accepted prompt held the keyboard")
	}
	g.keyboard([]byte("draft\\\r"))
	g.acknowledge(submitted("<task-notification>finished</task-notification>"))
	if !g.pending {
		t.Fatal("a notification accepted an unfinished draft")
	}
}

func TestDelayedStartIsNotASubmit(t *testing.T) {
	for _, input := range []string{"first\r", "\x1b[A\rnew"} {
		g := observe()
		g.keyboard([]byte(input))
		g.acknowledge(request{Kind: "started", Session: "shop"})
		g.close()
		if !g.pending {
			t.Fatal("a late startup event acknowledged an unrelated prompt")
		}
	}
}

func TestSessionChangesInvalidateTheFormerRecipient(t *testing.T) {
	w := &Wrapped{guard: observe(), paste: new(terminalinput.Mode)}
	defer w.guard.close()
	w.guarded(request{Kind: "started", Session: "shop"})
	w.guarded(request{Kind: "ended", Session: "shop"})
	w.guarded(request{Kind: "started", Session: "billing"})
	if answer := w.guarded(request{Kind: "guarded_key", Session: "shop", Key: "escape"}); answer.OK || !strings.Contains(answer.Reason, "conversation") {
		t.Fatal("old session reached its replacement")
	}
	w.guarded(request{Kind: "ended", Session: "shop"})
	if w.guard.session != "billing" {
		t.Fatal("a late end detached another session")
	}
}

func TestRepaintCannotAcknowledgeKeysOrReviveTheLastCapture(t *testing.T) {
	w := &Wrapped{guard: observe(), paste: new(terminalinput.Mode)}
	defer w.guard.close()
	w.guard.resize(80, 24)
	w.guarded(request{Kind: "started", Session: "shop"})
	output := w.guard.output(w.paste)
	draw := func(prompt string) {
		t.Helper()
		if _, err := output.Write([]byte("\x1b[?2004h\x1b[2J\x1b[H────\r\n❯\u00a0" + prompt + "\r\n────")); err != nil {
			t.Fatal(err)
		}
	}
	draw("\x1b[2mTry a question\x1b[0m")
	empty := w.guarded(request{Kind: "screen", Session: "shop"})
	if !empty.OK || !strings.Contains(empty.Screen, "Try a question") || !strings.Contains(empty.Screen, "\x1b[2m") {
		t.Fatal("lost the styled prompt")
	}
	send := request{Kind: "guarded_text", Session: "shop", Token: empty.Token, Text: " test", Submit: "enter"}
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
	w.guard.acknowledge(submitted("a"))
	draw("\x1b[2mTry a question\x1b[0m")
	if w.guarded(send).OK {
		t.Fatal("accepted a capture predating the keyboard submission")
	}
	if _, err := output.Write([]byte("\x1b[?2004l")); err != nil {
		t.Fatal(err)
	}
	if w.guarded(request{Kind: "screen", Session: "shop"}).OK {
		t.Fatal("captured without paste mode")
	}
}

func TestOnlyTheMatchingSubmissionConfirmsItsOwnDraft(t *testing.T) {
	g := observe()
	defer g.close()
	g.acknowledge(request{Kind: "started", Session: "shop"})
	timeout := make(chan time.Time, 1)
	timeout <- time.Time{}
	first := g.wrote(" check only", true, response{OK: true})
	hook := submitted("check only")
	hook.Kept = hook.Digest
	other := hook
	other.Session = "other"
	g.acknowledge(other)
	g.acknowledge(submitted("notification"))
	if answer := first.afterSubmission(timeout); !answer.Unconfirmed || answer.OK || !g.pending {
		t.Fatal("the wrong prompt or project confirmed a draft")
	}
	// A hook that arrives after timeout can release the keyboard. Its
	// evidence stays with the old write, even when the next words are identical.
	g.acknowledge(hook)
	if g.pending {
		t.Fatal("the late hook left the keyboard occupied")
	}
	second := g.wrote(" check only", true, response{OK: true})
	select {
	case <-second.submitted:
		t.Fatal("the first receipt confirmed the second write")
	default:
	}
	g.acknowledge(hook)
	select {
	case <-second.submitted:
		if answer := second.afterSubmission(nil); !answer.Accepted || !answer.OK {
			t.Fatal("the confirmed prompt was not acknowledged")
		}
	default:
		t.Fatal("no receipt from the matching hook")
	}
}

func TestARefusedOrPartialWriteIsNotAConfirmedSubmission(t *testing.T) {
	g := observe()
	defer g.close()
	if got := g.wrote(" do this", true, refuse("lost terminal")); got.OK || got.Unconfirmed || g.pending {
		t.Fatal("a refusal claimed the keyboard")
	}
	if got := g.wrote(" do this", true, response{Unconfirmed: true}); got.OK || !got.Unconfirmed || got.submitted != nil || !g.pending {
		t.Fatal("a partial write could be retried or settle as a complete prompt")
	}
}
