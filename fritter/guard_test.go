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
	w := &Wrapped{guard: observe(), paste: new(terminalinput.Mode)}
	g := w.guard
	defer g.close()
	g.resize(80, 24)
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
	drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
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

func drawGuardPrompt(t *testing.T, w *Wrapped, prompt string) {
	t.Helper()
	output := w.guard.output(w.paste)
	if _, err := output.Write([]byte("\x1b[?2004h\x1b[2J\x1b[H────\r\n❯\u00a0" + prompt + "\r\n────")); err != nil {
		t.Fatal(err)
	}
}

func TestEditedPromptReleasesTheKeyboard(t *testing.T) {
	for _, hookFirst := range []bool{true, false} {
		t.Run(fmt.Sprintf("hook first %v", hookFirst), func(t *testing.T) {
			w := &Wrapped{guard: observe(), paste: new(terminalinput.Mode)}
			defer w.guard.close()
			w.guard.resize(80, 24)
			w.guarded(request{Kind: "started", Session: "shop"})
			screen := request{Kind: "screen", Session: "shop"}
			drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
			w.guard.keyboard([]byte("hellp"))
			drawGuardPrompt(t, w, "hellp")
			w.guard.keyboard([]byte("\x7fo"))
			drawGuardPrompt(t, w, "hello")
			w.guard.keyboard([]byte("\r"))
			if !hookFirst {
				drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
			}
			other := submitted("hello")
			other.Session = "other"
			w.guarded(other)
			if w.guarded(screen).OK {
				t.Fatal("a repaint or another session accepted the manual input")
			}
			w.guarded(submitted("hello"))
			if hookFirst {
				drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
			}
			if got := w.guarded(screen); !got.OK || !strings.Contains(got.Screen, "Try a question") {
				t.Fatalf("accepted edit did not recover the empty prompt: %+v", got)
			}
		})
	}
}

func TestAnEarlierEditedSubmitCannotReleaseLaterInput(t *testing.T) {
	for _, later := range []string{"new draft", "new draft\r", "\r"} {
		t.Run(fmt.Sprintf("%q", later), func(t *testing.T) {
			w := &Wrapped{guard: observe(), paste: new(terminalinput.Mode)}
			defer w.guard.close()
			w.guard.resize(80, 24)
			w.guarded(request{Kind: "started", Session: "shop"})
			w.guard.keyboard([]byte("hellp\x7fo"))
			drawGuardPrompt(t, w, "hello")
			w.guard.keyboard([]byte("\r"))
			w.guard.keyboard([]byte(later))
			drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
			w.guarded(submitted("hello"))
			if w.guarded(request{Kind: "screen", Session: "shop"}).OK {
				t.Fatal("a previous hook and buffered empty screen released later input")
			}
		})
	}
}

func TestRepeatedPromptWaitsForItsOwnHook(t *testing.T) {
	for _, observed := range []bool{true, false} {
		t.Run(fmt.Sprintf("saw first edit %v", observed), func(t *testing.T) {
			w := &Wrapped{guard: observe(), paste: new(terminalinput.Mode)}
			defer w.guard.close()
			w.guard.resize(80, 24)
			w.guarded(request{Kind: "started", Session: "shop"})
			drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
			w.guard.keyboard([]byte("hellp\x7fo"))
			if observed {
				drawGuardPrompt(t, w, "hello")
			}
			w.guard.keyboard([]byte("\r"))
			w.guard.keyboard([]byte("hello\r"))

			drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
			screen := request{Kind: "screen", Session: "shop"}
			notification := submitted("<task-notification>\n<task-id>done</task-id>\n</task-notification>")
			notification.Notification = true
			w.guarded(notification)
			w.guarded(submitted("hello"))
			if w.guarded(screen).OK {
				t.Fatal("the first hook released an identical second prompt")
			}
			w.guarded(submitted("hello"))
			if got := w.guarded(screen); !got.OK {
				t.Fatalf("the second hook did not release its prompt: %+v", got)
			}
		})
	}
}

func TestReturnOutsideThePromptDoesNotWaitForASubmit(t *testing.T) {
	for _, earlier := range []string{"modal", "paste", "empty"} {
		t.Run(earlier, func(t *testing.T) {
			w := &Wrapped{guard: observe(), paste: new(terminalinput.Mode)}
			defer w.guard.close()
			w.guard.resize(80, 24)
			w.guarded(request{Kind: "started", Session: "shop"})
			switch earlier {
			case "modal":
				output := w.guard.output(w.paste)
				if _, err := output.Write([]byte("\x1b[2J\x1b[HAllow this?\r\n❯ 1. Yes")); err != nil {
					t.Fatal(err)
				}
				w.guard.keyboard([]byte("hello\r"))
			case "paste":
				drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
				w.guard.keyboard([]byte("hello\r\x15"))
			case "empty":
				drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
				w.guard.keyboard([]byte("\x1b[D\r"))
			}
			drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
			w.guard.keyboard([]byte("hello"))
			drawGuardPrompt(t, w, "hello")
			w.guard.keyboard([]byte("\r"))
			w.guarded(submitted("hello"))
			drawGuardPrompt(t, w, "\x1b[2mTry a question\x1b[0m")
			if got := w.guarded(request{Kind: "screen", Session: "shop"}); !got.OK {
				t.Fatalf("an earlier Return that could not submit held the keyboard: %+v", got)
			}
		})
	}
}

func TestRepaintCannotAcknowledgeKeysOrReviveTheLastCapture(t *testing.T) {
	w := &Wrapped{guard: observe(), paste: new(terminalinput.Mode)}
	defer w.guard.close()
	w.guard.resize(80, 24)
	w.guarded(request{Kind: "started", Session: "shop"})
	draw := func(prompt string) { drawGuardPrompt(t, w, prompt) }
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
	if _, err := w.guard.output(w.paste).Write([]byte("\x1b[?2004l")); err != nil {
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
