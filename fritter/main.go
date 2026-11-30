// Command fritter wraps an interactive terminal program and gives it a second way in.
//
// The program runs on a pseudo-terminal exactly as it would run on yours: same
// interface, same width, same signals, same exit code. Alongside it, fritter listens on
// a unix socket, and anything asked for there is typed into the program's input as
// though someone at the keyboard had typed it.
//
//	fritter [--socket-dir DIR] [--ended FILE] [--tap UPSTREAM --tap-ca VARIABLE --tap-to SOCKET] -- COMMAND [ARGS...]
//
// The socket's path is published to the child in FRITTER_SOCKET, so anything the child
// spawns - a hook, a subprocess - inherits the address and can hand it on. That is the
// whole of fritter's coupling to whatever drives it: one environment variable, carried
// by the operating system along the path that needs it.
//
// With a tap (tap.go), fritter is the child's HTTP proxy, and sends a copy of each of its
// exchanges with one server to SOCKET.
//
// With --ended, fritter writes how the child ended to FILE before it exits: "exited" and
// its code, or "signalled" and the signal's number. Its own exit says a signal as 128
// plus the signal, as shells do, which a child can exit with too; FILE cannot be misread.
// A fritter that ends without writing it has said nothing of its child: its exit is its
// own failure's, one of the codes below or the Go runtime's 2, or a signal that ended
// fritter itself.
//
// fritter knows nothing about Claude Code, and Claude Code is only its first caller.
package main

import (
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/bmf/cc-hands/fritter/intercept"
	"golang.org/x/term"
)

const usage = "usage: fritter [--socket-dir DIR] [--ended FILE] [--tap UPSTREAM --tap-ca VARIABLE --tap-to SOCKET] -- COMMAND [ARGS...]"

// Exit codes fritter itself produces. Anything else is the child's own, passed through
// unchanged, because a wrapper that rewrote its child's exit code would make every
// script around it wrong `[LAW:no-silent-failure]`.
const (
	failed = 125 // fritter could not do its job; the child may never have started
	misuse = 64
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout))
}

// run is fritter, with the terminal it uses passed in rather than reached for, so the
// whole of it - the socket taken away on the way out, the child's last output written
// before the process ends - can be run under test as it actually runs.
func run(args []string, stdin *os.File, stdout io.Writer) int {
	// [LAW:no-silent-failure] Armed before there is anything to undo, because the window
	// between creating the socket and forwarding signals is one a termination signal can
	// land in: at its default disposition it kills fritter outright, with the socket left
	// for the next caller to dial into nothing and the user's terminal left in raw mode.
	// A signal arriving before the child exists waits in here and reaches it as soon as
	// the forwarding starts.
	killed := make(chan os.Signal, 1)
	signal.Notify(killed, syscall.SIGTERM, syscall.SIGINT, syscall.SIGHUP)
	// Stopped last of all, so a signal arriving during the drain, the terminal being put
	// back or the socket being removed is caught rather than ending fritter halfway
	// through them.
	defer signal.Stop(killed)

	options, err := parse(args)
	if err != nil {
		fmt.Fprintf(os.Stderr, "fritter: %v\n%s\n", err, usage)
		return misuse
	}

	socket, err := listen(options.dir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "fritter: %v\n", err)
		return failed
	}
	defer socket.close()

	env := []string{"FRITTER_SOCKET=" + socket.address}
	if options.tap != nil {
		tap, err := startTap(*options.tap, socket.dir)
		if err != nil {
			fmt.Fprintf(os.Stderr, "fritter: %v\n", err)
			return failed
		}
		defer tap.close()
		env = append(env, tap.env()...)
	}

	wrapped, err := start(options.argv, env)
	if err != nil {
		fmt.Fprintf(os.Stderr, "fritter: %v\n", err)
		return failed
	}
	go wrapped.serve(socket.listener)

	ended, err := wrapped.run(stdin, stdout, killed)
	if err != nil {
		fmt.Fprintf(os.Stderr, "fritter: %v\n", err)
		return failed
	}
	if options.ended != "" {
		// [LAW:no-silent-failure] an exit with the child's code and no FILE would be read
		// as fritter's own, so a FILE not written is fritter's failure, the child's end said.
		if err := writeEnding(options.ended, ended); err != nil {
			fmt.Fprintf(os.Stderr, "fritter: %v; it %s", err, howEnded(ended))
			return failed
		}
	}
	return exitCode(ended)
}

type options struct {
	dir   string
	ended string   // "" when how the child ended is not to be written
	tap   *tapping // nil when the child's traffic is not tapped
	argv  []string
}

// parse splits fritter's own arguments from the command it wraps at the "--" that
// separates them. The separator is required rather than inferred, so a command with a
// flag fritter also has is never mistaken for fritter's own.
func parse(args []string) (options, error) {
	parsed := options{dir: os.TempDir()}
	// [LAW:parse-dont-validate] each flag given once, with a value: a flag left empty or
	// given twice is refused, never taken for one not given or for its last spelling.
	given := map[string]string{}
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--":
			parsed.argv = args[i+1:]
			if len(parsed.argv) == 0 {
				return options{}, fmt.Errorf("no command after --")
			}
			if dir, ok := given["--socket-dir"]; ok {
				parsed.dir = dir
			}
			parsed.ended = given["--ended"]
			tap, err := tapOf(given)
			parsed.tap = tap
			return parsed, err
		case "--socket-dir", "--ended", "--tap", "--tap-ca", "--tap-to":
			flag := args[i]
			if i+1 >= len(args) || args[i+1] == "" {
				return options{}, fmt.Errorf("%s needs a value", flag)
			}
			if _, twice := given[flag]; twice {
				return options{}, fmt.Errorf("%s is given twice", flag)
			}
			given[flag] = args[i+1]
			i++
		default:
			return options{}, fmt.Errorf("unknown argument %q", args[i])
		}
	}
	return options{}, fmt.Errorf("no -- separating fritter's arguments from the command")
}

// tapOf is the tap the flags given ask for, nil where they ask for none.
//
// [LAW:types-are-the-program] a tap is all of its parts or none: a copy with nowhere to
// go, a socket with nothing tapped, or an upstream answered with a certificate the child
// was never given, is refused here and never run.
func tapOf(given map[string]string) (*tapping, error) {
	tap, tapped := given["--tap"]
	trust, trusting := given["--tap-ca"]
	to, copying := given["--tap-to"]
	if tapped != copying || tapped != trusting {
		return nil, fmt.Errorf("--tap, --tap-ca and --tap-to go together")
	}
	if !tapped {
		return nil, nil
	}
	upstream, err := intercept.ParseOrigin(tap)
	if err != nil {
		return nil, fmt.Errorf("--tap: %w", err)
	}
	variable, err := intercept.ParseTrustVariable(trust)
	if err == nil && strings.HasPrefix(trust, "FRITTER_") {
		err = fmt.Errorf("%q is a variable fritter sets itself", trust)
	}
	if err != nil {
		return nil, fmt.Errorf("--tap-ca: %w", err)
	}
	return &tapping{upstream: upstream, trust: variable, to: to}, nil
}

// warn reports something fritter could not do, without stopping what it was doing.
//
// It goes to stderr, which on a session the user wrapped is their own terminal, and on
// hands' brain a file its end reports (src/hands/brain/process.py, `InTmux.err`),
// because a wrapper that failed quietly would leave the caller believing text was typed
// that never was `[LAW:no-silent-failure]`.
func warn(format string, args ...any) {
	// On a terminal, a carriage return as well as a line feed, because it is one fritter
	// put into raw mode, where a bare line feed drops a line without returning to the left
	// margin and every warning after it staircases across the child's interface. A file's
	// lines end in the line feed alone.
	end := "\n"
	if term.IsTerminal(int(os.Stderr.Fd())) {
		end = "\r\n"
	}
	fmt.Fprintf(os.Stderr, "fritter: "+format+end, args...)
}
