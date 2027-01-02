// hands-codex-relay is a Codex CLI override when launched by Desktop and
// an observer/client of that relay when run with watch, request, or notify.
package main

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"time"
)

const usage = "usage: hands-codex-relay watch SOCKET [--payload] | request|notify SOCKET to-server|to-desktop METHOD [PARAMS_JSON]"

func main() {
	code, err := entry(os.Args[1:])
	if err != nil {
		fmt.Fprintln(os.Stderr, "hands-codex-relay:", err)
	}
	os.Exit(code)
}

func entry(args []string) (int, error) {
	if len(args) > 0 && slices.Contains([]string{"watch", "request", "notify"}, args[0]) {
		if err := client(args, os.Stdout); err != nil {
			return 1, err
		}
		return 0, nil
	}
	program := os.Getenv("HANDS_CODEX_REAL")
	if !filepath.IsAbs(program) {
		return 2, fmt.Errorf("set HANDS_CODEX_REAL to the absolute Codex executable path\n%s", usage)
	}
	socket := os.Getenv("HANDS_CODEX_SOCKET")
	if !stdioServer(args) || socket == "" {
		return 1, syscall.Exec(program, append([]string{program}, args...), os.Environ())
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	return wrap(ctx, socket, program, args, os.Stdin, os.Stdout, os.Stderr)
}

// Desktop places Codex config options before app-server. Other CLI commands
// and other app-server transports keep their original terminal and streams.
func stdioServer(args []string) bool {
	for len(args) > 0 {
		switch args[0] {
		case "-c", "--config", "--enable", "--disable", "-p", "--profile", "-C", "--cd":
			if len(args) < 2 {
				return false
			}
			args = args[2:]
		case "app-server":
			for i, arg := range args[1:] {
				switch {
				case arg == "--listen":
					return i+2 < len(args) && args[i+2] == "stdio://"
				case strings.HasPrefix(arg, "--listen="):
					return arg == "--listen=stdio://"
				case slices.Contains([]string{"daemon", "proxy", "generate-ts", "generate-json-schema", "help", "--help", "-h"}, arg):
					return false
				}
			}
			return true
		default:
			if !strings.HasPrefix(args[0], "-") || args[0] == "--" {
				return false
			}
			args = args[1:]
		}
	}
	return false
}

func wrap(ctx context.Context, socket, program string, args []string, in io.Reader, out, diagnostics io.Writer) (int, error) {
	listener, activeSocket, err := listenSocket(socket, os.Getpid())
	if err != nil {
		return 1, err
	}
	defer listener.Close()
	if activeSocket != socket {
		fmt.Fprintf(diagnostics, "hands-codex-relay: configured socket is in use; using %s\n", activeSocket)
	}
	if err := os.Chmod(activeSocket, 0600); err != nil {
		return 1, err
	}
	ctx, stop := context.WithCancel(ctx)
	defer stop()
	child := exec.CommandContext(ctx, program, args...)
	child.Stderr = diagnostics
	child.Cancel = func() error { return child.Process.Signal(syscall.SIGTERM) }
	child.WaitDelay = 2 * time.Second
	input, err := child.StdinPipe()
	if err != nil {
		return 1, err
	}
	output, err := child.StdoutPipe()
	if err != nil {
		input.Close()
		return 1, err
	}
	if err := child.Start(); err != nil {
		input.Close()
		output.Close()
		return 1, err
	}
	pump := newRelay(input, out, "hands-relay-"+rand.Text()+"-")
	go func() {
		for {
			conn, err := listener.Accept()
			if err != nil {
				return
			}
			go serve(ctx, pump, conn)
		}
	}()
	go func() {
		defer input.Close()
		if err := pump.copy(toServer, in); err != nil && !errors.Is(err, os.ErrClosed) && !errors.Is(err, syscall.EPIPE) {
			fmt.Fprintln(diagnostics, "hands-codex-relay: Desktop input:", err)
			stop()
		}
	}()
	readErr := pump.copy(toDesktop, output)
	if readErr != nil {
		stop()
	}
	err = child.Wait()
	var exited *exec.ExitError
	switch {
	case readErr != nil:
		return 1, fmt.Errorf("forward server output: %w", readErr)
	case errors.As(err, &exited):
		if status, ok := exited.Sys().(syscall.WaitStatus); ok && status.Signaled() {
			return 128 + int(status.Signal()), nil
		}
		return exited.ExitCode(), nil
	case err != nil:
		return 1, err
	default:
		return 0, nil
	}
}

// [LAW:no-silent-failure] Desktop may start another app-server while a prior relay still owns the configured socket.
// Give the new child its own endpoint so socket contention cannot become an app-server startup failure.
func listenSocket(socket string, pid int) (net.Listener, string, error) {
	listener, err := net.Listen("unix", socket)
	if err == nil || !errors.Is(err, syscall.EADDRINUSE) {
		return listener, socket, err
	}
	activeSocket := fmt.Sprintf("%s.%d", socket, pid)
	listener, err = net.Listen("unix", activeSocket)
	if err == nil || !errors.Is(err, syscall.EADDRINUSE) {
		return listener, activeSocket, err
	}
	activeSocket = fmt.Sprintf("%s.%d.%s", socket, pid, rand.Text()[:8])
	listener, err = net.Listen("unix", activeSocket)
	return listener, activeSocket, err
}

func serve(ctx context.Context, pump *relay, conn net.Conn) {
	defer conn.Close()
	stop := context.AfterFunc(ctx, func() { _ = conn.Close() })
	defer stop()
	// A watch ends with its connection even when Desktop is idle.
	closed := make(chan struct{})
	reader := json.NewDecoder(conn)
	var cmd command
	if err := reader.Decode(&cmd); err != nil {
		return
	}
	go func() {
		_, _ = io.Copy(io.Discard, conn)
		close(closed)
	}()
	write := json.NewEncoder(conn)
	if cmd.Op == "watch" {
		start, updates, unsubscribe := pump.subscribe(cmd.Payload)
		defer unsubscribe()
		for _, event := range start {
			if write.Encode(event) != nil {
				return
			}
		}
		for {
			select {
			case <-ctx.Done():
				return
			case <-closed:
				return
			case event, ok := <-updates:
				if !ok || write.Encode(event) != nil {
					return
				}
			}
		}
	}
	if cmd.Op != "request" && cmd.Op != "notify" {
		_ = write.Encode(map[string]string{"relay_error": usage})
		return
	}
	wait, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	reply, err := pump.inject(wait, cmd)
	if err != nil {
		_ = write.Encode(map[string]string{"relay_error": err.Error()})
		return
	}
	_ = write.Encode(reply)
}

func client(args []string, out io.Writer) error {
	var cmd command
	if len(args) < 2 {
		return errors.New(usage)
	}
	cmd.Op = args[0]
	if cmd.Op == "watch" {
		if len(args) == 3 && args[2] == "--payload" {
			cmd.Payload = true
		} else if len(args) != 2 {
			return errors.New(usage)
		}
	} else {
		if len(args) < 4 || len(args) > 5 {
			return errors.New(usage)
		}
		cmd.Direction, cmd.Method = direction(args[2]), args[3]
		if len(args) == 5 {
			cmd.Params = json.RawMessage(args[4])
			if !json.Valid(cmd.Params) {
				return errors.New("parameters must be valid JSON")
			}
		}
	}
	conn, err := net.Dial("unix", args[1])
	if err != nil {
		return err
	}
	defer conn.Close()
	if cmd.Op != "watch" {
		if err := conn.SetDeadline(time.Now().Add(25 * time.Second)); err != nil {
			return err
		}
	}
	if err := json.NewEncoder(conn).Encode(cmd); err != nil {
		return err
	}
	if cmd.Op == "watch" {
		_, err := io.Copy(out, conn)
		return err
	}
	var reply json.RawMessage
	if err := json.NewDecoder(conn).Decode(&reply); err != nil {
		return err
	}
	if err := json.NewEncoder(out).Encode(reply); err != nil {
		return err
	}
	var result struct {
		RelayError string          `json:"relay_error"`
		Error      json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(reply, &result); err != nil {
		return err
	}
	if result.RelayError != "" {
		return errors.New(result.RelayError)
	}
	if len(result.Error) > 0 && string(result.Error) != "null" {
		return errors.New("injected request returned a JSON-RPC error")
	}
	return nil
}
