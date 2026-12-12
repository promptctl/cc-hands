---
name: start
description: How to start a new Claude Code session for the user. Load it whenever the user asks for a new session - in a project, on another model, or to try something out.
---

# Starting on a named host

When the user names a machine, call `propose_host_start` with that host, the project as given, and any model they named.
The host resolves its own directories. If it needs a full path, ask for that path on the named machine. Hands reads
back the resolved project, host and model. Wait for that caller to say “start it”. Use `session_action_receipt`
when they ask what happened. A missing receipt means a window may already be open. Report that uncertainty.
A joined receipt includes the host and session ID. Use them together for any separately requested follow-up.

# Starting on the local machine

`start_session` starts `claude` in a folder, in a new tmux window, as the user would start it at a terminal, and returns
once the session has joined hands.

- The folder is the project's repository. Find it with the shell, as you find a repository for its backlog, and ask the
  user only when you cannot.
- Give `model` only when the user named a model, as they named it: `opus`, `sonnet`, `haiku`, or a full model id.
  Without it, the session starts on Claude Code's own default.
- It returns the session's id and the tmux pane it runs in. The session is in your session listing from then on, named
  by its project like any other.

A started session has been told nothing. Starting one is not a send: when the user also said what it should do, stage
that for the new session, by its id, as any prompt is staged, and send it when they say to.

When it fails, it says why. When the error names a tmux pane and its server, read that pane before you send it keys,
with `tmux -S <socket> capture-pane -p -t <pane>`. When the error says what Claude Code waits on, tell the user so. When
it says the session is still running, hands does not know what it waits on, so tell them what the pane asks. Either
way, answer it only as they say, in that pane on that server, as you answer any session's dialog from the shell.

Say what you did in a sentence: "Started a session in billing, on Opus."

The user said: "start a session in billing on opus and have it fix the rounding bug"
WRONG: you start it and type "fix the rounding bug" into its pane, or you say "Started, and it's fixing the rounding bug."
RIGHT: you start it, stage "Fix the rounding bug." for the new session, and the readback asks the user to send it.
