// The phone reads the hub's attention order and host-qualified labels, just as the voice overview does.
import {openedSession} from "/call.js";
import {asked, reading, unanswered} from "/hands.js";

export function mount(root, _route, signal) {
  let selected;
  let active;
  const detail = document.createElement("p");
  detail.setAttribute("aria-live", "polite");

  async function show(row) {
    active?.abort();
    const request = active = new AbortController();
    selected = row;
    detail.textContent = "Reading " + row.label + "…";
    const query = new URLSearchParams(row.ref);
    const outcome = await asked(AbortSignal.any([signal, request.signal]), "GET", "/sessions/detail?" + query);
    if (request.signal.aborted || signal.aborted) return;
    if (outcome.kind !== "answered") {
      detail.textContent = unanswered(outcome);
      return;
    }
    const answer = outcome.body;
    const last = answer.stale ? ` Last seen ${answer.state} on ${row.ref.host} at ${new Date(answer.observed_at).toLocaleString()}.` : "";
    detail.textContent = row.label + ": " + answer.text + last;
  }

  function message(text) {
    root.replaceChildren(Object.assign(document.createElement("p"), {textContent: text}));
  }

  function draw(view) {
    const content = document.createDocumentFragment();
    const current = selected && view.sessions.find(row => row.ref.host === selected.ref.host && row.ref.session_id === selected.ref.session_id);
    if (current && (selected.membership !== current.membership || selected.stale !== current.stale || selected.observed_at !== current.observed_at || selected.state !== current.state)) {
      void show(current);
    } else if (selected && !current) {
      active?.abort();
      selected = undefined;
      detail.textContent = "";
    }
    for (const host of view.offline) {
      const when = host.last_heard ? `last heard ${new Date(host.last_heard).toLocaleString()}` : "no report received";
      content.append(Object.assign(document.createElement("p"), {textContent: `${host.host} is offline (${when}).`}));
    }
    if (view.sessions.length === 0) {
      content.append(Object.assign(document.createElement("p"), {id: "sessions-note", textContent: "No sessions reported."}));
    } else {
      const list = Object.assign(document.createElement("ul"), {className: "session-list", ariaLabel: "Sessions"});
      for (const row of view.sessions) {
        const item = document.createElement("li");
        const state = row.stale ? `Last seen ${row.state} on ${row.ref.host} · ${new Date(row.observed_at).toLocaleString()}` : row.state;
        const open = Object.assign(document.createElement("button"), {type: "button", textContent: row.label});
        open.addEventListener("click", event => {
          if (event.isTrusted) openedSession(row);
          void show(row);
        });
        item.append(open,
          Object.assign(document.createElement("small"), {textContent: state}));
        list.append(item);
      }
      content.append(list);
    }
    root.replaceChildren(content, detail);
  }

  message("Reading sessions…");
  void reading(signal, "/sessions/list", draw, message);
}
