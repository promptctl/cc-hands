// The phone reads the hub's attention order and host-qualified labels, just as the voice overview does.
import {reading} from "/hands.js";

export function mount(root, _route, signal) {
  function message(text) {
    root.replaceChildren(Object.assign(document.createElement("p"), {textContent: text}));
  }

  function draw(view) {
    const content = document.createDocumentFragment();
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
        item.append(Object.assign(document.createElement("strong"), {textContent: row.label}),
          Object.assign(document.createElement("small"), {textContent: state}));
        list.append(item);
      }
      content.append(list);
    }
    root.replaceChildren(content);
  }

  message("Reading sessions…");
  void reading(signal, "/sessions/list", draw, message);
}
