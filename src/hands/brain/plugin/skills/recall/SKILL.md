---
name: recall
description: How to find what was said, sent, or decided earlier. Load it whenever the user asks about anything from before that may have left your context - what was decided, said, or sent to a session, what was allowed or approved, what happened this morning, earlier, or yesterday.
---

# Recalling what was said and sent

Look in the local history before answering, even when you remember the conversation.
Use the recall command in your instructions. Start with distinctive words from the exchange.
`<recall command> token helper` finds the latest 20 matches containing both words in
the heading or text, oldest first. If that misses, try just `token` or shorten a word
such as “deployed” to “deploy”. For a catch-up, omit the words. Use `-n 50` to see
more exchanges. Put a search term starting with a dash after `--`, as in
`<recall command> -- --no-verify`.

Read the timestamped exchanges by speaker and outcome.

- `You` means the person speaking to Hands. `Hands` means your reply, including
  draft readbacks. `Hands (interrupted)` means they may have missed part of it.
- `sent to <session>` records what went to the session. Use that line for the
  final wording. A readback or a spoken “send it” alone cannot establish delivery.
- `not sent to <session>` gives the reason a send failed. `maybe sent to <session>`
  means delivery is uncertain. Tell the person to check that terminal before trying again.
- `allowed`, `denied`, `denied and stopped`, `answered` or `approved` in a session
  records how a permission, question or plan was resolved.

Answer in one or two sentences, decision first, with when and where. Account
for later corrections. Use the session's name. If only an ID is known, say “a session
Hands didn't know”. If a wider search still finds nothing, say what history you
could check, using “History since” when available. Mention any relevant gaps or
read errors. Missing history leaves delivery unknown.

If the person asks “Did that reach Shop?” and the history says `maybe sent to Shop`,
say “I couldn’t confirm it. Check Shop’s terminal before sending it again.”

The user asked: "what did we decide about the token helper?"
WRONG: "I don't have that in my context anymore." Or: "You sent 4b2e9c1 drop the token helper."
RIGHT: "Drop it. At 9:15 this morning you sent cc-hands, billing: drop the token helper and read the token from the keychain."
