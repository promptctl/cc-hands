# A hosted subscription of hands

The subscription considered here supplies software that users run themselves. Each user operates their own hub.
What is left to sell is hands itself: a monthly fee for the software and its updates.
Each user pays Anthropic directly for the Claude usage hands drives, through their own
Claude plan or API key. hands as built does not yet meet Anthropic's terms for a
product that runs Claude Code, and three parts of it have to change or be cleared with
Anthropic before it charges money. This settles hands-monetization-76j.twv.

## Where hands runs

Today, one Mac can do all three jobs. The desk client takes the global talk key and uses the local microphone and
speaker. The session host observes the Claude Code sessions running there. The hub runs the brain. The same
`hands run` process can serve a browser voice client and receive reports from another enrolled Mac while the person
at the desk uses Hands. The desk and browser share one voice conversation. A session report has no effect on who is
speaking. On the other Mac, `hands host` reports local sessions to the hub. [Current setup](../../README.md#sessions-on-another-mac)

The devices epic (`promptctl-devices-so9`) also calls for a hub on a machine the user operates in their homelab.
In that design the session host stays with its sessions, and the voice client stays with the person. A Mac can run
both the reporting agent and a native client with a global talk key while the brain runs in the homelab. Capable
clients transcribe and synthesize speech locally. A thin client can ask the hub for the speech capability it lacks.
The headless hub and native Mac client are planned deployments.

A vendor-operated service would add an infrastructure cost. Sending microphone audio to the vendor for speech
processing would also add a network round trip and take audio outside the user's machines. The subscription
proposal leaves those services with the user.

## Why the subscription cannot carry Claude usage

Anthropic's terms for products that run Claude Code
([legal and compliance](https://code.claude.com/docs/en/legal-and-compliance)) rule out
the other half of the idea. Such a product "may not pay for, resell, or intermediate
Claude usage on their end users' behalf": each user authenticates with their own API
key or their own Claude plan, and is billed for it directly. So a fee that bundles
model usage, or a hands-run key that users draw on, is not allowed, whether for the
sessions hands drives, the intermediary model, or the brain.

The same page sets the conditions a paid hands has to meet:

- It agrees to Anthropic's [Commercial Terms](https://www.anthropic.com/legal/commercial-terms).
- It runs the Claude Code binary as published, and does not "remove, disable, or
  restrict any authentication method built into it."
- It does not "collect, store, or intermediate Claude.ai credentials or session
  tokens," and does not "route requests through Free, Pro, or Max plan credentials on
  behalf of their users."
- Its name and logo do not use "Claude Code" or "Anthropic." The product is named
  hands, but its repository is named cc-hands.

## What has to change before hands charges money

hands meets the first two conditions only in part. fritter wraps Claude Code in a
pseudo-terminal and leaves the binary unchanged, and the brain signs in through Claude
Code's own flow (`hands login`), on any login Claude Code takes from Anthropic: a Claude
plan, an Anthropic Console key (`hands login --console`), or a token. Only a provider
other than Anthropic's API is refused, because hands' proxy forwards to that API alone
(`logged_in`, `src/hands/brain/process.py`). One thing does not fit as built: the
brain's proxy edits plan-billed requests. hands' own proxy is the brain's HTTPS proxy
and ends its TLS to Anthropic with a certificate authority made on the user's machine
(`environment`, `src/hands/brain/process.py`; `src/hands/sessions/authority.py`), and a
brain logged in on a Claude plan has its requests billed to that plan. The proxy
rewrites request bodies, answers some requests itself with a reply written as the
model's (`src/hands/sessions/proxy.py`), and turns some API refusals into its own final
502. That is hands sitting between a subscription and its requests, which is closest to
what the terms forbid.

The sessions the user works in are not behind anything of hands': fritter only types
into them, and each reaches Anthropic's API directly.

A brain on a Console key is behind the proxy on the user's own API account, not on a
plan. Whether the proxy may keep editing a brain on a plan needs written confirmation
from Anthropic sales, which the terms name as the contact for questions about
authentication. [terms-question.md](terms-question.md) is that question.

## What the subscription sells

What users would pay for is not having to do what the README now asks: nine install
steps, several of them in the terminal, plus updates done by hand. A subscription pays
for a signed macOS app that installs those pieces and keeps them current, plus
support.

Under this proposal the vendor pays for neither per-user hosting nor model usage,
so the fee does not need a usage component. A flat monthly price is enough. Users still
pay Anthropic separately, and that cost decides whether hands is worth buying. It has
two parts. The brain and the sessions hands drives run on the user's Claude plan, which
is flat-rate, so what they cost is the share of the plan's usage limits a day of hands
spends. The intermediary is the brain, on a plan or an Anthropic Console login; hands has
no keyed backend since hands-raw-api-swd. [cost-per-hour.md](cost-per-hour.md) measures both parts.
