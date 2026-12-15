"""How the voice reaches its model, as a value: what it needs, and nothing that loads Pipecat to say so."""

from dataclasses import dataclass, field
from pathlib import Path

from hands.core.session import Runnable
from hands.voice.offeredmodels import OfferedModel


@dataclass(frozen=True)
class Account:
    """What the brain's requests are billed to: its login, as Claude Code's `auth status` says it."""

    # Claude Code's authMethod: "claude.ai" for a Claude plan, "api_key" for an Anthropic Console key, "oauth_token" for
    # a token, or another it adds.
    method: str
    # A new key source or organization can change the payer without changing the email.
    # Keep the reported identity in memory for consent and out of diagnostic representations.
    email: str | None = field(repr=False)
    key_source: str | None = field(default=None, repr=False)
    organization_id: str | None = field(default=None, repr=False)
    organization: str | None = field(default=None, repr=False)

    @property
    def billing(self) -> str:
        """The only account fact that goes into a diagnostic."""
        return self.method if self.method in {"api_key", "claude.ai", "oauth_token"} else "other"

    def __str__(self) -> str:
        return f"{self.email or self.key_source or 'a token'} ({self.method})"


@dataclass(frozen=True)
class ClaudeCodeBackend:
    """Claude through a slim Claude Code of hands' own, on whatever login `config_dir` holds (hands.brain)."""

    # No URL of its own: its requests go through hands' proxy, whose address is known only once the run has it listening.
    model: OfferedModel
    config_dir: Path
    # The account its login held when the run started.
    account: Account
    # [LAW:parse-dont-validate] what the start's preflight read it is run with: the launch never reads its files again.
    brain: Runnable
