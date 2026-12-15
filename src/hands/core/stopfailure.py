"""What Claude Code's StopFailure hook says failed a turn, as a value: parsed by the brain's process, a fact of the
model's that the system channel says (`hands.sessions.model_facts`). [LAW:one-way-deps] here in core, which loads no
Pipecat, so the commands that load the brain's process answer without it."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StopFailed:
    """What Claude Code's StopFailure hook says failed a turn: the kind of error, and the error text it showed. Its
    contract always sends the kind and may not show text; either missing is None, since the hook is never refused over
    what only narrates its turn. Where the wire named no cause, a turn that failed in Claude Code before the API
    answered it, as an expired login does, this is the only account of why."""

    kind: str | None
    message: str | None

    def diagnostic(self) -> "StopFailed":
        """The category can travel to the speaker and audit log. Provider text can identify an account."""
        if isinstance(expired(self), LoginExpired):
            return StopFailed("authentication_failed", None)
        match self.kind:
            case (
                "oauth_org_not_allowed"
                | "account_on_hold"
                | "billing_error"
                | "rate_limit"
                | "invalid_request"
                | "model_not_found"
                | "server_error"
                | None
            ):
                return StopFailed(self.kind, None)
            case _:
                return StopFailed("unknown", None)

    def __str__(self) -> str:
        match (self.kind, self.message):
            case (str() as kind, str() as message):
                return f"{kind}: {message}"
            case (str() as kind, None):
                return kind
            case (None, str() as message):
                return message
            case (None, None):
                return "no error named"


# The expired login said once, in hands' words, and hands' fix for it: what the voice, the heartbeat and `hands check`
# all say of it. Claude Code's own text names its /login, which is not how hands' brain logs in.
LOGIN_EXPIRY = "the brain's login has expired, so every turn fails"
LOGIN_RENEWAL = "`hands login`, then `hands restart`"
# [LAW:one-source-of-truth] the two said as one, where the voice and the heartbeat say them; `hands check` gives each
# its own place in a finding.
LOGIN_EXPIRED_SAID = f"{LOGIN_EXPIRY}: {LOGIN_RENEWAL}"


@dataclass(frozen=True)
class LoginExpired:
    """A turn the brain's Claude Code failed because its login expired, as its StopFailure said (`expired`)."""

    stop: StopFailed

    def diagnostic(self) -> "LoginExpired":
        return LoginExpired(self.stop.diagnostic())

    def __str__(self) -> str:
        return "login expired"


def expired(stop: StopFailed) -> StopFailed | LoginExpired:
    """The final StopFailure can require a new login even without narration. Claude Code 2.1.308 also
    reports an expired login without a refresh token as invalid_request, identified by its opening words.

    [LAW:single-enforcer] Startup and the running brain act on this terminal result after Claude's retries."""
    match stop:
        case StopFailed(kind="authentication_failed"):
            return LoginExpired(stop)
        case StopFailed(message=str() as message) if message.startswith("Login expired"):
            return LoginExpired(stop)
        case _:
            return stop
