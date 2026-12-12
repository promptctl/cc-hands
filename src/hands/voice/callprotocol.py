"""Values shared by the hub and its Python talk clients on the ordered call channel."""

import json
from typing import Literal

# Opus frames last 20 milliseconds.
FRAME_SECS = 0.02
Claim = Literal["take", "resume"]


def silence_message(samples: int) -> str:
    return json.dumps({"kind": "silence", "samples": samples})
