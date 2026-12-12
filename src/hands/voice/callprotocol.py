"""Values shared by the hub and its Python talk clients on the ordered call channel."""

import json
from typing import Literal

# Opus frames last 20 milliseconds.
FRAME_SECS = 0.02
# A private readback can carry up to a minute of mono, 24 kHz signed 16-bit audio.
MAX_READBACK_BYTES = 60 * 24_000 * 2
Claim = Literal["take", "resume"]


def silence_message(samples: int) -> str:
    return json.dumps({"kind": "silence", "samples": samples})
