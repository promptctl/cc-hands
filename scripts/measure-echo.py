"""Score an echo-cancelling chain on recorded takes by two numbers: hands' words leaked and a person's words lost, with the
canceller's ERLE beside them (tests/echoscore.py has what each counts, and what a take and a chain are).

    uv run scripts/measure-echo.py [CHAIN ...]    # every chain of echoscore.CHAINS if none given

Each take of scripts/record-double-talk.py (tests/fixtures, `echoscore.TAKES`) is run through the chain, and the cleaned
sound is heard by the real streaming pair as one clip, restarted for each take. Nothing here plays or records sound: the
takes are what the desk heard once. `raw`, the microphone with no canceller, is the control: a harness that cannot hear it
leak hears nothing. The numbers are the pair's on this machine's MLX device.
"""

import sys
from pathlib import Path

# Last on the path, so nothing in tests/ stands in for a module of the same name installed.
sys.path.append(str(Path(__file__).resolve().parent.parent / "tests"))
from echoscore import CHAINS, TAKES, fed, recorded, scored, summary
from listening import Tapped, tapped

from hands.voice import mlxthread, streaming


def main(names: list[str]) -> None:
    unknown = [name for name in names if name not in CHAINS]
    if unknown:
        sys.exit(f"no chain {', '.join(unknown)}; the chains are {', '.join(CHAINS)}")
    pair = mlxthread.call(streaming.fetched(streaming.HANGOVER_CHUNKS))
    takes = [recorded(fixture) for fixture in TAKES]
    for name in names or list(CHAINS):
        print(f"chain {name}")
        scores = []
        for take in takes:
            cleaned = CHAINS[name](take)
            with tapped(pair) as tap:
                scores.append(scored(take, cleaned, fed(Tapped(pair, tap), cleaned).words))
            print("  " + summary(scores[-1]), flush=True)
        print(
            f"  {'total':36} leaked {sum(len(each.leaked) for each in scores):2}  lost {sum(len(each.lost) for each in scores):2} of {sum(each.said for each in scores):2}  stray {sum(len(each.stray) for each in scores):2}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
