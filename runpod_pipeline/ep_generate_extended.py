#!/usr/bin/env python3
"""Run the original generate_dataset_multi_spk.py main() with extra emotions.

  python ep_generate_extended.py --extra-emotions surprise,disgust -- \
      --samples-per-mapping 1 --curr-emotions surprise --res-emotions happy,disgust \
      --out-dir /tmp/smoke

Everything after ``--`` goes to the original argument parser unchanged; the
original CLI rejects labels outside happy/sad/angry/neutral, so this wrapper
registers the extra classes first (see ep_emotions.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> None:
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit(__doc__)
    cut = argv.index("--")
    own, rest = argv[:cut], argv[cut + 1:]
    extra: list[str] = []
    overrides: dict = {}
    i = 0
    while i < len(own):
        if own[i] == "--extra-emotions":
            extra = [e for e in own[i + 1].split(",") if e]
            i += 2
        elif own[i] == "--tts-prefix-overrides":
            overrides = json.loads(own[i + 1])
            i += 2
        else:
            raise SystemExit(f"unknown option {own[i]}")

    import generate_dataset_multi_spk as gds
    import ep_emotions

    if extra:
        ep_emotions.install(gds, extra, tts_prefix_overrides=overrides or None)
    sys.argv = [str(Path(gds.__file__))] + rest
    gds.main()


if __name__ == "__main__":
    main()
