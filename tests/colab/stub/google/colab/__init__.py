"""Stand-in for Google Colab's google.colab package, for running the notebook outside Colab in tests.

State lives in the folder named by SIM_COLAB_STATE: secrets.json ({"name": "value"}), denied.json (names the
notebook may not read), and a calls.jsonl log of every auth, download, mount and iframe call.
"""

import json
import os
from pathlib import Path


def _state() -> Path:
    return Path(os.environ["SIM_COLAB_STATE"])


def _log(kind: str, **fields) -> None:
    with (_state() / "calls.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"call": kind, **fields}) + "\n")
