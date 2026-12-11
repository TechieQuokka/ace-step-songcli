"""Paths and defaults for the songcli prototype."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "ACE-Step-1.5"
SONGS_DIR = ROOT / "songs"
OUTPUT_DIR = ROOT / "outputs"

CHECKPOINTS_DIR = Path(
    os.environ.setdefault("ACESTEP_CHECKPOINTS_DIR", str(Path.home() / ".cache" / "ace-step" / "checkpoints"))
)

DIT_MODEL = "acestep-v15-xl-turbo"
LM_MODEL = "acestep-5Hz-lm-1.7B"

INFERENCE_STEPS = 8  # turbo default
AUDIO_FORMATS = ("mp3", "wav", "flac")


def ensure_repo_on_path() -> None:
    """Make the vendored ACE-Step repo importable (it is not pip-installed as a dependency of ours)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
