"""Song spec: the JSON file describing one song (written by Claude or by hand)."""

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import OUTPUT_DIR

MIN_DURATION, MAX_DURATION = 10, 600


@dataclass
class SongSpec:
    title: str
    caption: str
    lyrics: str = ""
    language: str = "unknown"
    bpm: int | None = None
    keyscale: str = ""
    timesignature: str = ""
    duration: float = 30.0
    instrumental: bool = False
    seed: int | None = None

    @property
    def slug(self) -> str:
        return re.sub(r"[^\w\-]+", "_", self.title).strip("_") or "song"

    @property
    def out_dir(self) -> Path:
        return OUTPUT_DIR / self.slug

    def stem(self, seed: int) -> str:
        return f"{self.slug}_seed{seed}"

    def codes_path(self, seed: int) -> Path:
        return self.out_dir / f"{self.stem(seed)}.codes.txt"

    def audio_path(self, seed: int, fmt: str) -> Path:
        return self.out_dir / f"{self.stem(seed)}.{fmt}"

    def save_copy(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "spec.json").write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


def load_spec(path: str | Path) -> SongSpec:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("title", path.stem)
    known = SongSpec.__dataclass_fields__.keys()
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"{path}: unknown fields {sorted(unknown)}")
    if not data.get("caption"):
        raise ValueError(f"{path}: 'caption' is required")
    if not data.get("instrumental") and not data.get("lyrics"):
        raise ValueError(f"{path}: 'lyrics' is required unless 'instrumental' is true")
    spec = SongSpec(**data)
    spec.timesignature = str(spec.timesignature)
    spec.duration = float(spec.duration)
    if not MIN_DURATION <= spec.duration <= MAX_DURATION:
        raise ValueError(f"{path}: duration must be {MIN_DURATION}-{MAX_DURATION}s, got {spec.duration}")
    return spec


def resolve_seed(spec: SongSpec, override: int | None) -> int:
    """CLI --seed > spec seed > random. Always concrete so file names are reproducible."""
    if override is not None:
        return override
    if spec.seed is not None and spec.seed >= 0:
        return spec.seed
    return random.randint(0, 2**31 - 1)
