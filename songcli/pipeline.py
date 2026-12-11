"""Orchestrates stage 1 (LM codes) -> stage 2 (DiT audio) for one or more songs, strictly sequentially.

All LM work finishes and the LM is freed before the DiT is loaded, so the two never share the GPU.
"""

from pathlib import Path

from .planner import Planner
from .renderer import Renderer
from .spec import SongSpec

Job = tuple[SongSpec, int]  # (spec, resolved seed)


def plan(jobs: list[Job]) -> None:
    """Stage 1 only: write <title>_seed<N>.codes.txt for each job."""
    with Planner() as planner:
        for spec, seed in jobs:
            codes = planner.plan(spec, seed)
            spec.save_copy()
            spec.codes_path(seed).write_text(codes, encoding="utf-8")


def render(jobs: list[Job], fmt: str, use_lm: bool, quantization: str | None = None) -> list[Path]:
    """Stage 2 only: render audio, using saved codes when use_lm is True."""
    codes_by_job: list[str | None] = []
    for spec, seed in jobs:
        if not use_lm:
            codes_by_job.append(None)
            continue
        path = spec.codes_path(seed)
        if not path.exists():
            raise FileNotFoundError(f"No codes for '{spec.title}' seed {seed}: run `plan` first or use --no-lm ({path})")
        codes_by_job.append(path.read_text(encoding="utf-8"))

    outputs = []
    with Renderer(quantization=quantization) as renderer:
        for (spec, seed), codes in zip(jobs, codes_by_job):
            spec.save_copy()
            outputs.append(renderer.render(spec, seed, codes, fmt))
    return outputs


def make(jobs: list[Job], fmt: str, use_lm: bool, quantization: str | None = None) -> list[Path]:
    """Stage 1 (if use_lm) then stage 2."""
    if use_lm:
        plan(jobs)
    return render(jobs, fmt, use_lm, quantization)
