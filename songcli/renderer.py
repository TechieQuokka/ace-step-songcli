"""Stage 2: the XL turbo DiT renders audio from a spec (and optional LM audio codes).

The DiT is loaded once and stays on the GPU; only the small VAE / text encoder are offloaded when idle.
"""

import shutil
import time
from pathlib import Path

from loguru import logger

from .config import DIT_MODEL, INFERENCE_STEPS, REPO, ensure_repo_on_path
from .spec import SongSpec

ensure_repo_on_path()
import torch  # noqa: E402
from acestep.handler import AceStepHandler  # noqa: E402
from acestep.inference import GenerationConfig, GenerationParams, generate_music  # noqa: E402


class Renderer:
    def __init__(self, dit_model: str = DIT_MODEL, quantization: str | None = None):
        self.dit_model = dit_model
        self.quantization = quantization
        self.dit: AceStepHandler | None = None

    def __enter__(self) -> "Renderer":
        t0 = time.time()
        self.dit = AceStepHandler()
        status, ok = self.dit.initialize_service(
            project_root=str(REPO),
            config_path=self.dit_model,
            device="auto",
            use_flash_attention=False,
            compile_model=False,
            offload_to_cpu=True,
            offload_dit_to_cpu=False,
            quantization=self.quantization,
        )
        if not ok:
            raise RuntimeError(f"DiT init failed: {status}")
        logger.info(f"[render] DiT {self.dit_model} loaded in {time.time() - t0:.1f}s")
        return self

    def __exit__(self, *exc) -> None:
        self.dit = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def render(self, spec: SongSpec, seed: int, codes: str | None, fmt: str) -> Path:
        assert self.dit is not None, "use Renderer as a context manager"
        params = GenerationParams(
            task_type="text2music",
            thinking=False,
            use_cot_caption=False,
            use_cot_language=False,
            use_cot_metas=False,
            caption=spec.caption,
            lyrics=spec.lyrics,
            instrumental=spec.instrumental,
            vocal_language=spec.language,
            bpm=spec.bpm,
            keyscale=spec.keyscale,
            timesignature=spec.timesignature,
            duration=spec.duration,
            audio_codes=codes or "",
            inference_steps=INFERENCE_STEPS,
            guidance_scale=1.0,
            seed=seed,
        )
        config = GenerationConfig(batch_size=1, audio_format=fmt, use_random_seed=False, seeds=[seed])

        spec.out_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = spec.out_dir / ".tmp"
        t0 = time.time()
        result = generate_music(self.dit, None, params=params, config=config, save_dir=str(tmp_dir))
        if not result.success or not result.audios:
            raise RuntimeError(f"DiT failed for '{spec.title}': {result.status_message}")

        target = spec.audio_path(seed, fmt)
        shutil.move(result.audios[0]["path"], target)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        logger.info(f"[render] {target.name} in {time.time() - t0:.1f}s ({'with' if codes else 'no'} LM codes)")
        return target
