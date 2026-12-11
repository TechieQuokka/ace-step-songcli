"""Stage 1: the 5Hz LM turns a spec into audio codes (melody/rhythm/lyric placement).

Caption and lyrics are used as given; the LM does not rewrite them.
The LM is loaded on the GPU alone and fully released afterwards so the XL DiT can take the whole GPU.
"""

import time

from loguru import logger

from .config import CHECKPOINTS_DIR, LM_MODEL, ensure_repo_on_path
from .spec import SongSpec

ensure_repo_on_path()
from acestep.inference import GenerationParams  # noqa: E402
from acestep.llm_inference import LLMHandler  # noqa: E402

_LM_DEFAULTS = GenerationParams()


class Planner:
    def __init__(self, lm_model: str = LM_MODEL):
        self.lm_model = lm_model
        self.lm: LLMHandler | None = None

    def __enter__(self) -> "Planner":
        t0 = time.time()
        self.lm = LLMHandler()
        status, ok = self.lm.initialize(
            checkpoint_dir=str(CHECKPOINTS_DIR),
            lm_model_path=self.lm_model,
            backend="pt",
            device="auto",
            offload_to_cpu=False,
        )
        if not ok:
            raise RuntimeError(f"LM init failed: {status}")
        logger.info(f"[plan] LM {self.lm_model} loaded in {time.time() - t0:.1f}s")
        return self

    def __exit__(self, *exc) -> None:
        if self.lm is not None:
            self.lm.unload()
            self.lm = None
            logger.info("[plan] LM unloaded")

    def plan(self, spec: SongSpec, seed: int) -> str:
        assert self.lm is not None, "use Planner as a context manager"
        metadata = {"duration": int(spec.duration)}
        if spec.bpm:
            metadata["bpm"] = int(spec.bpm)
        if spec.keyscale:
            metadata["keyscale"] = spec.keyscale
        if spec.timesignature:
            metadata["timesignature"] = spec.timesignature

        t0 = time.time()
        result = self.lm.generate_with_stop_condition(
            caption=spec.caption,
            lyrics="[Instrumental]" if spec.instrumental else spec.lyrics,
            infer_type="llm_dit",
            temperature=_LM_DEFAULTS.lm_temperature,
            cfg_scale=_LM_DEFAULTS.lm_cfg_scale,
            negative_prompt=_LM_DEFAULTS.lm_negative_prompt,
            top_k=_LM_DEFAULTS.lm_top_k or None,
            top_p=_LM_DEFAULTS.lm_top_p if _LM_DEFAULTS.lm_top_p < 1.0 else None,
            target_duration=spec.duration,
            user_metadata=metadata,
            use_cot_metas=False,
            use_cot_caption=False,
            use_cot_language=False,
            use_constrained_decoding=_LM_DEFAULTS.use_constrained_decoding,
            batch_size=1,
            seeds=[seed],
        )
        if not result.get("success", False):
            raise RuntimeError(f"LM failed for '{spec.title}': {result.get('error')}")
        codes = result.get("audio_codes", "")
        if not codes:
            raise RuntimeError(f"LM returned no audio codes for '{spec.title}'")
        logger.info(f"[plan] {spec.stem(seed)}: codes in {time.time() - t0:.1f}s")
        return codes
