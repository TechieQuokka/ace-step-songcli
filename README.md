# songcli — ACE-Step 1.5 XL song generation prototype

A small command-line prototype that generates full songs (vocals + instruments) locally with
[ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) **XL turbo** on a single **12 GB GPU** (RTX 3060).

> **Non-commercial use only.** Code: PolyForm Noncommercial 1.0.0. Songs, lyrics and audio: CC BY-NC 4.0. See [License](#license).

## How it works

```
 you: "a summery American pop anthem"
   │
   ▼
 song spec (songs/*.json)      ← caption, lyrics, BPM, key, duration (written by hand or by an assistant in chat)
   │
   ▼  stage 1 · plan
 5Hz LM 1.7B → audio codes     ← melody / rhythm / lyric placement; LM is then fully unloaded
   │
   ▼  stage 2 · render
 XL turbo DiT (4B) → audio     ← loaded once, stays on the GPU
   │
   ▼
 outputs/<title>/<title>_seed<N>.mp3
```

The LM and the 4B DiT never share the GPU. ACE-Step's built-in CPU offload works too, but it moves the 9 GB DiT
between CPU and GPU several times per song. Running the two stages one after the other avoids that:

| 30 s song, RTX 3060 12 GB | built-in offload | songcli (sequential) |
|---|---|---|
| Generation time | 43.0 s | **10.7 s** (LM 3.9 s + DiT 6.8 s) |
| Peak RAM | 19.0 GB | **12.3 GB** |
| Peak VRAM | 10.5 GB | 11.3 GB |

A 120 s song takes about 31 s (LM 16 s + DiT 15 s), with a peak of 11.3 GB VRAM and no quantization.
Model loading adds about 20–40 s per run. That cost is paid once per run, however many songs you pass.

### Findings

- **Use the LM even if you write the lyrics yourself.** It does not rewrite your lyrics (`use_cot_*` is off).
  It only produces the audio codes that place the lyrics on the beat. Vocals were clearer with it than with the DiT alone.
- **English vocals are much clearer than Korean.** Korean is supported (`"language": "ko"`), but syllables
  tend to blur.
- **The XL weights ship as fp32 (~20 GB).** The model runs in bf16 anyway, so converting the shards to bf16 once
  halves the disk size to 9.3 GB with identical output.

## Requirements

- NVIDIA GPU with ≥ 12 GB VRAM (Ampere or newer for bf16), ~24 GB RAM
- Python 3.11–3.12 (conda used here)
- ~30 GB of disk space for the model download (~19 GB after the bf16 conversion)

## Setup

```bash
# 1. Upstream ACE-Step (not included in this repo)
gh repo clone ace-step/ACE-Step-1.5 ACE-Step-1.5

# 2. Environment
conda create -n ace-step python=3.12 -y
conda activate ace-step
grep -v '^flash-attn' ACE-Step-1.5/requirements.txt > /tmp/req.txt   # flash-attn source build not needed
pip install -r /tmp/req.txt "setuptools<72" typer-slim pytorch-wavelets pywavelets diskcache
pip install ./ACE-Step-1.5/acestep/third_parts/nano-vllm --no-deps
pip install -e ./ACE-Step-1.5 --no-deps

# 3. Models (main bundle: VAE + text encoder + LM 1.7B, plus XL turbo)
export ACESTEP_CHECKPOINTS_DIR=~/.cache/ace-step/checkpoints
cd ACE-Step-1.5 && python -m acestep.model_downloader --model acestep-v15-xl-turbo --dir "$ACESTEP_CHECKPOINTS_DIR" && cd ..
```

`songcli` uses `~/.cache/ace-step/checkpoints` unless `ACESTEP_CHECKPOINTS_DIR` is set.

## Usage

```bash
python -m songcli make   songs/neon_summer.json            # plan + render
python -m songcli make   songs/a.json songs/b.json         # several songs, models loaded once
python -m songcli plan   songs/a.json                      # LM audio codes only (saved as .codes.txt)
python -m songcli render songs/a.json --format flac        # re-render from saved codes, no LM
```

| Option | Meaning |
|---|---|
| `--seed N` | Override the seed (spec `seed` is used otherwise, random if neither is set) |
| `--format mp3\|wav\|flac` | Output format (default `mp3`) |
| `--no-lm` | DiT only: faster, usually worse vocals |
| `--quant int8_weight_only` | Quantize the DiT, for long songs or OOM |
| `-v` | Show ACE-Step internal logs |

### Song spec

```json
{
  "title": "neon_summer",
  "caption": "A polished, radio-ready American pop anthem ... female lead vocal ... 80s-inspired synths ...",
  "lyrics": "[Verse 1]\nCity lights are melting into gold\n...\n\n[Chorus]\nWe're running on neon, burning so bright\n...",
  "language": "en",
  "bpm": 120,
  "keyscale": "A major",
  "timesignature": "4",
  "duration": 120,
  "seed": 7
}
```

`caption` is required, and so is `lyrics` unless `"instrumental": true`. `duration` must be 10–600 s.
Use section tags such as `[Verse]`, `[Pre-Chorus]`, `[Chorus]`, `[Bridge]` and `[Outro]` in the lyrics.

## Generated songs

All songs were generated with XL turbo + LM 1.7B. The lyrics are original.

| Song | Spec | Audio | Notes |
|---|---|---|---|
| **Neon Summer** — American pop, 120 s | [spec](songs/neon_summer.json) | [mp3](outputs/neon_summer/neon_summer_seed7.mp3) | English, 120 BPM, A major, seed 7 |
| **test_pop** — Korean pop, 30 s | [spec](songs/test_pop.json) | [mp3](outputs/test_pop/test_pop_seed42.mp3) · [flac](outputs/test_pop/test_pop_seed42.flac) | Korean, 118 BPM, C major, seed 42; the flac is a re-render from the saved codes |

Each output folder also holds the `.codes.txt` (LM audio codes) and a copy of the spec used.

## Project layout

```
songcli/
├── __main__.py   CLI (make / plan / render)
├── config.py     paths, model names, defaults
├── spec.py       song spec loading + validation, output naming
├── planner.py    stage 1: LM → audio codes, then unload
├── renderer.py   stage 2: XL DiT → audio
└── pipeline.py   sequential orchestration for one or many songs
songs/            song specs
outputs/          generated audio, codes, spec copies
```

## Known issues

- The `torchcodec` wheel resolved from the CUDA 13.0 index does not match torch `2.10.0+cu128`. Saving audio works,
  but loading audio does not (`libnvrtc.so.13` missing). Cover, repaint and reference-audio tasks need a matching torchcodec.
- `flash-attn` is not installed, so the LM runs on the PyTorch (`pt`) backend.
- The pip install is not lock-pinned. Upstream recommends `uv sync`.

## License

- **Code** (`songcli/`): [PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use is not permitted.
- **Songs, lyrics, specs and generated audio** (`songs/`, `outputs/`): [CC BY-NC 4.0](LICENSE-CONTENT). Commercial use is not permitted.
- **ACE-Step 1.5** is a separate project under its own license (MIT for code) and is not redistributed here.
  Check the model's terms before any use of its output.

Generated audio may unintentionally resemble existing works. This is an experimental prototype provided as is.

## Acknowledgements

[ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) by ACE Studio and StepFun.
