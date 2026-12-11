"""songcli — prototype CLI for ACE-Step 1.5 (XL turbo + 5Hz LM 1.7B).

  python -m songcli make   songs/a.json [songs/b.json ...]   # LM codes -> audio
  python -m songcli plan   songs/a.json                      # LM codes only (saved to outputs/)
  python -m songcli render songs/a.json                      # audio from saved codes

Common options: --seed N, --format mp3|wav|flac, --no-lm (make/render), --quant int8_weight_only, -v
"""

import argparse
import sys
import time

from loguru import logger

from .config import AUDIO_FORMATS


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="songcli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("specs", nargs="+", help="song spec JSON files")
    common.add_argument("--seed", type=int, default=None, help="override the seed for every spec")
    common.add_argument("-v", "--verbose", action="store_true", help="show ACE-Step internal logs")

    audio = argparse.ArgumentParser(add_help=False)
    audio.add_argument("--format", default="mp3", choices=AUDIO_FORMATS)
    audio.add_argument("--no-lm", action="store_true", help="skip LM audio codes (DiT only, faster, usually worse)")
    audio.add_argument("--quant", default=None, help="DiT quantization, e.g. int8_weight_only (for long songs / OOM)")

    sub.add_parser("make", parents=[common, audio], help="plan + render")
    sub.add_parser("plan", parents=[common], help="LM audio codes only")
    sub.add_parser("render", parents=[common, audio], help="render from saved codes")
    return parser.parse_args(argv)


def _setup_logging(verbose: bool) -> None:
    logger.remove()
    if verbose:
        logger.add(sys.stderr, level="INFO")
    else:
        # Our own stage messages only; ACE-Step internals are very chatty.
        logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> {message}",
                   filter=lambda r: r["name"].startswith("songcli"))
        logger.add(sys.stderr, level="ERROR")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _setup_logging(args.verbose)

    from . import pipeline  # heavy imports (torch, acestep) after arg parsing
    from .spec import load_spec, resolve_seed

    try:
        specs = [load_spec(p) for p in args.specs]
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    jobs = [(spec, resolve_seed(spec, args.seed)) for spec in specs]

    t0 = time.time()
    if args.command == "plan":
        pipeline.plan(jobs)
        for spec, seed in jobs:
            print(spec.codes_path(seed))
    else:
        run = pipeline.make if args.command == "make" else pipeline.render
        for path in run(jobs, args.format, use_lm=not args.no_lm, quantization=args.quant):
            print(path)
    logger.info(f"done: {len(jobs)} song(s) in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
