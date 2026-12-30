"""Natural-language search over a folder of videos.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="embed sampled frames and save the index")
    pi.add_argument("--videos", required=True, help="folder of video files named <video_id>.mp4")
    pi.add_argument("--out", required=True, help="index output folder")
    pi.add_argument("--model", default=None, help="Hugging Face checkpoint id")
    pi.add_argument("--fps", type=float, default=2.0, help="frames sampled per second")
    pi.add_argument("--batch-size", type=int, default=32)
    pi.add_argument("--tiles", default=None,
                    help='optional tile grids as COLSxROWS, comma separated, e.g. "3x2" (default: none)')
    pi.add_argument("--crops", default="auto", choices=["auto", "full", "light", "none"],
                    help="motion-crop budget per frame: full = 4 blobs x 2 zooms, light = 2 blobs x 1 zoom; "
                         "auto = full on GPU, light on CPU")
    pi.add_argument("--no-motion", action="store_true",
                    help="skip motion-guided subject crops (Checkpoint 1 behaviour)")
    pi.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")

    ps = sub.add_parser("search", help="answer queries from a saved index")
    ps.add_argument("--index", required=True)
    ps.add_argument("--queries", required=True, help='JSON array of {"id", "text"}')
    ps.add_argument("--out", required=True)
    ps.add_argument("--device", default="auto")
    ps.add_argument("--smooth", type=int, default=None, help="temporal smoothing radius in samples (0 = off)")
    ps.add_argument("--stats", default=None, help="optional path for latency stats JSON")
    ps.add_argument("--region-weight", type=float, default=None,
                    help="weight of the best crop vs the full frame (0 = full frame only)")
    ps.add_argument("--evidence", default=None,
                    help="optional path for per-query evidence (candidate, crop box, phrase scores, decision)")
    ps.add_argument("--no-reject", action="store_true", help="always answer FOUND (Checkpoint 2 behaviour)")
    ps.add_argument("--no-order", action="store_true",
                    help="ignore the context of after/before queries (Checkpoint 3 behaviour)")
    ps.add_argument("--no-text-batching", action="store_true",
                    help="encode each text separately (the pre-Checkpoint-4 code path, kept for benchmarking)")
    ps.add_argument("--min-phrase", type=float, default=None, help="reject if the weakest phrase scores below this")
    ps.add_argument("--colour-margin", type=float, default=None,
                    help="reject if another colour beats the stated one by more than this (negative number)")

    args = ap.parse_args()
    if args.cmd == "index":
        from vsearch.index import DEFAULT_TILES, build_index
        from vsearch.model import DEFAULT_MODEL
        build_index(args.videos, args.out, args.model or DEFAULT_MODEL, args.fps,
                    args.batch_size, args.device, args.tiles or DEFAULT_TILES, not args.no_motion,
                    args.crops)
    else:
        from vsearch.search import DEFAULT_REGION_WEIGHT, DEFAULT_SMOOTH, run_search
        from vsearch.verify import DEFAULT_COLOUR_MARGIN, DEFAULT_MIN_PHRASE
        run_search(args.index, args.queries, args.out, args.device,
                   DEFAULT_SMOOTH if args.smooth is None else args.smooth, args.stats,
                   DEFAULT_REGION_WEIGHT if args.region_weight is None else args.region_weight,
                   args.evidence, not args.no_reject,
                   DEFAULT_MIN_PHRASE if args.min_phrase is None else args.min_phrase,
                   DEFAULT_COLOUR_MARGIN if args.colour_margin is None else args.colour_margin,
                   not args.no_order, not args.no_text_batching)


if __name__ == "__main__":
    main()
