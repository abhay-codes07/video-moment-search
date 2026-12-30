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
    pi.add_argument("--batch-size", type=int, default=16)
    pi.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")

    ps = sub.add_parser("search", help="answer queries from a saved index")
    ps.add_argument("--index", required=True)
    ps.add_argument("--queries", required=True, help='JSON array of {"id", "text"}')
    ps.add_argument("--out", required=True)
    ps.add_argument("--device", default="auto")
    ps.add_argument("--smooth", type=int, default=1, help="temporal smoothing radius in samples (0 = off)")
    ps.add_argument("--stats", default=None, help="optional path for latency stats JSON")

    args = ap.parse_args()
    if args.cmd == "index":
        from vsearch.index import build_index
        from vsearch.model import DEFAULT_MODEL
        build_index(args.videos, args.out, args.model or DEFAULT_MODEL, args.fps,
                    args.batch_size, args.device)
    else:
        from vsearch.search import run_search
        run_search(args.index, args.queries, args.out, args.device, args.smooth, args.stats)


if __name__ == "__main__":
    main()
