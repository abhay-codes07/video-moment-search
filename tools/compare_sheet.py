"""Before/after sheet: one row per query, baseline frame left, new frame right.

    python tools/compare_sheet.py --videos videos --queries queries.json \
        --before results/baseline_cp1_answers.json --after answers.json \
        --evidence results/cp2_evidence.json --out results/before_after.jpg

The yellow box on the right is the crop that produced the best region score.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.contact_sheet import font  # noqa: E402
from vsearch.video import grab_frame, list_videos  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--evidence", default=None)
    ap.add_argument("--only", default=None, help="comma separated query ids")
    ap.add_argument("--out", default="before_after.jpg")
    ap.add_argument("--width", type=int, default=720)
    a = ap.parse_args()

    paths = {p.stem: p for p in list_videos(a.videos)}
    queries = json.loads(Path(a.queries).read_text(encoding="utf-8"))
    load = lambda p: {x["id"]: x for x in json.loads(Path(p).read_text(encoding="utf-8"))}
    before, after = load(a.before), load(a.after)
    boxes = {x["id"]: x["box"] for x in json.loads(Path(a.evidence).read_text())} if a.evidence else {}
    if a.only:
        keep = set(a.only.split(","))
        queries = [q for q in queries if q["id"] in keep]

    w, h, cap = a.width, a.width * 9 // 16, 60
    sheet = Image.new("RGB", (2 * w, len(queries) * (h + cap)), "white")
    draw = ImageDraw.Draw(sheet)
    f1, f2 = font(20), font(16)
    for r, q in enumerate(queries):
        y = r * (h + cap)
        for c, (name, run) in enumerate((("before", before), ("after", after))):
            ans = run.get(q["id"])
            x = c * w
            if ans and ans.get("status") == "FOUND" and ans.get("video_id") in paths:
                img = grab_frame(paths[ans["video_id"]], float(ans["time_s"])).resize((w, h))
                sheet.paste(img, (x, y))
                if c == 1 and q["id"] in boxes and boxes[q["id"]] != [0.0, 0.0, 1.0, 1.0]:
                    b = boxes[q["id"]]
                    draw.rectangle([x + b[0] * w, y + b[1] * h, x + b[2] * w, y + b[3] * h],
                                   outline=(255, 220, 0), width=3)
                head = f'{q["id"]} {name}: {ans["video_id"]} @ {ans["time_s"]:.2f}s  score={ans["score"]:.3f}'
            else:
                draw.rectangle([x, y, x + w, y + h], fill=(40, 40, 40))
                head = f'{q["id"]} {name}: {ans.get("status") if ans else "no answer"}'
            draw.text((x + 6, y + h + 3), head, fill="black", font=f1)
        draw.text((6, y + h + 30), textwrap.shorten(q["text"], 170), fill=(70, 70, 70), font=f2)
    sheet.save(a.out, quality=85)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
