"""Render the best frame per query into one contact sheet.

    python tools/contact_sheet.py --videos videos --queries queries.json \
        --answers answers.json --out contact_sheet.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.video import grab_frame, list_videos  # noqa: E402


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", default="contact_sheet.jpg")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--width", type=int, default=800)
    a = ap.parse_args()

    paths = {p.stem: p for p in list_videos(a.videos)}
    text = {q["id"]: q["text"] for q in json.loads(Path(a.queries).read_text(encoding="utf-8"))}
    answers = json.loads(Path(a.answers).read_text(encoding="utf-8"))

    w, h, cap = a.width, a.width * 9 // 16, 78
    rows = (len(answers) + a.cols - 1) // a.cols
    sheet = Image.new("RGB", (a.cols * w, rows * (h + cap)), "white")
    draw = ImageDraw.Draw(sheet)
    f1, f2 = font(22), font(18)
    for i, ans in enumerate(answers):
        x, y = (i % a.cols) * w, (i // a.cols) * (h + cap)
        if ans.get("status") == "FOUND" and ans.get("video_id") in paths:
            img = grab_frame(paths[ans["video_id"]], float(ans["time_s"])).resize((w, h))
            sheet.paste(img, (x, y))
            head = f'{ans["id"]}  {ans["video_id"]} @ {ans["time_s"]:.2f}s  score={ans["score"]:.3f}'
        else:
            draw.rectangle([x, y, x + w, y + h], fill=(40, 40, 40))
            head = f'{ans["id"]}  {ans.get("status", "?")}  score={ans.get("score")}'
        draw.text((x + 8, y + h + 4), head, fill="black", font=f1)
        for j, line in enumerate(textwrap.wrap(text.get(ans["id"], ""), 88)[:2]):
            draw.text((x + 8, y + h + 32 + j * 21), line, fill=(70, 70, 70), font=f2)
    sheet.save(a.out, quality=88)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
