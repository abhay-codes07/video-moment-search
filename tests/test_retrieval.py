"""Fast tests (no model download, no footage).  Run:  python -m pytest -q

Each test pins down a failure that was investigated:
  * Q05 (Checkpoint 1): the "after X is gone" clause pulled the answer toward
    frames that contain X.
  * Q11 (Checkpoint 2): a small subject was out-scored by a different video
    whose full frame matched the scene words better.  The tests cover the
    mechanism (crop scoring, motion crops); they cannot prove the model itself
    ranks the real footage correctly.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.index import parse_tiles, tile_boxes  # noqa: E402
from vsearch.motion import expand, motion_boxes  # noqa: E402
from vsearch.model import clean_query, split_temporal  # noqa: E402
from vsearch.search import frame_scores, smooth_per_video  # noqa: E402
from vsearch.verify import colour_swaps, decide, phrases, variants  # noqa: E402


def test_temporal_clause_is_not_scored():
    q = "Show a pedestrian walking left across the foreground after the bus and bicycle are gone."
    event, relation, context = split_temporal(clean_query(q))
    assert event == "a pedestrian walking left across the foreground"
    assert relation == "after"
    assert "bus" in context and "bus" not in event


def test_plain_queries_are_untouched():
    assert split_temporal(clean_query("Find someone riding a bicycle between parked cars.")) == (
        "someone riding a bicycle between parked cars", None, None)
    # an ordering word at the start is not a trailing clause
    assert split_temporal("once upon a time")[1] is None


def test_tiles_cover_the_frame():
    boxes = tile_boxes(parse_tiles("3x2"), overlap=0.25)
    assert len(boxes) == 6
    xs = np.linspace(0, 1, 101)
    for x in xs:                       # every point is inside at least one tile
        for y in xs:
            assert any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes)


def test_small_subject_wins_once_crops_are_scored():
    """Synthetic replay of the Q11 failure.

    Frame 0 (wrong video): the full frame matches the scene words moderately
    and its crop adds nothing.  Frame 1 (right video): the full frame matches
    weakly because the subject is tiny, but one zoomed crop matches strongly.
    """
    #                        f0 full  f0 crop  f1 full  f1 crop  f1 crop
    region_scores = np.array([0.07,    0.05,    0.04,    0.03,    0.16], dtype=np.float32)
    region_frame = np.array([0, 0, 1, 1, 1])
    full_row = np.array([0, 2])
    full_only, _ = frame_scores(region_scores, region_frame, full_row, region_weight=0.0)
    assert int(full_only.argmax()) == 0               # the baseline failure
    combined, best_row = frame_scores(region_scores, region_frame, full_row, region_weight=0.5)
    assert int(combined.argmax()) == 1                # fixed
    assert int(best_row[1]) == 4                      # and the evidence crop is reported
    assert int(best_row[0]) == 0                      # a weak crop never lowers a frame


def test_frames_without_crops_keep_checkpoint_1_scores():
    s = np.array([0.1, 0.3, 0.2], dtype=np.float32)
    out, best = frame_scores(s, np.arange(3), np.arange(3), region_weight=0.5)
    assert np.allclose(out, s) and list(best) == [0, 1, 2]


def test_motion_boxes_find_a_moving_subject_and_ignore_a_static_scene():
    rng = np.random.default_rng(0)
    bg = rng.integers(90, 110, size=(270, 480, 3), dtype=np.uint8)
    assert motion_boxes(bg.copy(), bg) == []          # nothing moved -> no crops
    frame = bg.copy()
    frame[100:160, 200:230] = 250                     # a "person" 30x60 px
    boxes = motion_boxes(frame, bg)
    assert len(boxes) == 1
    x0, y0, x1, y1 = boxes[0]
    assert x0 < 215 / 480 < x1 and y0 < 130 / 270 < y1
    crop = expand(boxes[0], pad=1.6, aspect=16 / 9)
    assert 0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1
    # pixel-square: normalised width * 16 == normalised height * 9
    assert abs((crop[2] - crop[0]) * 16 - (crop[3] - crop[1]) * 9) < 1e-6


def test_smoothing_never_mixes_videos():
    scores = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    video = np.array([0, 0, 0, 1, 1, 1])
    out = smooth_per_video(scores, video, radius=1)
    assert out[3] == 0.0 and out[2] > out[1] > 0.0


# --- Checkpoint 3: rejection -------------------------------------------------

def test_query_is_cut_into_checkable_phrases():
    ps = phrases("a person in the locker-lined hallway wearing a bright yellow motorcycle helmet")
    assert ps == ["the locker-lined hallway", "a bright yellow motorcycle helmet"]   # "a person" is too vague
    # positional words are not evidence
    assert "the edge" not in phrases("a small red fire hydrant on grass at the edge of a parking lot")


def test_either_colour_satisfies_an_or():
    assert variants("a pink or red bench") == ["a pink bench", "a red bench"]
    assert variants("a black bench") == ["a black bench"]


def test_colour_swaps_replace_only_the_stated_colour():
    swaps = colour_swaps("a bright yellow school bus driving")
    assert "a white school bus driving" in swaps and len(swaps) == 11
    assert not any("yellow" in s for s in swaps)
    assert colour_swaps("the snack table") == []


def test_rejection_rule_on_the_failures_that_were_investigated():
    """Numbers are the measured ones from NOTES.md (Q16, Q18, Q15)."""
    wrong_colour = {"min_phrase": 0.071, "weakest": "a bright yellow school bus driving",
                    "colour_margin": -0.052, "colour_phrase": "a bright yellow school bus driving"}
    absent = {"min_phrase": -0.001, "weakest": "a bright yellow motorcycle helmet",
              "colour_margin": -0.029, "colour_phrase": "a bright yellow motorcycle helmet"}
    genuine_small = {"min_phrase": 0.058, "weakest": "the pale wall",
                     "colour_margin": 0.005, "colour_phrase": "a slim black pole"}
    assert decide(wrong_colour)[0] is False and "colour" in decide(wrong_colour)[1]
    assert decide(absent)[0] is False and "weak phrase" in decide(absent)[1]
    assert decide(genuine_small)[0] is True
    no_colour = {"min_phrase": 0.09, "weakest": "x", "colour_margin": None, "colour_phrase": None}
    assert decide(no_colour)[0] is True
