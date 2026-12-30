# Notes

## Checkpoint 1 - find the moment

### Pipeline

1. Decode each video once with PyAV and keep one frame every 0.5 s.
2. Embed each kept frame with the SigLIP 2 image encoder, L2-normalise, store as float16.
3. At query time embed the text, take the dot product with every frame, smooth
   along time inside each video, return the arg-max frame.

### Sampling strategy: uniform 2 fps

- The clips are fixed-camera surveillance footage. Scene cuts do not exist, so
  shot-boundary or keyframe sampling has nothing to latch onto; the content
  that changes is small moving objects, which codec keyframes do not track.
- The shortest events asked about (a bus or a cyclist crossing the view) are
  visible for roughly 5-8 s. At 2 fps each is covered by 10+ samples, so the
  event cannot fall between samples and there are enough neighbours for the
  1-2-1 smoothing to work.
- Cost is linear in fps and encoding dominates (see table). 2 fps is 1/15 of
  the 30 fps source; going higher adds near-duplicate frames.
- Timestamps: the stored time is the presentation timestamp (`pts * time_base`
  minus the stream start time) of the frame that was actually embedded, not the
  nominal sampling tick. The contact sheet re-seeks the MP4 with that number,
  which is an end-to-end check that it points at the intended frame.

### Model choice

`google/siglip2-base-patch16-384` instead of the CLIP ViT-B/32 example:
384 px input keeps more detail from 1080p wide-angle frames where the subjects
are small, and SigLIP 2 scores higher than CLIP on zero-shot retrieval
benchmarks at the same size. I did not run CLIP ViT-B/32 side by side on these
clips, so that comparison is from the literature, not measured here.

### Index on disk

`index/embeddings.npy` (N x 768 float16), `frame_video.npy`, `frame_time.npy`,
`meta.json` (model id, fps, video ids, timings). `search` is a separate process
that loads these files plus the model; it never opens the videos.

### Measurements (supplied clips: 2 x 60 s, 1920x1080, 30 fps)

| Item | Value |
|---|---|
| Model / weights | `google/siglip2-base-patch16-384` (Hugging Face Hub) |
| Device | CPU (laptop, torch 2.10 CPU build; no GPU used) |
| Frames processed | 240 (120 per video, 2 fps) |
| Embedding | 768-d, float16 |
| Index size | 370,944 bytes (0.37 MB) |
| Indexing time | 144.1 s (decode + encode), 1.67 frames/s |
| Search start-up | 19-21 s to load model and index (weights cached) |
| Warm query latency | 88-109 ms mean over 5 queries, 125 ms worst (text encode + scoring) |

Start-up and latency are from two consecutive `search` runs. The first-ever
model load took 294 s because it included the weight download.

### Results on the supplied queries

| Query | Answer | Checked on the contact sheet |
|---|---|---|
| Q01 waiting area with rows of benches | V1 @ 27.5 s | correct (true for the whole clip) |
| Q02 white bus in the foreground | V2 @ 19.0 s | correct, bus mid-frame |
| Q03 bicycle between parked cars | V2 @ 34.0 s | correct, rider visible |
| Q04 person on pink/red bench | V1 @ 21.5 s | correct (true for the whole clip) |
| Q05 pedestrian after bus and bicycle are gone | V2 @ 56.5 s | correct after the fix below |

Checked by eye on `contact_sheet.jpg`; five queries is too few to call this an
accuracy figure.

### One surprising result, with a testable explanation (Q05)

First run: Q05 ("a pedestrian walking left across the foreground after the bus
and bicycle are gone") returned V2 @ 34.0 s, the frame with the cyclist. The
pedestrian at 57 s was second (0.1376 vs 0.1350).

Hypothesis: the encoder treats the sentence as a bag of concepts. "bus" and
"bicycle" in the text pull the embedding toward frames that contain a bus or a
bicycle; "after ... are gone" has no effect on a single frame.

Tests (per-5-second maximum score in V2, `tools/inspect_scores.py`):

| Text | Peak |
|---|---|
| full Q05 | 30-40 s (cyclist), 0.138 |
| "a pedestrian walking left across the foreground" | 45-60 s (pedestrian), 0.142 |
| "the bus and bicycle are gone" | 15-25 s and 30-40 s, exactly when the bus and the bicycle are **present** |
| "a bus" / "a bicycle" | 15-25 s / 30-40 s |

The third row confirms it: the "gone" clause scores highest on the frames it
is meant to exclude. Decision: `split_temporal` cuts the query at
after / before / once and scores only the main clause, which is the event the
question asks for. Q05 then returns V2 @ 56.5 s.

Limits of this fix: the context clause is ignored, not enforced. If the same
event happened both before and after the reference event, the highest-scoring
one would be returned regardless of order.

### Other weaknesses seen

- Direction is not understood: "walking left" and "walking right" give the same
  curve and the same top frame (0.1418 vs 0.1411 at 56.5 s).
- Whole-frame embeddings give small objects little weight: the pedestrian is a
  few dozen pixels tall and scores 0.14, while the scene-level Q01 margin over
  the other video is much larger (0.15 vs 0.03).
- Every query returns FOUND. There is no rejection threshold yet.
- Q01 and Q04 are true for the whole of V1, so the chosen timestamp is
  arbitrary within the clip; score differences there are noise (0.149-0.154).

## Checkpoint 2 - search for details

Four videos, 13 queries. Short version: the change I predicted would fix the
investigated miss did not fix it. The shipped change (zoomed crops around
moving subjects) raises the right moments but only turns one miss into a hit,
and that one by a margin too small to trust.

### Frozen baseline first

`results/baseline_cp1_answers.json` was produced by the `checkpoint-1` commit
(checked out in a separate worktree) on all four videos, before any code was
changed. Against my hand labels (`eval/labels.json`): 10 of 13.

| Miss | Baseline answer | Where the evidence is |
|---|---|---|
| Q10 red top, left of the chairs | V3 @ 49.5 s | V3, 0-12 s |
| Q11 black jacket, green shoes, bun, bending over a bag | V1 @ 12.5 s (wrong video) | V4, 26-36 s |
| Q13 blue shirt getting up from the chair | V4 @ 13.5 s | V4, 8-11 s |

The labels are mine, from watching the clips; the interval edges are judgement
calls. Seven of the ten hits are "true for the whole clip" queries, where
picking the right video is enough.

### The miss I looked at: Q11

In V4 the person who bends over a backpack is about 100 px tall in a 1920 px
frame. Resized to the 384 px model input that is about 20 px; shoes and a hair
bun are one or two pixels. V1 (the waiting room) is full of people in dark
jackets with bags on the floor at larger scale, so its full frame matches the
words better (0.071 vs 0.055 for the best V4 frame).

**Prediction, written before running it:** adding a 3x2 grid of overlapping
tiles makes the person 2.5x larger, so the best V4 tile will out-score V1 and
Q11 will land in 26-36 s.

**Result: wrong.** Same index, same model, only the scoring weight changed:

| Setting | Hits / 13 | Q11 margin |
|---|---|---|
| full frame only | 10 | -0.032 |
| + 3x2 tiles, weight 0.5 | 9 | -0.027 |
| + 3x2 and 5x3 tiles, weight 0.5 | 9 | -0.018 |
| best tile only (3x2 and 5x3) | 9 | -0.006 |

Margin = best score inside the labelled interval minus best score anywhere
else. Tiles moved Q11 in the predicted direction but not far enough, and cost
a hit elsewhere (Q12 moved 2 s past the reaching action). Indexing cost went
from 480 to 3,360 images (3x2) or 10,560 images (3x2 and 5x3).

### What was tried next

| Idea | Outcome |
|---|---|
| Subtract each tile's median score over time ("what changed here") | fixed Q10, broke Q12; at higher weight broke static-object queries. Not kept. |
| Motion-guided crops: median background per video, crop around blobs that differ, two zoom levels | Q11 margin -0.032 to -0.007, Q12 and Q13 margins improve. Kept. |
| Larger model (`siglip2-so400m-patch14-384`) | not evaluated: the run was stopped because the laptop ran out of memory during the weight download. |
| Tight crops only / wide crops only / subtracting an "a person" score | all within +/-0.005 of each other. Not kept. |

Why crops plateau: for Q11 the six best V4 crops score 0.155-0.157. The correct
one (person crouched over the backpack, 34.5 s) is second at 0.156; first is a
crop of the snack table with the seller, and the next four show a dark jacket
hanging on a chair. The base model cannot separate
near-identical person crops on a four-attribute description. Shorter text
separates much better: "a person reaching toward drinks on a table" scores
0.15 on crops at 40-48 s in V3 against 0.08 elsewhere, while the full Q12
sentence gives 0.20 against 0.16-0.18.

### What ships

- Index: full frame + up to 4 motion blobs x 2 zoom levels per frame
  (`vsearch/motion.py`). Grid tiles remain available behind `--tiles` but are
  off.
- Score: `0.5 * full frame + 0.5 * best region`; smoothing radius 2 samples.

Both numbers were chosen on these 13 queries. With margins this small that is
tuning on the test set; treat them as defaults, not as optimised values.

### Before and after

`results/before_after.jpg` shows the baseline frame and the new frame for every
query; the yellow box is the crop that gave the best region score.

| Query | Baseline | Checkpoint 2 | Margin before | Margin after |
|---|---|---|---|---|
| Q01 | V1 @ 27.5 hit | V1 @ 52.5 hit | +0.054 | +0.055 |
| Q02 | V2 @ 19.0 hit | V2 @ 19.0 hit | +0.071 | +0.047 |
| Q03 | V2 @ 34.0 hit | V2 @ 34.0 hit | +0.031 | +0.031 |
| Q04 | V1 @ 21.5 hit | V1 @ 24.0 hit | +0.073 | +0.079 |
| Q05 | V2 @ 56.5 hit | V2 @ 56.5 hit | +0.027 | +0.023 |
| Q06 | V1 @ 14.5 hit | V1 @ 53.0 hit | +0.048 | +0.054 |
| Q07 | V2 @ 41.5 hit | V2 @ 7.5 hit | +0.187 | +0.158 |
| Q08 | V3 @ 52.0 hit | V3 @ 48.5 hit | +0.014 | +0.033 |
| Q09 | V4 @ 55.0 hit | V4 @ 59.5 hit | +0.101 | +0.080 |
| Q10 | V3 @ 49.5 miss | V3 @ 0.0 hit | -0.002 | +0.001 |
| Q11 | V1 @ 12.5 miss | V1 @ 57.5 miss | -0.032 | -0.007 |
| Q12 | V3 @ 49.5 hit | V3 @ 46.0 hit | +0.002 | +0.004 |
| Q13 | V4 @ 13.5 miss | V4 @ 6.5 miss | -0.016 | -0.005 |
| Total | 10 / 13 | 11 / 13 | sum +0.556 | sum +0.553 |

Reading it:

- The extra hit (Q10) is by +0.001. It comes from the wider smoothing, not from
  better evidence, and should be counted as a coin flip.
- Q11 and Q13 are still wrong. Q13 now picks the person while still seated,
  2 s before they get up; a single frame does not show "getting up".
- Small static objects gained where a crop happened to cover them: Q06 score
  0.035 to 0.075 with the box on the bench holding the backpack, Q08 margin
  +0.014 to +0.033 with the box on the drinks table. These crops exist only
  because someone moved near the object.
- The sum of margins is unchanged. This is a redistribution, not a net gain.

### Regressions on the earlier queries

No Checkpoint 1 answer became wrong. Two got less safe: Q02 (bus) +0.071 to
+0.047 and Q05 +0.027 to +0.023, because crops of other moving things in the
same video also score moderately for those texts. Q07 and Q09 lost margin for
the same reason. Q01 and Q04 changed timestamp within a clip where every
moment is correct.

### Cost

| | Checkpoint 1 | Checkpoint 2 |
|---|---|---|
| Images encoded (4 videos, 480 frames) | 480 | 3,588 (7.5x) |
| Index size | 0.74 MB | 5.56 MB |
| Indexing, laptop CPU | 332.8 s | not measured |
| Indexing, RTX 4050 laptop GPU, fp16 | not measured | 91.4 s, of which 19.7 s is the extra decode pass for the background |
| Warm query latency, CPU | 142 ms mean | not measured |
| Warm query latency, GPU | 11 ms mean | 26 ms mean, 60 ms worst |

The two columns were not measured on the same device, so the only like-for-like
cost figure is the image count. On CPU the baseline ran at about 1.4 frames/s;
7.5x the images would put indexing near 40 minutes on that laptop (estimate,
not run). Peak memory was not measured. The background pass keeps only
480x270 copies of the sampled frames (about 47 MB per one-minute clip).

Control check: scoring the new index with `--region-weight 0 --smooth 1` on GPU
reproduces the frozen CPU baseline answers, scores equal to within 0.0002.

### Test

`tests/test_retrieval.py` (7 tests, no model or footage needed, about 7 s).
`test_small_subject_wins_once_crops_are_scored` replays the Q11 failure with
synthetic scores: full-frame-only picks the wrong video, combined scoring picks
the right one and reports the crop. `test_motion_boxes_...` checks that a
moving blob gets a crop and a static scene gets none. These test the mechanism.
They do not show that the model ranks the real Q11 footage correctly, and it
does not.

### What I would try next

1. A larger or person-focused encoder for the crops only, on a machine with
   more memory.
2. Split a query into subject phrase and scene phrase and score crops with the
   subject phrase; the short-text result above suggests this helps, but
   splitting reliably needs a parser.
3. Score short clips instead of single frames for transitions such as
   "getting up".
