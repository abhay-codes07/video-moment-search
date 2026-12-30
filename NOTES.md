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
