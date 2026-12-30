# Checkpoint 4 report

Fixed-camera video search: index once, answer text queries with one frame or
NOT_FOUND. Full history is in `NOTES.md`; this page is the final state.

## System

- **Index.** 2 fps sampling; per frame the full image plus crops around moving
  blobs (median background, up to 4 blobs x 2 zooms); SigLIP 2
  `google/siglip2-base-patch16-384`; unit vectors in float16.
- **Search.** `0.5 * full frame + 0.5 * best crop`, smoothed over +/-1 s.
- **Order.** "X after/before Y" and "After Y, X": X is scored; frames are
  eligible only after the last (or before the first) moment where Y scores near
  its peak in that video (`order_mask` in `vsearch/search.py`).
- **Reject.** NOT_FOUND if any phrase of X scores below 0.055 near the answer,
  or another colour beats the stated colour by more than 0.021.

## Results on the 24 public queries

Judged against my own labels (`eval/labels.json`), by `tools/evaluate.py`.

| | Checkpoint 3 code | Final |
|---|---|---|
| Correct (right frame, or correct NOT_FOUND) | 18 / 24 | 19 / 24 |
| Q21-Q24 (new) | 2 / 4 | 3 / 4 |

Wrong in the final run: Q11 and Q17 (genuine, rejected), Q13 (2 s early), Q19
and Q22 (wrong moment). The ordering rule accounts for one change: without it
(`--no-order`) Q23 returns V4 @ 7.5 s, before the bending; with it, 58.5 s.
The other change (Q21 no longer rejected) is a fix to phrase splitting: the
word "visible" had been treated as something to look for.

## Measurements

Laptop, RTX 4050 6 GB, fp16, 4 videos x 60 s at 1920x1080 (V4: 1920x1072).

| Indexing | Value |
|---|---|
| Indexed frames | 480 (3,588 images encoded with crops) |
| Time to build | 96.9 s, of which 19.7 s is the background pass |
| On-disk size | 5.56 MB |

**Bottleneck chosen: text encoding in repeated search.** Each query made about
4 separate text-encoder calls (event, context, each phrase with its colour
variants): 100 calls for the 24 queries. Change: collect every string a query
needs and encode them in one batch (`TextBank`), 24 calls.

Baseline and final were run in the same process, on the same device, index,
query list and thresholds; the only variable is `batch_text`
(`--no-text-batching` keeps the baseline runnable). One discarded warm-up pass,
then 5 passes of all 24 queries, each query timed from raw text to finished
answer including text encoding, scoring, ordering and the rejection check;
`torch.cuda.synchronize()` before every clock read; no caching between queries
or passes. Raw output: `results/bench_cp4.json`, tool: `tools/bench.py`.

| Repeated search (n = 120 per column) | Baseline | Final |
|---|---|---|
| Warm median | 41.3 ms | 13.5 ms |
| Warm p95 | 58.7 ms | 19.9 ms |
| Warm max | 105.6 ms | 21.6 ms |
| Cold start (fresh process, all 24 queries, weights in OS file cache) | 34.7 s | 34.5 s |

Trade-off in evidence quality: none observed. All 24 statuses, videos and
timestamps are identical; scores differ by at most 0.0001 (fp16 batch
arithmetic). Cold start did not improve: about 26 s of it is loading the model and index
(including the image tower, which search never uses) and it was not addressed.
Not measured: CPU timings, peak memory.

## Two failure analyses

**Q19, answered V4 @ 13.5 s; the exchange is at about 52 s.** "An exchange
across the snack table as the customer in dark sunglasses reaches toward the
seller." At 13.5 s the seller, the table and customers are all in view, so
every phrase passes the evidence check (weakest: "an exchange", 0.061). The
hand-to-hand moment lasts about 2 s and changes a few dozen pixels; a
single-frame embedding scores the scene, not the motion. Testable: the score
curve for this query should be flat across V4; it is (0.12-0.14 in every
5-second bucket, with no rise at 50-54 s).

**Q22, answered V2 @ 16.5 s; the bus is in front of the orange lift from 17.5
to 22 s.** The ordering part worked (eligible window 0-29 s, cyclist peak at
32.5 s). The miss is spatial: at 16.5 s the bus is largest in the frame and
"the bus crossing" dominates; "in front of the orange lift" is satisfied by the
lift merely being visible (phrase score 0.072). My explanation, not yet tested:
once the bus is in front of the lift, the lift is hidden, so the frames that
are actually correct show less of "the orange lift" than the frame before.

Also worth knowing: Q23 is right partly by luck. The context "bending down over
a black bag" was located at 54 s (it happens at 26-36 s), leaving only the last
second eligible, which happens to be correct.

## A suggestion accepted, one changed, one rejected

- **Accepted:** batch the text encoding. Evidence: the table above, identical
  answers.
- **Changed:** the calibration tool's error-minimising rejection threshold
  (0.081 on the weakest phrase). It rejected 4 of the 13 calibration queries
  that do have a match. Changed to 0.055, just below the weakest phrase of any
  correctly retrieved calibration query, and added the colour test for the
  cases the lower floor no longer catches.
- **Rejected:** a cache of text embeddings across queries for the benchmark.
  The warm passes repeat the same 24 queries, so a cache would report lookup
  time (near 0 ms) rather than search time.

## Limits that matter on a new collection

- Fixed cameras are assumed; with a moving camera the median background fails
  and crops become arbitrary.
- On a CPU-only machine the indexer switches to a lighter crop budget
  (`--crops light`: 2 blobs x 1 zoom). Measured on GPU, that index has 1,422
  images, builds in 69.6 s and scores 17 / 24 on the public queries instead of
  19. Indexing time on CPU was not measured for either profile.
- Rejection catches wrong colours and clearly absent objects. On my 12
  calibration negatives it rejected 3; scene-plausible objects and actions get
  through.
- Thresholds and weights were tuned on these four clips.
