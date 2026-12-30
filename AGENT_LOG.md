# Agent log

Coding agent: Claude Code (Anthropic). The agent wrote the code and ran the
experiments; the entries below record what it was asked, what was checked, and
what was decided from the check.

## Checkpoint 1

**Instruction.** Build the two-command baseline from the brief: sample frames
with timestamps, embed with a pretrained image/text model, save the index,
answer `queries.json` from the saved index in a separate process, and produce a
contact sheet.

**Check 1 - are the answers right, and are the timestamps real?**
Rendered `contact_sheet.jpg` by re-seeking each MP4 at the returned `time_s`
and looked at every tile. Q01-Q04 showed the requested content. Q05 showed the
cyclist, not the pedestrian.

**Check 2 - why Q05 failed.** Ran `tools/inspect_scores.py` on the full query
and on its parts. The clause "the bus and bicycle are gone" peaked at 15-25 s
and 30-40 s, the moments when the bus and bicycle are in view; the main clause
alone peaked at 45-60 s on the pedestrian.

**Decision.** Score only the main clause of an after/before/once query
(`split_temporal` in `vsearch/model.py`). Re-ran search and the contact sheet:
Q05 now lands on the pedestrian at 56.5 s. Ordering is still not enforced;
recorded as a known limit in `NOTES.md`.

**Check 3 - does search really skip indexing?** Ran `search` twice as fresh
processes against the saved index; neither opened the videos, and both gave the
same answers (19-21 s start-up, about 0.1 s per query).

**Not verified.** No comparison against CLIP ViT-B/32 was run. Timings are from
one CPU laptop. Nothing was tested on videos other than the two supplied.

## Checkpoint 2

**Instruction.** Run the frozen Checkpoint 1 code on four videos and 13 queries
and save the answers before touching anything. Then pick one miss, look at the
footage, predict what one change will do, build it, and compare.

**Check 1 - baseline is really frozen.** Checked out the `checkpoint-1` tag in
a separate worktree and ran its `search` there, so the baseline answers cannot
depend on edited code. Later, scoring the new index with crops switched off
gave the same answers and scores to 4 decimals.

**Check 2 - prediction vs result.** Prediction: 3x2 tiles fix Q11. Ran it:
Q11 still returned V1 and total hits fell from 10 to 9. Decision: do not ship
tiles as the default; keep them behind a flag.

**Check 3 - look at the crops, not just the numbers.** Dumped the six
best-scoring V4 crops for Q11. The correct crop was second by 0.001; the others
showed the snack table and a jacket hanging on a chair. Decision: stop tuning weights (differences were
smaller than this gap) and record the model limit instead.

**Check 4 - the agent's first motion prototype held every full-size frame of a
clip in memory.** Rewrote it as two decode passes that keep only 480x270
copies. This was prompted by a run on the same laptop being stopped for low
memory.

**Check 5 - before/after sheet.** Rendered `results/before_after.jpg` and
looked at every row; the evidence boxes for Q06, Q08 and Q12 sit on the
backpack bench and the drinks table.

**Decision.** Ship motion crops with weight 0.5 and smoothing radius 2. Report
11/13 with the caveat that the extra hit is inside the noise and two queries
are still wrong.

**Not verified.** CPU timing and peak memory of the new pipeline. The larger
model. Anything on footage with a moving camera, where the median background
does not hold.

## Checkpoint 3

**Instruction.** Save the Checkpoint 2 answers on all 20 queries first. Then
add a NOT_FOUND rule, choose its thresholds on a calibration set, and report
held-out results separately.

**Check 1 - is the ranking score usable as a threshold?** Printed it for all
20 queries. A false match (Q18, 0.137) scored above a genuine one (Q15, 0.097).
Decision: do not threshold the ranking score.

**Check 2 - calibrate honestly.** Wrote 12 negative queries of my own and ran
`tools/calibrate.py`. The error-minimising thresholds got 7 of 25 calibration
queries wrong and would have rejected every held-out genuine match. Decision:
the agent's first proposal (one threshold on the weakest phrase) is not good
enough as it stands; keep it only as a conservative floor.

**Check 3 - two further ideas, measured before building.** Colour swap:
separates calibration wrong-colour negatives from genuine colour phrases, by a
narrow gap. Generic object vocabulary: no separation. Decision: ship the first,
drop the second.

**Check 4 - `--no-reject` reproduces the saved Checkpoint 2 answers** (files
compared byte for byte), so the comparison isolates the rejection rule.

**Check 5 - read the rejections.** `results/cp3_evidence.json` lists the phrase
that caused each rejection. Q17 is rejected for "a light top" although the
frame is right; recorded as a genuine match lost rather than tuned away,
because lowering the floor to save it would be tuning on the held-out set.

**Not verified.** Any vision-language verifier. CPU latency. Negatives beyond
the 16 used here.

## Checkpoint 4

**Instruction.** Save the Checkpoint 3 answers on all 24 queries. Enforce event
order for after/before queries. Pick one bottleneck, change one thing, and
measure baseline and final under identical conditions.

**Check 1 - does the ordering rule do anything?** Printed, for every ordered
query, the context peak and the eligible window, and wrote three probe queries
with the relation flipped. In V2 the answers moved to the correct side of the
context event. For Q23 the context was located at 54 s although the bending
happens at 26-36 s. Decision: keep the rule, report Q23 as right partly by
luck.

**Check 2 - a rejection that looked wrong.** Q21 came back NOT_FOUND. The
evidence file showed the failing phrase was the single word "visible".
Decision: treat words about being seen as non-evidence in the phrase splitter.
This was found on a public query, so it is a fix made with knowledge of the
test set; the calibration and held-out counts were re-run and did not change
for Q01-Q20.

**Check 3 - benchmark the claim, not the impression.** One-off runs suggested
45 ms to 15 ms. `tools/bench.py` then measured both code paths in one process:
warm-up pass, 5 passes x 24 queries, GPU synchronised before each clock read.
Median 41.3 to 13.5 ms, p95 58.7 to 19.9 ms. Answers compared field by field:
identical except scores (max difference 0.0001).

**Check 4 - refactor safety.** After restructuring the indexer for bounded
memory, rebuilt the index and compared it with the previous one: same shape,
same boxes, max embedding difference 0.0.

**Check 5 - I wrote a claim into the report that the data did not support**
(that the first ordering rule picked the bus frame for Q05). The debug output
showed the peak at 34.5 s, so the claim was removed before committing.

**Suggestions.** Accepted: text batching. Changed: the error-minimising
rejection threshold. Rejected: caching text embeddings across benchmark passes.
Details in `REPORT.md`.

**Not verified.** CPU timings and peak memory. Behaviour on moving-camera
footage, on videos longer than one minute, or on more than four videos.
