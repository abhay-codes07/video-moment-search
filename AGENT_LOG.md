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
