# Changelog

## Checkpoint 1
- `main.py index` / `main.py search` baseline: uniform 2 fps sampling, SigLIP 2
  (`google/siglip2-base-patch16-384`) frame embeddings, cosine scoring with
  1-2-1 temporal smoothing.
- Query clean-up: drop the leading imperative verb; score only the main clause
  of after/before/once queries.
- Contact sheet and score-inspection tools.
