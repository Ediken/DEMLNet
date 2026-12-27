# Changelog

All notable changes to the public DEMLNet code artifact are documented here.

## [Unreleased]

- Aligned model, training stage and loss names with the current manuscript.
- Set dynamic mutual learning to 500 epochs and freeze S-WEN for the first 20 epochs.
- Restored the archived training decoder's IMBs before each IWT step.
- Added compatibility with archived WDG checkpoint keys and explicit pretrained inputs for skipped stages.
- Applied 512 × 512 tiled inference for large images with 64-pixel overlap.
- Documented the experiment environment and pinned the corresponding dependencies.

## [1.0.0] - 2026-08-22

- Aligned public module names and documentation with the manuscript.
- Removed decoder-side IMBs and unused UDP degradation branches that are not
  part of the manuscript architecture.
- Kept strict backward compatibility with the released S-WEN checkpoint.
- Corrected the unpaired loader repetition logic so DataLoader batches are not
  cached indefinitely by `itertools.cycle`.
- Set mutual optimization to update S-WEN from epoch 1 by default, matching the
  paper procedure.
- Added deterministic settings, tests, a smoke test, CI, model-card metadata,
  citation metadata, a license, and explicit reproducibility limitations.
