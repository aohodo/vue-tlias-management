# V7.3 change log

- Removed the separate `--external-evaluators` interface.
- Added `--target-evaluator {eegnet,eegconformer}`; `--guidance-evaluator` is an alias.
- Enforced decoder-matched evaluation: the task-guidance architecture is the only architecture used for final fresh evaluation.
- Guidance weights are not reused for reporting; Raw/Base/Adapt each train fresh classifiers with paired seeds.
- Added architecture-specific default guidance LR: EEGNet 2e-3, EEGConformer 1e-3, unless `--guidance-lr` overrides it.
- Renamed result files to `matched_*` / `all_matched_*` and tagged rows with `protocol=matched`.
- Updated summarizer to read V7.3 matched outputs while retaining backward compatibility with V7.2 output files.
- Added `run_v7_3_matched_s1_s2.sh` for the first S1/S2 last-vs-both screen.
- Late-adapter mechanics and mature CEDAR identity guarantees are otherwise unchanged from V7.2.1.
