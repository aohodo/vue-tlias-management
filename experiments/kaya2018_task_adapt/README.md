# Kaya2018 CEDAR task adaptation — V7.3 decoder-matched protocol

V7.3 keeps the V7.2.1 late-adaptation runtime but fixes the experimental
protocol: **the decoder used to provide task supervision and the decoder used
for final evaluation must be the same architecture**.

This version does not run mismatched / cross-classifier evaluation.

## Core protocol

For EEGNet:

```text
EEGNet guidance -> CEDAR late adapter -> freeze adapter -> fresh EEGNet evaluation
```

For EEGConformer:

```text
EEGConformer guidance -> CEDAR late adapter -> freeze adapter -> fresh EEGConformer evaluation
```

The guidance model weights are never reused for reported evaluation. Raw,
CEDAR-Base, and CEDAR-Adapt are each evaluated by a newly initialized classifier
of the target architecture, with paired initialization seeds across conditions.

Therefore V7.3 is architecture-matched but parameter-independent:

```text
architecture(guide) == architecture(eval)
weights(guide)      != weights(eval)
```

## Mature CEDAR remains frozen

Current runtime path:

```text
x_t -> GIU (WCFP || SAEP) -> TCA -> outer Mamba -> LIU(Conv1d -> Conv1d) -> x_hat
```

No `models_new` source file is modified. The V7.2.1 external late adapter
continues to guarantee exact zero-adapter identity and leaves the mature CEDAR
state untouched.

## Adapter modes

- `liu_lora_last`: external ConvLoRA residual from the final LIU feature to EEG.
- `liu_lora_both`: larger external late ConvLoRA path using both LIU stages.
- `liu_residual`: zero-initialized residual head from LIU input to EEG output.

## New CLI semantics

Use one target decoder:

```text
--target-evaluator eegnet
```

or

```text
--target-evaluator eegconformer
```

`--guidance-evaluator` remains an alias for backwards compatibility, but there
is no separate `--external-evaluators` option in V7.3. This prevents accidental
mismatched evaluation.

Unless `--guidance-lr` is explicitly supplied, guidance training uses the same
architecture-specific learning-rate default as the fresh evaluator:

```text
EEGNet       -> --eegnet-lr       (default 2e-3)
EEGConformer -> --eegconformer-lr (default 1e-3)
```

## Smoke tests

EEGNet-matched:

```bash
python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
  --subject 1 \
  --task three_class \
  --fold 0 \
  --epochs 1 \
  --baseline-epochs 1 \
  --adapt-mode liu_lora_last \
  --preserve-lambda 0.1 \
  --target-evaluator eegnet \
  --eval-seeds 500 \
  --out-dir experiments/kaya2018_task_adapt/v7_3_smoke_eegnet
```

EEGConformer-matched:

```bash
python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
  --subject 1 \
  --task three_class \
  --fold 0 \
  --epochs 1 \
  --baseline-epochs 1 \
  --adapt-mode liu_lora_last \
  --preserve-lambda 0.1 \
  --target-evaluator eegconformer \
  --eval-seeds 500 \
  --out-dir experiments/kaya2018_task_adapt/v7_3_smoke_eegconformer
```

## First full V7.3 screen: subjects 1 and 2

Keep the existing adaptation hyperparameters fixed and change only the target
decoder and late-adapter location:

```bash
for SUB in 1 2
do
  for MODE in liu_lora_last liu_lora_both
  do
    for TARGET in eegnet eegconformer
    do
      python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
        --subject "$SUB" \
        --task three_class \
        --fold all \
        --epochs 50 \
        --baseline-epochs 50 \
        --patience 12 \
        --adapt-mode "$MODE" \
        --preserve-lambda 0.1 \
        --target-evaluator "$TARGET" \
        --eval-seeds 500,501,502 \
        --out-dir "experiments/kaya2018_task_adapt/v7_3_${MODE}_${TARGET}_sub${SUB}"
    done
  done
done
```

## Output files

Per fold:

```text
matched_metrics.csv
matched_predictions.csv
matched_summary.csv
matched_histories/
history_task_adapter_internal.csv
cedar_v7_3_adapter.pt
task_guidance_<target>.pt
run.txt
```

All folds:

```text
all_matched_metrics.csv
all_matched_summary.csv
```

Each metric row contains `target_evaluator` and `protocol=matched`.

## Interpretation

The primary quantity is the paired matched-decoder gain:

```text
CEDAR-Task-Adapt - CEDAR-Base
```

measured with a fresh classifier of the same architecture that supplied the task
objective. Cross-classifier transfer is intentionally outside V7.3.
