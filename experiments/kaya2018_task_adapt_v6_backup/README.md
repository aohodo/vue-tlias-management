# Kaya2018 task adaptation for frozen CEDAR (v6)

This experiment keeps the mature CEDAR checkpoint frozen and adapts only LoRA
parameters in selected Mamba projections, using an internal EEGNet task evaluator.
Primary Raw/Base/Adapt scores are always produced by matched *external* EEGNet
evaluators that do not participate in LoRA training.

## Main protocol

The default downstream task is now **three-class**:

- left hand = 0
- right hand = 1
- passive = 2

Labels are derived from semantic `trial_type`, never from historical numeric event
codes. `--task binary_lr` is retained only for the earlier left-vs-right pilot and
sensorimotor physiology analyses.

Important dataset fact discovered during validation: in the currently downloaded
Kaya2018/NEMAR export, subject 6 contains only `left_hand` and `right_hand` events
and has no `passive` trials. Therefore subject 6 cannot be included in a genuine
three-class experiment without inventing data. The three-class cohort is subjects
1-5 and 7; the binary left/right protocol can still cover all seven subjects.

## Adaptation objective

`L = CE(task_evaluator(CEDAR_Adapt(x)), y) + lambda * NRMSE(CEDAR_Adapt(x), CEDAR_Base(x))`

`lambda=0` reproduces the pure task-loss adaptation. The Base-anchor term is a
trust-region-style preservation penalty, not a clean-reference target.

## Development sweep

Use subject 1 as the development subject and compare a small fixed lambda set:
`0, 0.01, 0.05, 0.1`. After selecting one value, freeze it before running the
remaining subjects.

Example:

```bash
python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
  --subject 1 --task three_class --fold all \
  --epochs 50 --baseline-epochs 50 --patience 12 \
  --preserve-lambda 0.05 \
  --out-dir experiments/kaya2018_task_adapt/outputs_3class_lam005
```

Summarize several completed runs:

```bash
python experiments/kaya2018_task_adapt/summarize_lambda_sweep.py \
  experiments/kaya2018_task_adapt/outputs_3class_lam0 \
  experiments/kaya2018_task_adapt/outputs_3class_lam001 \
  experiments/kaya2018_task_adapt/outputs_3class_lam005 \
  experiments/kaya2018_task_adapt/outputs_3class_lam01 \
  --subject 1
```
