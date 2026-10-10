# Kaya2018 CEDAR task adaptation — V7 late-stage PEFT

V7 intentionally stops adapting GIU/WCFP/Mamba internals.  The mature CEDAR
checkpoint remains frozen and task-specific capacity is moved to the terminal
LIU/output mapping.

Current mature source path used by V7:

```text
x_t -> GIU (WCFP || SAEP) -> TCA -> outer Mamba -> LIU(Conv3x1 -> Conv3x1) -> x_hat
```

The old paper draft that contains an extra outer Mamba is not used as the
runtime architecture.  V7 follows the current `models_new` code only.

## Adaptation modes

### 1. `liu_lora_last` (main first test)

Low-rank additive update only on the final LIU `Conv1d(64 -> C, k=3)`.
Mature CEDAR is frozen.  For C=19, rank=8, this is only 1,688 trainable
parameters.

### 2. `liu_lora_both`

Same parallel-residual ConvLoRA on both LIU convolutions.  This gives a larger
late-stage capacity while still leaving GIU/TCA/Mamba untouched.

### 3. `liu_residual`

The original LIU output is preserved exactly and a zero-initialized residual
head predicts only `delta_x` from the LIU input feature:

```text
x_task = x_base + delta_x(h_late)
```

Default hidden width 32 gives a parameter budget close to the earlier Mamba
LoRA pilot.

## Step-0 integrity checks

Every fold verifies:

- pristine checkpoint strict load;
- untouched CEDAR repeatability;
- experiment-manual current-code path equals `model.forward`;
- zero-initialized late adapter reproduces CEDAR-Base;
- ConvLoRA effective LIU weight delta is exactly zero at initialization.

No `models_new` source file is modified.

## External-evaluator stability audit

The task-guidance classifier used to train the adapter is **not** the primary
evaluator.  V7 independently evaluates fixed Raw / CEDAR-Base / CEDAR-Adapt
signals with matched seeds using:

- EEGNet;
- compact EEG-Conformer already used in the Kaya zero-shot work.

Pass multiple seed offsets with `--eval-seeds` to quantify classifier variance.
Within one evaluator/seed, Raw/Base/Adapt use the exact same initialization seed
and training protocol.

## Recommended first smoke test

```bash
python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
  --subject 1 \
  --task three_class \
  --fold 0 \
  --epochs 1 \
  --baseline-epochs 1 \
  --adapt-mode liu_lora_last \
  --preserve-lambda 0.1 \
  --external-evaluators eegnet,eegconformer \
  --eval-seeds 500 \
  --out-dir experiments/kaya2018_task_adapt/v7_smoke_last
```

Then smoke-test `liu_residual` by changing only `--adapt-mode`.

## Controlled position experiment

Do **not** tune lambda and adapter location simultaneously.  First keep the same
loss settings and compare late locations on the development subject.

```bash
for MODE in liu_lora_last liu_lora_both liu_residual
do
  python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
    --subject 1 \
    --task three_class \
    --fold all \
    --epochs 50 \
    --baseline-epochs 50 \
    --patience 12 \
    --adapt-mode "$MODE" \
    --preserve-lambda 0.1 \
    --external-evaluators eegnet,eegconformer \
    --eval-seeds 500,501,502 \
    --out-dir "experiments/kaya2018_task_adapt/v7_${MODE}"
done
```

Three seeds are enough for the first screen.  If two modes are close, only then
run five seeds (`500,501,502,503,504`) on subjects 1/4/7.

Summarize:

```bash
python experiments/kaya2018_task_adapt/summarize_v7_modes.py \
  experiments/kaya2018_task_adapt/v7_liu_lora_last \
  experiments/kaya2018_task_adapt/v7_liu_lora_both \
  experiments/kaya2018_task_adapt/v7_liu_residual \
  --subject 1 \
  --save experiments/kaya2018_task_adapt/v7_position_summary_sub1.csv
```

## Interpretation rule

The first V7 question is **adapter location stability**, not maximum accuracy.
Prefer a mode only if it shows a consistent paired Adapt-vs-Base gain across
folds/seeds and does not require large waveform drift.  Do not select a mode
from a single EEGNet run.


## V7.1 identity hotfix

V7 originally used `torch.nn.utils.parametrize` on LIU Conv1d weights.  Runtime
audit showed a ~3.77e-4 output difference at zero LoRA delta even though the
effective weight difference was exactly zero.  V7.1 removes parametrization
entirely.  The mature Conv1d executes unchanged and LoRA is a separate
zero-initialized residual branch: `base(x) + scale * B(A(x))`.
