# Kaya2018 task adaptation pilot for CEDAR

This experiment is deliberately isolated from the mature CEDAR core.
`models_new/`, the historical checkpoint format, and the zero-shot scripts are
not modified.

## Purpose

Replicate the *adaptation mechanism* of MTGNet as directly as CEDAR's
architecture allows:

1. Strictly load the mature UniversalMultiV1 CEDAR checkpoint.
2. Keep all pretrained CEDAR parameters and BatchNorm statistics frozen.
3. Inject zero-initialized LoRA weight parametrizations into Mamba `x_proj`
   projections only (`rank=8`, `alpha=16` by default).
4. Use an EEGNet task-aware evaluator.
5. Update the evaluator with
   `CE(C(raw), y) + CE(C(denoised.detach()), y)`.
6. Update only LoRA parameters with `CE(C(denoised), y)`.
7. Compare Raw vs frozen CEDAR-Base vs task-adapted CEDAR using identical
   trial-level folds.

The pilot uses **Direct** inference only. Sampling is intentionally excluded so
that task-adaptation effects are not confounded by iterative sampling dynamics.

## Why the adapter is inserted after checkpoint loading

The old checkpoint is loaded with `strict=True` before any parametrization is
registered. This guarantees the historical model remains reproducible and no
checkpoint key surgery is needed.

The LoRA `B` matrix is zero-initialized, so adapter insertion should be an
identity operation. The runner verifies this numerically before training and
aborts if the Direct output changes beyond `1e-7`.

## First smoke run

From the project root:

```bash
python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
  --subject 1 \
  --fold 0 \
  --epochs 5 \
  --baseline-epochs 5
```

Full pilot for one subject:

```bash
python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
  --subject 1 \
  --fold all \
  --epochs 50 \
  --baseline-epochs 50
```

## LoRA target

Default:

```text
mamba_x_proj
```

This is the closest structural analogue to MTGNet's Mamba adaptation: LoRA is
applied to the input-dependent projection that generates selective-scan
parameters. If this is under-parameterized, a second pilot can use:

```bash
--lora-target mamba_x_out_proj
```

Do not broaden adaptation targets until the conservative pilot has been run.

## Data protocol

Each event produces a 2 s CEDAR window `[onset-1s, onset+1s]` at 256 Hz. The
EEGNet task evaluator sees only the post-onset 1 s slice. Therefore CEDAR still
receives its native 512 samples while downstream evaluation remains aligned
with the existing 1 s Kaya task window.

Splits occur at the **trial level** before training. Test folds are chronological
as in the existing Kaya evaluator; validation is stratified within the remaining
training trials. Test trials remain unseen during adaptation.

## Important label audit

The project has historically used Kaya's numeric event values rather than the
NEMAR-exported `trial_type` text because those two fields disagree. The runner
prints their cross-tab every time. The default binary mapping intentionally
preserves the project's existing numeric convention for comparability.

## Next steps only if the pilot is positive

- Independent cross-classifier evaluation (CSP+LDA and EEGConformer).
- Semi-simulated Kaya task adaptation with held-out pre-contamination EEG as an
  approximate reference, mirroring MTGNet Dataset II.
- Signal-preservation checks (mu/beta, C3/C4, ERD/ERS).
- A second neural paradigm such as SSVEP.

## 2026-09-19 v2 smoke-test fixes

- LoRA adapters are installed **disabled** and CEDAR-Base inference uses the exact frozen path.
- Identity verification now separates (a) repeated-CUDA numerical jitter, (b) disabled-adapter identity, (c) zero-delta effective-weight equality, and (d) active zero-LoRA fused-kernel drift.
- The active zero-LoRA pilot guard is 1e-3 max absolute output drift, while the effective pretrained x_proj weights must remain equal to machine precision.
- The first adapter backward pass now verifies a non-zero finite LoRA gradient.
- Kaya binary labels now use semantic `trial_type` strings (`left_hand` vs `right_hand`). The current exported files audit as value 1=left_hand, 2=passive, 3=right_hand; the previous pilot's value 1/2 selection therefore represented left-vs-passive and has been corrected.

## v3 runtime-isolation note

CEDAR-Base and CEDAR-Adapt are instantiated from the same checkpoint as two
independent model objects. CEDAR-Base is never parametrized. This avoids
confusing PyTorch/Mamba fused-kernel numerical drift caused by weight
parametrization with an actual change to the mature zero-shot baseline.
Zero-initialized LoRA must still leave every effective target weight exactly
unchanged before training; the small post-parametrization output drift is
recorded and bounded separately.


## v4 primary-evaluation correction

The classifier that guides TACR/LoRA adaptation is an **internal training module only**.
Primary Raw/Base/Adapt comparisons are now produced by three fresh EEGNet evaluators
trained independently on their corresponding signal condition but with the **same**
initialization seed, data ordering, optimizer and early-stopping rule.  This avoids
conflating denoiser adaptation with evaluator co-adaptation.  The internal guidance
classifier result is retained only as a diagnostic.  v4 also reports the waveform shift
between CEDAR-Base and CEDAR-Adapt on the test trials.


## v5 Base-anchor preservation

v4 established that pure classification-CE adaptation can recover some downstream
utility but can also move the restored waveform very far from the mature CEDAR-Base
output (one development fold reached ~0.91 Adapt-vs-Base trial NRMSE without a
classification gain). v5 therefore keeps the same frozen CEDAR, LoRA targets, and
internal EEGNet guidance but changes only the adapter objective:

```text
L_adapter = CE(C(denoised), y)
          + preserve_lambda * NRMSE(denoised, CEDAR_Base(raw))
```

The frozen CEDAR-Base output is a *restoration prior anchor*, not a clean target.
The default `--preserve-lambda` is 0.5; setting it to 0 exactly reproduces the v4
pure-CE objective. Validation checkpoint selection remains task-first; when two
epochs have exactly tied validation balanced accuracy, the lower Base-anchor NRMSE
is selected.

Recommended development tests:

```bash
# High-drift development fold
python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
  --subject 1 --fold 3 --epochs 50 --baseline-epochs 50 \
  --preserve-lambda 0.5 \
  --out-dir experiments/kaya2018_task_adapt/outputs_v5_lam05

# Fold where v4 adaptation recovered Base utility
python experiments/kaya2018_task_adapt/run_kaya_task_adapt.py \
  --subject 1 --fold 2 --epochs 50 --baseline-epochs 50 \
  --preserve-lambda 0.5 \
  --out-dir experiments/kaya2018_task_adapt/outputs_v5_lam05
```
