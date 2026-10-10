# CEDAR

EEG denoising research workspace using cold diffusion, with comparison methods and downstream evaluation experiments.

## Source layout

- `diffusion/`: diffusion processes and sampling implementations.
- `models/`, `models_new/`: denoising model implementations.
- `utils/`: dataset loaders, training, evaluation, and metrics.
- `config/`: dataset, model, and diffusion configuration files.
- `experiments/`: universal pretraining, Kaya zero-shot evaluation, and task adaptation.
- `ComparedMethod/`: comparison implementations and dataset adapters.
- `environment.yaml`: exported Conda environment dependencies.

## Setup

Create the environment with `conda env create -f environment.yaml`, then activate the environment named in that file. Review the configuration and experiment-specific README files before running training or evaluation. Comparison methods may require their own requirements files.

Datasets and pretrained checkpoints must be obtained separately and placed in the locations referenced by the relevant configuration. Local absolute paths in this source snapshot have been replaced with project-relative examples; configure those locations for your machine before running. Run scripts from the project or comparison-method directory expected by that script.

## Publication scope

This repository contains a sanitized source snapshot. Raw EEG recordings, subject metadata, derived datasets, predictions, checkpoints, experiment outputs, local editor history, logs, and archives are excluded. Files under local data and output directories are not included in this backup.

Third-party code and existing attribution are retained. See the comparison-method READMEs and [upstream README](docs/UPSTREAM_README.md) for origin information. No new license is granted for third-party material.

This snapshot preserves research code, including legacy variants. Full training and numerical reproducibility have not been validated as part of publication.
