# CEPT-ViT

A DINOv2-based semi-supervised learning pipeline for label-efficient multi-species seagrass classification on ECU-MSS-2.

## Method

```mermaid
flowchart TD
    A[Original photographs] --> B[Exact duplicate audit and fixed train/validation/test split]
    B --> C[Seed-specific labeled and unlabeled pools]
    C --> D[Reference ViT: fine-tuning on labeled images]
    C --> E[Cross-validation teacher ensemble]
    E --> F[Average teacher probabilities on unlabeled images]
    F --> G[Class-wise confidence-ranked Top-Q selection]
    D --> H[Transfer reference backbone and freeze it]
    G --> I[Combine labeled and pseudo-labeled training samples]
    H --> J[Train adapted classifier head]
    I --> J
    J --> K[Validation and independent test evaluation]
```

The primary configuration uses whole photographs resized to 224 × 224, DINOv2 ViT-B/14, 1%, 5%, and 10% label budgets, five teacher folds, and Top-30% pseudo-label selection within each predicted class. Top-10% and Top-50% adaptation comparisons are enabled at the lowest label budget. The reference and teacher backbones are fine-tuned; the adapted classifier uses the frozen reference backbone.

## Installation

Create a Python environment (Python 3.10 or newer recommended). Install a compatible CUDA-enabled PyTorch and torchvision build following the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```sh
python -m pip install -r requirements.txt
python run.py smoke
python -m pytest tests
```

The smoke test uses a tiny synthetic CPU model, not DINOv2. Production training requires a compatible CUDA GPU. The pretrained backbone may require a weight download.

## Dataset

Obtain the ECU-MSS-2 dataset from its official provider under its applicable terms. This repository does not redistribute the images. Place the eight original archives in `raw_zips/`, using the following naming convention:

```
Amphibolis_training.zip
Amphibolis_testing.zip
Background_training.zip
Background_testing.zip
Halophila_training.zip
Halophila_testing.zip
Posidonia_training.zip
Posidonia_testing.zip
```

Adjust `paths.raw_zip_dir` and `paths.work_dir` in `configs/experiment.yaml` if needed. The preparation code excludes exact-content duplicates from development data, preserves official test records, and creates a grouped validation split. Near-duplicate and site/transect independence are not established by the exact hash audit; inspect the source-grouping configuration and audit reports.

## Run CEPT-ViT

Run all commands from the repository root:

```sh
python run.py check-model
python run.py prepare
python run.py seeds
python run.py preflight
python run.py run
```

The default campaign generates ten unique random seeds once and persists them under the work directory. Reuse the saved seed registry to reproduce the labeled pools across methods. The dataset split seed is fixed. Use a new campaign tag for new experiment settings.

After validation decisions are locked:

```sh
python run.py run --final-test
python run.py analyze --final-test
```

## SSL comparisons

```sh
python ssl_baselines.py --method all --check-only
python ssl_baselines.py --method all
python ssl_baselines.py --method all --final-test
python collect_ssl_results.py --split test
```

Methods: FixMatch, FlexMatch, Mean Teacher and FreeMatch-style. The last is an adaptive-threshold implementation, not full FreeMatch. Baselines fine-tune DINOv2 and reuse the CEPT per-seed manifests. CEPT adaptation freezes the reference backbone, so computational and training differences must be reported when comparing methods.

## Ablations

```sh
python train_single_teacher_ablation.py --percent 1 --check-only
python train_single_teacher_ablation.py --percent 1
python train_random_q30_ablation.py --percent 1 --repeats 3
python evaluate_single_teacher_ablation_test.py --percent 1
```

Random class-wise Q30 training remains validation-only in the provided script.

## Reproducibility and release status

This code-only package excludes historical run outputs, checkpoints, datasets, notebooks and archived implementations. Fresh campaigns do not reproduce historical random seeds unless the corresponding explicit seed list or registry is provided. Save the exact configuration, seed registry, package versions, dataset manifests and output identities for each reported experiment. Do not change a completed campaign configuration in place.

Author, affiliation, paper citation, dataset citation and code license are pending confirmation by the research team. No license is granted by this README.
