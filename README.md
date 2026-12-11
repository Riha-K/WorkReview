# SAR–Optical Land-Cover Segmentation on MultiSenGE (6-class)

This repository holds the training and evaluation code for our 6-class urban land-cover segmentation study on the **MultiSenGE** dataset. The model sees a short time series of Sentinel-1 radar (SAR) and Sentinel-2 optical images for each 256 × 256 patch and predicts a land-cover label for every pixel.

The work moves through four phases. Each phase keeps the same data split, class map, loss and metrics, so their scores can be compared directly with each other and with the published baseline.

| Phase | Idea | Main code |
|---|---|---|
| 1 | Replace the paper's ConvLSTM+Inception network with **U-TAE** (a U-Net with a temporal attention encoder). S1 and S2 are concatenated per date. S1-only and S2-only versions are ablations. | `multisenge_utae/train.py`, `models/utae.py` |
| 2 | **MA-UTAE**: one encoder and one temporal encoder per sensor, then concat or gated fusion before a shared decoder. | `train_ma.py`, `models/ma_utae.py`, `models/fusion.py` |
| 3 | **Cross-modal alignment (CMU)** with a ViT-B/16 SAR student. Stage 1 aligns the SAR encoder to a frozen optical U-TAE teacher with a contrastive loss. Stage 2 fuses the aligned SAR features with the optical encoder and trains for segmentation. | `train_cmu.py`, `train_cmu_vit.py`, `models/cmu.py`, `models/cmu_vit_utae.py`, `models/s1_vit.py` |
| 4 | Same CMU recipe with a different SAR student: **ConvNeXt-Tiny**, and a **U-TAE SAR student** (our best model). | `models/s1_convnext.py`, `models/s1_utae.py` |

Trained weights, logs and result files are **not** in this repository. Only code and job scripts are included.

### Overview figures

Architecture of the main model (U-TAE SAR student), from the inputs to the 6-class output:

![Architecture](figures/architecture_simple_utae_student.png)

Tensor sizes inside one U-TAE branch: the encoder downsamples 256 × 256 to 32 × 32, the L-TAE merges the 4 dates, and the decoder upsamples back to 256 × 256:

![U-TAE downsample and upsample](figures/utae_downsample_upsample.png)

Full pipeline, from data preprocessing to evaluation, with what each head and full step trains:

![Pipeline](figures/pipeline_flowchart_utae_student.png)

---

## Contents

1. [Dataset](#1-dataset)
2. [Repository layout](#2-repository-layout)
3. [Setup](#3-setup)
4. [Common training protocol](#4-common-training-protocol)
5. [Phase 1: U-TAE](#5-phase-1-u-tae)
6. [Phase 2: MA-UTAE](#6-phase-2-ma-utae)
7. [Phase 3: CMU with a ViT SAR student](#7-phase-3-cmu-with-a-vit-sar-student)
8. [Phase 4: CMU with ConvNeXt and U-TAE SAR students](#8-phase-4-cmu-with-convnext-and-u-tae-sar-students)
9. [Evaluation and metrics](#9-evaluation-and-metrics)
10. [Notes for reviewers](#10-notes-for-reviewers)
11. [References](#11-references)

---

## 1. Dataset

**MultiSenGE** (Wenger et al., 2022) covers the Grand-Est region of France (57,433 km², 14 Sentinel-2 tiles). It has 8,157 patches of 256 × 256 pixels at 10 m, each with a Sentinel-2 L2A time series (10 bands), a Sentinel-1 GRD time series (VV and VH), and a land-use/land-cover reference mask with 14 classes.

| Resource | Link |
|---|---|
| Dataset page (Zenodo) | <https://zenodo.org/records/6375466> |
| THEIA / Data Terra AI4LCC portal (current host) | <https://doi.theia.data-terra.org/ai4lcc/> |
| Sentinel-1 patches (~110 GB) | <https://s3.unistra.fr/a2s_datasets/MultiSenGE/s1.tgz> |
| Sentinel-2 patches | <https://s3.unistra.fr/a2s_datasets/MultiSenGE/s2.tgz> |
| Ground reference masks | <https://s3.unistra.fr/a2s_datasets/MultiSenGE/ground_reference.tgz> |
| Per-patch JSON labels | <https://s3.unistra.fr/a2s_datasets/MultiSenGE/labels.tgz> |
| Dataset tools (authors) | <https://github.com/r-wenger/MultiSenGE-Tools> |
| Dataset paper (ISPRS Annals 2022) | <https://doi.org/10.5194/isprs-annals-V-3-2022-635-2022> |
| Baseline paper (Remote Sensing 2023) | <https://doi.org/10.3390/rs15010151> |

### Expected folder layout

Unpack the four archives under one data root:

```text
<data-root>/
  labels/             {tile}_{x}_{y}.json
  s1/                 {tile}_{date}_S1_{x}_{y}.tif
  s2/                 {tile}_{date}_S2_{x}_{y}.tif
  ground_reference/   {tile}_GR_{x}_{y}.tif
```

The job scripts use `LULCDial-s1/data/lulcdial_s1/ai4lcc/multisenge` as the data root. Pass `--data-root` to use another path.

### Protocol taken from the baseline paper

These choices follow Wenger et al. (Remote Sensing 2023) so the scores are comparable with theirs.

- **Dates:** four dates per patch, one each from July, August, September and November, at least 17 days apart. The S1 date closest to each chosen S2 date is used. See `multisenge_seg/dataset.py` (`pick_four_dates`, `pick_s1_for_s2_months`).
- **Geographic split by tile** (`multisenge_seg/splits.py`):

  | Split | Tiles | Patches |
  |---|---|---|
  | Train | 32UMV, 32ULU, 32TLT, 31UGQ, 31TFN, 31UFQ, 31UFR, 32ULV | 3,369 |
  | Validation | 31UFP, 31UGP | 1,911 |
  | Test | 31UEQ | 610 |

- **6-class map** (`multisenge_seg/taxonomy.py`): native classes 1 to 5 (the urban classes) are kept, and classes 6 to 14 are merged into one "non-urban / other" class. Label 0 is ignored.

  | Id | Class |
  |---|---|
  | 1 | Dense built-up |
  | 2 | Sparse built-up |
  | 3 | Specialized built-up areas |
  | 4 | Specialized but vegetative areas |
  | 5 | Large-scale networks |
  | 6 | Non-urban / other |

- **Input tensor:** per date, 10 S2 bands and 2 S1 bands (VV, VH). A batch is `B × T × C × 256 × 256` with `T = 4`. Channels are standardised with train-split statistics, which are saved as `norm_stats.json` beside each checkpoint.

---

## 2. Repository layout

```text
multisenge_seg/                 Data, split, class map and metrics (shared by every phase)
  dataset.py                    Patch index, date selection, PyTorch dataset
  build_index.py                Caches the patch index to JSON (run once)
  splits.py                     Tile-based train / val / test split
  taxonomy.py                   14 -> 6 class map (the 10-class map is used only by the optical teacher)
  metrics.py                    Confusion matrix, weighted F1, kappa, class weights
  train.py                      Shared training helpers (seeding, channel statistics);
                                also the baseline ConvLSTM+Inception trainer
  model.py                      Baseline ConvLSTM+Inception network (imported by train.py)

multisenge_utae/
  train.py                      Phase 1: U-TAE (S1+S2, S1-only, S2-only)
  train_ma.py                   Phase 2: MA-UTAE
  train_cmu.py                  Phases 3-4, Stage 1: contrastive SAR-to-optical alignment
  train_cmu_vit.py              Phases 3-4, Stage 2: fused segmentation model
  losses.py                     Weighted cross-entropy (optional Dice / GDL terms)
  data.py                       Batch collation, date positions, modality selection
  heads.py                      Optional hierarchical heads for MA-UTAE (not used in reported runs)
  export_notes.py               Turns test_metrics.json into a Markdown table
  plot_history.py               Plots history.json training curves
  models/
    utae.py, ltae.py,           U-TAE and L-TAE, adapted from utae-paps (MIT, see THIRD_PARTY_LICENSES.txt)
    positional_encoding.py
    ma_utae.py, fusion.py       Phase 2 dual-stream model, concat and gated fusion
    cmu.py                      Stage 1 projection heads, spatial InfoNCE, retrieval accuracy
    s1_vit.py                   ViT-B/16 SAR student (Phase 3)
    s1_convnext.py              ConvNeXt-Tiny SAR student (Phase 4)
    s1_utae.py                  U-TAE SAR student (Phase 4, best)
    cmu_vit_utae.py             Stage 2 model: SAR student + optical U-TAE, bottleneck fusion
  *.sbatch                      Slurm job scripts for every run (see each phase below)

figures/                        Architecture, tensor-size and pipeline diagrams used in this README
```

---

## 3. Setup

Python 3.10 and a CUDA GPU are expected. All runs were done on one GPU with batch size 2.

```bash
pip install -r requirements.txt
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

# Build the patch index once (scans labels and picks the four dates per patch)
python -m multisenge_seg.build_index \
  --data-root <data-root> \
  --out multisenge_seg/artifacts/patch_index.json
```

Every training script also accepts `--max-train N --max-val M` for a quick smoke test on a few patches.

---

## 4. Common training protocol

All segmentation runs (Phases 1 to 4, Stage 2) share the following.

| Item | Setting |
|---|---|
| Loss | Weighted cross-entropy, ignore label 255. Weights are inverse train-pixel frequency, rescaled to sum to the number of classes (`class_weights_from_counts` in `multisenge_seg/metrics.py`). |
| Optimiser | Adam, learning rate 1e-3 |
| Scheduler | ReduceLROnPlateau on validation weighted F1, factor 0.1, patience 5 |
| Epochs | Up to 80, early stop after 20 epochs without validation improvement |
| Model selection | `best.pt` = epoch with the highest validation weighted F1 |
| Batch size | 2 |

Each model is trained in two steps:

- **Head step** (`--mode head`): pretrained or aligned encoders are frozen. The remaining parts (decoder, fusion, any new temporal encoder) are trained.
- **Full step** (`--mode full --init-ckpt <head best.pt>`): every weight is fine-tuned, starting from the head step's best checkpoint.

Phases 1 and 2 have no pretrained encoder. Their head step trains the decoder on top of a frozen, randomly initialised encoder, and the full step then trains everything from that checkpoint. The two-step schedule is kept so every phase is trained the same way.

---

## 5. Phase 1: U-TAE

U-TAE (Garnot & Landrieu, 2021) encodes each date with a shared CNN, combines dates with a lightweight temporal attention encoder (L-TAE), and decodes with a U-Net. In Phase 1, S1 and S2 are stacked as 12 channels per date. Encoder widths are `[64, 64, 64, 128]`; L-TAE uses `d_model = 256` and 16 heads.

| Run | Head script | Full script |
|---|---|---|
| S1 + S2 (12 channels) | `train.sbatch` | `train_full.sbatch` |
| S2 only (`--modality s2`) | `train_s2_head.sbatch` | `train_s2_full.sbatch` |
| S1 only (`--modality s1`) | `train_s1_head.sbatch` | `train_s1_full.sbatch` |

```bash
python -m multisenge_utae.train --index multisenge_seg/artifacts/patch_index.json \
  --num-classes 6 --mode head --epochs 80 --batch-size 2 \
  --out-dir multisenge_utae/checkpoints/run_c6_head_v0

python -m multisenge_utae.train --index multisenge_seg/artifacts/patch_index.json \
  --num-classes 6 --mode full --init-ckpt multisenge_utae/checkpoints/run_c6_head_v0/best.pt \
  --epochs 80 --batch-size 2 --out-dir multisenge_utae/checkpoints/run_c6_full_v0
```

---

## 6. Phase 2: MA-UTAE

MA-UTAE (modality-aware U-TAE) gives S2 and S1 their own encoder and L-TAE. Their features are fused at each scale, then one decoder predicts the mask.

- **Concat fusion:** stack the two feature maps and mix with a 1 × 1 convolution.
- **Gated fusion:** a learned per-pixel gate weights S2 against S1.

| Run | Head script | Full script |
|---|---|---|
| Gated fusion | `train_ma.sbatch` | `train_ma_full.sbatch` |
| Concat fusion | `train_ma_concat_head.sbatch` | `train_ma_concat_full.sbatch` |

---

## 7. Phase 3: CMU with a ViT SAR student

Phases 3 and 4 use a two-stage cross-modal method. The idea is to teach the SAR encoder to produce features that look like the optical features of the same place, and then use those aligned SAR features next to the optical encoder.

```text
Stage 0  Train an S2-only U-TAE (10-class) -> frozen optical teacher
Stage 1  SAR student  --(spatial InfoNCE)-->  teacher's spatial encoder output
Stage 2  [SAR student + S1 L-TAE] + [teacher encoder + S2 L-TAE]
           -> bottleneck fusion -> U-TAE decoder with S2 skip connections -> 6-class mask
```

**Stage 0, optical teacher.** An S2-only U-TAE trained with `train_teacher_s2_head.sbatch`, then `train_teacher_s2_full.sbatch`. The teacher is trained on the 10-class map of the same dataset (`--num-classes 10`). Only its encoder and L-TAE are reused by the 6-class model, so its class count does not reach the 6-class output. Its checkpoint folder is `run_c10_s2_full_v0`.

**Stage 1, alignment** (`train_cmu.py`, `train_cmu.sbatch`).
- Pairs are the same patch on the same date, so the S1 and S2 images show the same ground.
- The teacher's spatial encoder (no L-TAE) is frozen. Both feature maps go through a small projection head to 256 dimensions.
- Loss is a spatial InfoNCE (van den Oord et al., 2018) with temperature 0.07: each SAR location must pick out its own optical location among the others.
- AdamW, learning rate 3e-4, weight decay 0.05, cosine schedule, up to 160 epochs.
- The student kept is the epoch with the best validation retrieval accuracy (`student_best.pt`), with early stopping after 20 epochs without improvement. `train_cmu_resume.sbatch` continues a run that hit the cluster time limit.

**Stage 2, segmentation** (`train_cmu_vit.py`). The SAR student gets a new L-TAE. Its bottleneck map is resized to the optical bottleneck and fused with it. The decoder only uses optical skip connections. In the head step the optical encoder, the optical L-TAE and the SAR student are frozen.

| Run | Head script | Full script |
|---|---|---|
| ViT student, concat fusion | `train_cmu_vit_c6_head.sbatch` | `train_cmu_vit_c6_full.sbatch` |
| ViT student, gated fusion | `train_cmu_vit_c6_gated_head.sbatch` | `train_cmu_vit_c6_gated_full.sbatch` |

The ViT-B/16 student (`models/s1_vit.py`) starts from ImageNet weights, with the patch embedding changed to 2 input channels and position embeddings resized to the 256 × 256 input.

---

## 8. Phase 4: CMU with ConvNeXt and U-TAE SAR students

Phase 4 keeps the CMU recipe from Phase 3 and changes the SAR student. Fusion is concat.

**ConvNeXt-Tiny student** (`models/s1_convnext.py`). ImageNet-pretrained, cut at its 32 × 32 stage so the map matches the optical bottleneck grid. This run uses a GELU optical teacher.

| Step | Script |
|---|---|
| Stage 0, GELU S2 teacher | `train_teacher_s2_gelu_head.sbatch`, `train_teacher_s2_gelu_full.sbatch` |
| Stage 1 | `train_cmu_convnext_gelu.sbatch` (resume: `train_cmu_convnext_gelu_resume.sbatch`) |
| Stage 2 | `train_cmu_convnext_c6_head.sbatch`, `train_cmu_convnext_c6_full.sbatch` |

**U-TAE SAR student, our best model** (`models/s1_utae.py`). The SAR encoder has the same architecture and widths as the optical U-TAE encoder, takes 2 channels, and starts from random weights. Its map is 128 channels at 32 × 32, the same shape as the teacher, so no resizing is needed in Stage 1. This run uses the ReLU optical teacher from Phase 3.

| Step | Script |
|---|---|
| Stage 1 | `train_cmu_utae_relu.sbatch` |
| Stage 2 | `train_cmu_utae_c6_head.sbatch`, `train_cmu_utae_c6_full.sbatch` |

```bash
# Stage 1
python -m multisenge_utae.train_cmu --index multisenge_seg/artifacts/patch_index.json \
  --teacher-ckpt multisenge_utae/checkpoints/run_c10_s2_full_v0/best.pt \
  --student utae --epochs 160 --batch-size 2 --lr 3e-4 --temperature 0.07 --proj-dim 256 \
  --patience 20 --seed 42 --out-dir multisenge_utae/checkpoints/cmu_s1_utae_relu_v0

# Stage 2, head step
python -m multisenge_utae.train_cmu_vit --index multisenge_seg/artifacts/patch_index.json \
  --num-classes 6 --mode head --fusion concat --student utae --activation relu --seed 42 \
  --student-ckpt multisenge_utae/checkpoints/cmu_s1_utae_relu_v0/student_best.pt \
  --s2-ckpt multisenge_utae/checkpoints/run_c10_s2_full_v0/best.pt \
  --epochs 80 --batch-size 2 --patience 20 --out-dir multisenge_utae/checkpoints/cmu_utae_c6_head_v0

# Stage 2, full step
python -m multisenge_utae.train_cmu_vit --index multisenge_seg/artifacts/patch_index.json \
  --num-classes 6 --mode full --fusion concat --student utae --activation relu --seed 42 \
  --init-ckpt multisenge_utae/checkpoints/cmu_utae_c6_head_v0/best.pt \
  --epochs 80 --batch-size 2 --patience 20 --out-dir multisenge_utae/checkpoints/cmu_utae_c6_full_v0
```

### Seed repeats

To report a mean and standard deviation, the whole U-TAE student chain is repeated with seeds 43 to 46. Each seed retrains the optical teacher, Stage 1 and Stage 2, and writes to `*_s{SEED}_v0` folders. Seed 42 is the main run above.

| Step | Script (set `SEED=43` .. `46`) |
|---|---|
| Stage 0 teacher | `train_teacher_s2_head_seed.sbatch`, `train_teacher_s2_full_seed.sbatch` |
| Stage 1 | `train_cmu_utae_relu_seed.sbatch` |
| Stage 2 | `train_cmu_utae_c6_head_seed.sbatch`, `train_cmu_utae_c6_full_seed.sbatch` |
| Test | `eval_cmu_utae_c6_seed.sbatch` (`STEP=head` or `STEP=full`) |

---

## 9. Evaluation and metrics

Every trainer evaluates a checkpoint on the test tile 31UEQ with `--eval-ckpt <best.pt> --eval-split test`. It writes `test_metrics.json`, and `export_notes.py` turns that into a Markdown table.

| Model | Evaluate with | Job script |
|---|---|---|
| Phase 1 U-TAE | `multisenge_utae.train` | `eval.sbatch` |
| Phase 2 MA-UTAE | `multisenge_utae.train_ma --num-classes 6` | (run directly) |
| Phases 3 and 4 CMU | `multisenge_utae.train_cmu_vit` | `eval_cmu_vit.sbatch` (set `CKPT`, `OUT`, `NUM_CLASSES=6`) |

```bash
python -m multisenge_utae.train_cmu_vit --index multisenge_seg/artifacts/patch_index.json \
  --eval-ckpt multisenge_utae/checkpoints/cmu_utae_c6_full_v0/best.pt --eval-split test \
  --num-classes 6 --fusion concat --student utae --activation relu \
  --batch-size 2 --out-dir multisenge_utae/results/cmu_utae/cmu_utae_c6_full_v0
```

Metrics are computed from one confusion matrix over all labelled test pixels (`multisenge_seg/metrics.py`), matching Table 5 and 6 of the baseline paper:

- **Weighted F1** (headline): per-class F1 weighted by class pixel count.
- **Cohen's kappa:** agreement corrected for chance.
- **Mean F1:** unweighted average over the 6 classes. This shows how well the five small urban classes are handled, since "non-urban" covers about 95 % of pixels.
- Per-class precision, recall, specificity and F1, accuracy, and the confusion matrix are also saved.

---

## 10. Notes for reviewers

- **Job scripts target the PARAM Rudra cluster.** Each `.sbatch` file has a hard-coded `cd` to the project folder, `#SBATCH -o/-e` log paths, and `module load MLDL/Pytorch-gpu`. Change these three things to run elsewhere. The Python commands inside are the part that matters.
- **Checkpoint paths in the scripts** are passed through environment variables (`TEACHER`, `STUDENT`, `S2`, `HEAD`, `CKPT`, `OUT`) with defaults pointing at `multisenge_utae/checkpoints/...`.
- **Scripts refuse to overwrite.** Most training scripts stop if the output folder already holds `last.pt`, so a finished run cannot be overwritten by mistake.
- **Class count.** Every segmentation run uses `--num-classes 6` and the default weighted cross-entropy. The only `--num-classes 10` jobs are the `train_teacher_s2_*` scripts (see Phase 3, Stage 0). The trainers also accept 10 classes and `--loss ce_dice|ce_gdl`; those options are not used here.
- **Where to start reading:** `multisenge_seg/dataset.py` for the data, `multisenge_utae/models/cmu.py` for the alignment loss, `multisenge_utae/models/cmu_vit_utae.py` for the fused model, and `multisenge_utae/train_cmu_vit.py` for the training loop.

---

## 11. References

- R. Wenger, A. Puissant, J. Weber, L. Idoumghar, G. Forestier. *MultiSenGE: A multimodal and multitemporal benchmark dataset for land use/land cover remote sensing applications.* ISPRS Annals, V-3-2022, 635–640, 2022. <https://doi.org/10.5194/isprs-annals-V-3-2022-635-2022>
- R. Wenger, A. Puissant, J. Weber, L. Idoumghar, G. Forestier. *Multimodal and multitemporal land use/land cover semantic segmentation on Sentinel-1 and Sentinel-2 imagery: an application on a MultiSenGE dataset.* Remote Sensing 15(1):151, 2023. <https://doi.org/10.3390/rs15010151>
- V. Sainte Fare Garnot, L. Landrieu. *Panoptic segmentation of satellite image time series with convolutional temporal attention networks.* ICCV 2021. Code: <https://github.com/VSainteuf/utae-paps>
- A. van den Oord, Y. Li, O. Vinyals. *Representation learning with contrastive predictive coding.* arXiv:1807.03748, 2018.
- R. Girdhar et al. *ImageBind: One embedding space to bind them all.* CVPR 2023.
