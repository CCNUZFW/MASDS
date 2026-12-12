# MASDS: Multi-Path Attention Based Speaker Diarization System for Teacher-Student Interaction Analysis

Official PyTorch implementation and non-audio reproducibility package (**release tag: `MASDS-Systems-v3.0`**, December 2026) accompanying our manuscript submitted to *Systems* (`systems-4683560`).

> **Scope & Privacy Notice:** This repository releases the complete MASDS PyTorch architecture, training/inference pipelines, controlled ablation variants, LibriSpeech mixture preparation script, per-session result tables, evaluation logs, and standalone verification script. Raw CISC classroom audio recordings are withheld under institutional ethics and minor-student privacy protections. Large binary model checkpoints under release tag `MASDS-Systems-v3.0` are available from the corresponding author (`zfwang@ccnu.edu.cn`) upon reasonable request.

---

## Repository Structure

```text
MASDS-Systems/
├── masds/
│   ├── frontend.py            # Offline 80-dim log-Mel, +/-7 splicing (15 frames), 10x subsampling, CMVN (Table 5)
│   ├── encoder.py             # Causal Speech Encoder: 4 Transformer blocks + causal Conv1D (k=3) + L2Norm (Section 3.3)
│   ├── decoder.py             # Dual-Path Attractor Decoder: Attention branch + Direct-mapping bottleneck (Section 3.4)
│   ├── multipath_attn.py      # 4-Path Temporal Attention (Dot/Add/Bilinear/Minus) & MASDS-4Dot control (Section 3.5)
│   ├── model.py               # MASDS model + build_model() factory for all 8 Stage-1/Stage-2 variants
│   ├── loss.py                # Duration-balanced PIT-BCE + auxiliary slot loss L_aux (Section 3.6, Eqs. 27-32)
│   ├── dataset.py             # PyTorch MixtureDataset & collate_mixtures for seed-42 JSONL manifests
│   ├── metrics.py             # Standard NIST DER (FA, MS, SC, T_ref, Eqs. 33-37; 0.0 s collar, skip_overlap=False)
│   └── postprocess.py         # Deterministic 3-step post-processing, Definitions 1-4, and event-level matching
├── train.py                   # Full Algorithm 1 training & epoch-end 1-4 spk validation (plus --smoke_test)
├── infer.py                   # 60-s non-overlapping windowed inference script exporting RTTM segments
├── configs/
│   ├── default.json           # Optimization, post-processing, and dev-clean baseline hyperparameters
│   ├── runs.csv               # Full Run ID registry with 3-seed DERs and convergence logs (Tables 7, 8, 9, 12, 13)
│   └── variants/*.yaml        # Per-variant YAML configs for fseend_s1, ab_base, ab_nompa, ab_4dot, ab_nodm, ab_nodec, ab_now, masds_s2
├── manifests/
│   └── schema.json            # Seed-42 LibriSpeech mixture and energy-VAD frame-labeling schema (Table 2)
├── results/
│   ├── session1_turns.csv     # Exact 79-turn Session 1 +ID sequence matching Figures 6 & 7 one-to-one
│   ├── session1_turns.rttm    # RTTM format of the Session 1 +ID sequence
│   ├── cisc_session_der.csv   # Per-session CISC durations and paired system DERs (Tables 3 & 12)
│   ├── cisc_role_breakdown.csv# Additive Teacher/Student/unmapped FA/MS/SC decomposition (Table 10)
│   ├── cisc_speaker_counts.csv# Window-level speaker-count confusion across 240 windows (Table 11)
│   ├── cisc_interaction_counts.csv # Per-session Ref./Seg./+ID/+Role counts, MAE_s, and matched events (Tables 14 & 15)
│   ├── cisc_missed_events.csv # Event-level duration & cause audit of 49 missed turns and 25 missed episodes
│   └── logs/*.log.txt         # Per-variant evaluation & convergence summaries matching configs/runs.csv
└── scripts/
    ├── prepare_librispeech.py # Standalone seed-42 LibriSpeech 1-4 speaker mixture & label generator
    └── verify_results.py      # Full verification script (PyTorch parameter counts + all tables, logs & Figs. 6-7)
```

---

## Quick Verification

Install dependencies (`pip install -r requirements.txt`) and run:

```bash
# 1. Verify PyTorch parameter counts (Tables 8 & 13), all summary tables, logs, and Figs. 6-7
python scripts/verify_results.py

# 2. Run a synthetic forward/backward smoke test for any ablation variant
python train.py --variant masds_s2 --smoke_test
python train.py --variant ab_4dot --smoke_test
python train.py --variant ab_base --smoke_test
```

## Full Training & Inference Workflow

```bash
# Step 1: Prepare seed-42 LibriSpeech 1-4 speaker mixtures & frame labels
python scripts/prepare_librispeech.py --split_dir /path/to/train-clean-100 --out_dir data/libri --split_name train-clean-100 --seed 42 --write_audio
python scripts/prepare_librispeech.py --split_dir /path/to/train-clean-360 --out_dir data/libri --split_name train-clean-360 --seed 42 --write_audio
python scripts/prepare_librispeech.py --split_dir /path/to/dev-clean       --out_dir data/libri --split_name dev-clean       --seed 42 --write_audio

# Step 2: Train Stage-1 FS-EEND baseline (fseend_s1)
python train.py --variant fseend_s1 --seed 42   --train_manifests data/libri/train-clean-100_seed42.jsonl data/libri/train-clean-360_seed42.jsonl   --dev_manifest data/libri/dev-clean_seed42.jsonl --out_dir outputs/fseend_s1

# Step 3: Train Stage-2 MASDS (masds_s2) or matched Stage-2 controls (ab_base, ab_nompa, ab_4dot, ab_nodm, ab_nodec, ab_now)
python train.py --variant masds_s2 --seed 42   --stage1_ckpt outputs/fseend_s1/fseend_s1_seed42_best.pt   --train_manifests data/libri/train-clean-100_seed42.jsonl data/libri/train-clean-360_seed42.jsonl   --dev_manifest data/libri/dev-clean_seed42.jsonl --out_dir outputs/masds_s2

# Step 4: Run 60-s non-overlapping windowed inference on a 16-kHz mono WAV
python infer.py --wav /path/to/lesson.wav --ckpt outputs/masds_s2/masds_s2_seed42_best.pt --variant masds_s2 --out_rttm outputs/lesson.rttm
```

## Model Variants & Verified Parameter Counts (Tables 8 & 13)

| Run ID | Variant | Parameters | Libri 2-spk (3-seed) | Libri 3-spk (3-seed) | CISC (3-seed) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `fseend_s1` | FS-EEND (Stage-1 baseline, rand. init.) | 5.97 M | 10.68 ± 0.06 | 18.15 ± 0.10 | 17.28 ± 0.09 |
| `ab_base` | FS-EEND (Stage-2 backbone, warm-start) | 5.97 M | 10.66 ± 0.05 | 18.11 ± 0.09 | 17.22 ± 0.08 |
| `ab_nompa` | MASDS w/o multi-path attention | 6.10 M | 10.74 ± 0.06 | 18.86 ± 0.10 | 17.82 ± 0.10 |
| `ab_4dot` | MASDS-4Dot (param-matched 4 dot paths) | 6.48 M | 10.64 ± 0.07 | 18.31 ± 0.10 | -- |
| `ab_nodm` | MASDS w/o direct-mapping branch | 6.35 M | 10.59 ± 0.07 | 18.04 ± 0.09 | 17.07 ± 0.08 |
| `ab_nodec` | MASDS w/o attention in dual-path decoder | 4.25 M | 10.76 ± 0.06 | 18.54 ± 0.10 | 18.46 ± 0.11 |
| `ab_now` | MASDS w/o duration weighting (ω_k = 1) | 6.48 M | 10.70 ± 0.07 | 18.37 ± 0.10 | 17.34 (s42) |
| `masds_s2` | **MASDS (full)** | **6.48 M** | **10.52 ± 0.06** | **17.86 ± 0.09** | **16.83 ± 0.08** |

## Acknowledgments

MASDS builds upon the causal encoder and non-autoregressive attractor formulation of FS-EEND (Liang et al., ICASSP 2024).
