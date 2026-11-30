# WestLCFS

Official code repository for **"Geometry-Constrained Causal Transformer for Rapid LCFS Reconstruction from Magnetic Coil Currents on WEST"**.

- **Paper:** Geometry-Constrained Causal Transformer for Rapid LCFS Reconstruction from Magnetic Coil Currents on WEST
- **Dataset:** WEST Campaign C7 (`#57269`–`#58693`; 745 filtered discharges split chronologically into 596 train / 76 validation / 73 test)
- **Main Model:** `configs/experiment/wreg_13ch_ft_huber.yml` (6-layer causal Transformer, time-aware RoPE, 32-ray anchor-indexed representation, differentiable 4-region wall contact head)

## Repository Structure

```text
WestLCFS/
├── configs/
│   ├── data.yml                     # Dataset selection, S0-S8 quality filters, and NpzGeom build settings
│   ├── split_c7.json                # Frozen Campaign C7 chronological split (596 / 76 / 73)
│   ├── west_geom/nice/              # WEST NICE machine geometry (coils, limiter, passive structures, vessel)
│   ├── model/                       # Model architectures (11 YAML specs)
│   └── experiment/                  # Training schedules for main model, Table A1, and Table B1 (27 YAML specs)
├── src/
│   ├── data/                        # Raw readers, flat-top selection, merge, S0-S8 filtering, NpzGeom builder
│   └── model/                       # Transformer/MLP/LSTM backbones, ContactRegionHead, GmagLoss, metrics
├── tools/                           # Antenna prep, multi-seed evaluation, TensorRT benchmark, table/figure scripts
├── prepare_data.py                  # Data preprocessing CLI (select, merge, build, all)
├── train.py                         # Multi-GPU DDP training CLI
├── evaluate.py                      # Test-set evaluation CLI
└── requirements.txt                 # Python dependencies
```

## Environment Setup

Install the core Python dependencies in your PyTorch environment (e.g., conda `torch`):

```bash
pip install -r requirements.txt
```

Figure 2 (`tools/plot_lcfs_pipeline.py`) also requires `rsvg-convert` (`librsvg2-bin` / `librsvg`) on `PATH` for SVG-to-PDF conversion. TensorRT benchmarking (`tools/bench_tensorrt_latency.py`) requires `tensorrt` and `torch-tensorrt`.

## 1. Dataset Layout & Preprocessing

Raw and processed data live under `ProjDB/datasets/` (symlinked or placed under `ProjDB/`):

- `ProjDB/datasets/DCSHeating/`: raw WEST DCS archives (`DCS_archive_<shot>.mat`)
- `ProjDB/datasets/GMagH5/`: raw VacTH/GMAG equilibrium files (`<shot>.h5`)
- `ProjDB/datasets/Antenna/`: IMAS mobile-limiter traces (`<shot>.h5`)
- `ProjDB/datasets/AntennaOffset/`: `gmag_poslpa_c7.h5` (fetched on CEAP via `tools/fetch_gmag_poslpa.py`) and `antenna_gmag_offset.csv`

Run the three preprocessing stages (`select` -> `merge` -> `build`) to generate `ProjDB/datasets/NpzGeom/` and `meta.json` (Table 2 counts):

```bash
python prepare_data.py all --workers 16
```

To recompute `ProjDB/datasets/AntennaOffset/antenna_gmag_offset.csv` from `NpzGeom` and `gmag_poslpa_c7.h5`:

```bash
python tools/antenna_gmag_offset.py
```

## 2. Training

All experiments use 3 random seeds (`0, 1, 2`) and global batch size `16` (`4` per GPU across `4` GPUs).

### Main Model (Two-Stage Schedule)

```bash
# Stage 1: MSE pre-training (80 epochs, peak LR 1e-4)
torchrun --nproc_per_node=4 train.py configs/experiment/wreg_13ch_mse.yml

# Stage 2: Huber (delta = 10 mm) + symmetric Chamfer fine-tuning (30 epochs, peak LR 3e-5)
torchrun --nproc_per_node=4 train.py configs/experiment/wreg_13ch_ft_huber.yml --init-run wreg_13ch_mse
```

### Comparative Benchmarks (Appendix A, Table A1)

```bash
# 360-ray (geometric centroid)
torchrun --nproc_per_node=4 train.py configs/experiment/ray360_geom_13ch_mse.yml
torchrun --nproc_per_node=4 train.py configs/experiment/ray360_geom_13ch_ft_huber.yml --init-run ray360_geom_13ch_mse

# 360-ray (VacTH polar origin)
torchrun --nproc_per_node=4 train.py configs/experiment/ray360_pole_13ch_mse.yml
torchrun --nproc_per_node=4 train.py configs/experiment/ray360_pole_13ch_ft_huber.yml --init-run ray360_pole_13ch_mse

# Parameter-matched Snapshot ResMLP & Causal LSTM
torchrun --nproc_per_node=4 train.py configs/experiment/wreg_13ch_mlp_mse.yml
torchrun --nproc_per_node=4 train.py configs/experiment/wreg_13ch_mlp_ft_huber.yml --init-run wreg_13ch_mlp_mse
torchrun --nproc_per_node=4 train.py configs/experiment/wreg_13ch_lstm_mse.yml
torchrun --nproc_per_node=4 train.py configs/experiment/wreg_13ch_lstm_ft_huber.yml --init-run wreg_13ch_lstm_mse
```

### Factorial Ablations (Appendix B, Table B1)

Run the $3 \times 3 \times 2$ grid over contact head (`uncon`, `snap5`, `wreg`), loss (`mse`, `huber`, `ft_huber` initialized from `<head>_<ch>_mse`), and input channel set (`12ch` external-only vs. `13ch` with $\beta_{\mathrm{p}} + l_{\mathrm{i}}/2$):

```bash
for head in uncon snap5 wreg; do
  for ch in 12ch 13ch; do
    torchrun --nproc_per_node=4 train.py configs/experiment/${head}_${ch}_mse.yml
    torchrun --nproc_per_node=4 train.py configs/experiment/${head}_${ch}_huber.yml
    torchrun --nproc_per_node=4 train.py configs/experiment/${head}_${ch}_ft_huber.yml --init-run ${head}_${ch}_mse
  done
done
```

## 3. Evaluation & Reproducing Paper Tables and Figures

### Per-Run Evaluation (`per_shot.csv`, Pearson `r`, 4-Region Contact Breakdown)

```bash
python tools/eval_run.py wreg_13ch_ft_huber --device cuda --workers 8
```

Run `tools/eval_run.py` on any trained run from Table A1 or Table B1, then aggregate all tables:

```bash
# Table 4 metrics & prediction cache for Figures 5 and 6
python tools/compute_table4_metrics.py --run wreg_13ch_ft_huber --device cuda \
  --save-cache ProjDB/analysis/test_preds/wreg_13ch_ft_huber

# Table 5 TensorRT + CUDA Graph latency benchmark
python tools/bench_tensorrt_latency.py --artifact ProjDB/runs/wreg_13ch_ft_huber/s1/artifact.pt

# Print & export summary tables (Tables 2, 4, 5, A1, B1)
python tools/summarize_tables.py
```

### Generating Paper Figures (`ProjDB/paper/figs/`)

| Figure | Description | Command |
|---|---|---|
| Figure 1 | Train / Val / Test topology & wall-contact distribution | `python tools/plot_split_topology_distribution.py` |
| Figure 2 | Anchor-indexed 32-ray LCFS workflow (`#58296`, `t = 20.0 s`) | `python tools/plot_lcfs_pipeline.py` |
| Figure 3 | Causal Transformer & 4-region wall head architecture | `python tools/plot_model_architecture.py` |
| Figure 4 | Case-study reconstructions (`#58317`, `#58412`) | `python tools/export_case_studies.py --device cuda && python tools/plot_case_studies.py` |
| Figure 5 | Binned MAE vs. true value across 8 shape parameters | `python tools/plot_mae_vs_true.py` |
| Figure 6 | Cross-chamber wall-contact flip cases | `python tools/plot_wall_contact_cases.py` |
