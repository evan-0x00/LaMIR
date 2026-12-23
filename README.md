# LaMIR: Deepfake Identity Restoration via Latent Explicit-Identity Masking and Implicit-Identity Completion

Official PyTorch implementation of **LaMIR**, a two-stage passive deepfake identity restoration framework operating in a compact pre-trained Stable Diffusion VAE latent space.

## Project Structure

```text
LaMIR/
├── configs/                 # Dataset, transform, and pretrained model path configs
├── criteria/                # Identity loss (ArcFace), LPIPS, MoCo, and W-norm losses
├── datasets/                # Self-Swap, FaceForensics++, MegaFS, and Celeb-DF-v2 loaders
├── models/                  # Core LaMIR architecture (FME, LICM, IEE, SSE, ICD, StyleGAN2 ops)
│   ├── mask_predictor.py    # Stage 1: Forgery Mask Estimator (FME) training & module
│   ├── midr.py              # Stage 2: Main LaMIR restoration model
│   ├── dtransfer.py         # Latent completion & dynamic feature modulation blocks
│   ├── hfp.py               # High-frequency / feature processing module
│   └── encoders/            # IRSE-50 spatial structure and backbone encoders
├── options/                 # Training and testing CLI argument definitions
├── scripts/                 # Entrypoints for training, testing, inference, and IDSim evaluation
│   ├── train.py             # Stage 2 training loop
│   ├── test.py              # Quantitative evaluation on benchmark datasets
│   ├── inference.py         # Single/batch image restoration inference
│   ├── calc_avg_id_similarity.py      # Average FaceNet IDSim evaluation
│   ├── calc_id_retrieval_with_midr.py # Identity retrieval evaluation
│   └── extract_celebdf_aligned_frames.py # Celeb-DF-v2 frame alignment utility
├── training/                # Coach trainer and Ranger optimizer
├── utils/                   # Visualization, face alignment, and logging utilities
├── requirements.txt
└── .gitignore
```

## Installation

```bash
conda create -n lamir python=3.9 -y
conda activate lamir
pip install -r requirements.txt
```

## Usage

### 1. Stage 1: Train Forgery Mask Estimator (FME)

Update dataset and save paths inside `models/mask_predictor.py`, then run:

```bash
python models/mask_predictor.py
```

### 2. Stage 2: Train LaMIR Restoration Network

```bash
python scripts/train.py --exp_dir ./experiments/lamir_run
```

### 3. Evaluation & Inference

```bash
# Evaluate identity restoration on test sets
python scripts/test.py --help

# Compute average FaceNet IDSim
python scripts/calc_avg_id_similarity.py --help

# Run visual restoration inference
python scripts/inference.py --help
```

## Datasets

Experiments are conducted on publicly available benchmarks (please obtain directly from the original authors):

- **CelebA-HQ** (used to construct same-identity Self-Swap pairs)
- **FaceForensics++ (FF++)**
- **CelebA-MegaFS**
- **Celeb-DF-v2**
