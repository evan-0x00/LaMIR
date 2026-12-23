# LaMIR: Deepfake Identity Restoration via Latent Explicit-Identity Masking and Implicit-Identity Completion

Official PyTorch implementation of **LaMIR**, a two-stage passive deepfake identity restoration framework operating in a compact pre-trained Stable Diffusion VAE latent space.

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
