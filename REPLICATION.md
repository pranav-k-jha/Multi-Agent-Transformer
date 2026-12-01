# Multi-Agent Transformer – Replication Study

## Overview

This project focuses on reproducing selected results from the paper *Multi-Agent Reinforcement Learning is a Sequence Modeling Problem*, published at NeurIPS 2022.

The objective is to compare the performance of MAT and MAT-Dec on the Multi-Agent MuJoCo HalfCheetah-v2 environment using modern GPU hardware.

## Original Implementation

- Original repository: https://github.com/PKU-MARL/Multi-Agent-Transformer
- Original commit: `be3ff49c8264d454c1fe2c41582aa2bfc98498c8`

The original MAT implementation was used for this replication. The software dependencies were adapted to support the NVIDIA RTX 5080 GPU.

## Hardware and Software

| Component | Configuration |
|---|---|
| GPU | NVIDIA RTX 5080 |
| Operating system | Ubuntu 22.04 under WSL2 |
| Python | 3.9.25 |
| PyTorch | 2.7.0+cu128 |
| CUDA (PyTorch build) | 12.8 |
| Torchvision | 0.22.0+cu128 |
| NumPy | 1.22.4 |
| Gym | 0.12.4 |
| MuJoCo | 2.1.0 |
| mujoco-py | 2.1.2.14 |

The software environment is documented in:

- `requirements-mat5080.txt`
- `environment-mat5080.yml`
- `installed-packages-mat5080.txt`

## Experimental Settings

Both MAT and MAT-Dec were trained using the same main experimental settings.

| Parameter | Value |
|---|---|
| Environment | HalfCheetah-v2 |
| Agent configuration | 6x1 |
| Random seed | 1 |
| Environment steps | 10,000,000 per algorithm |
| Training updates | 2,500 |
| Parallel environments | 40 |
| PPO epochs | 10 |
| PPO clipping parameter | 0.05 |
| Actor learning rate | 0.00005 |
| Critic learning rate | 0.00005 |

## Training

After setting up the required software environment and MuJoCo, the replication training scripts can be run from the repository root:

```bash
conda activate mat5080
cd mat/scripts

# MAT
sh train_mujoco_replication.sh

# MAT-Dec
sh train_mujoco_matdec.sh
```

## Results

| Reward metric | MAT | MAT-Dec |
|---|---:|---:|
| Final training episode reward | 8200.825 | 5741.022 |
| Highest evaluation reward | 9111.576 | 6550.159 |
| Final evaluation reward | 8724.147 | 6550.159 |
| Mean evaluation reward over the last 1M steps | 8899.372 | 6247.207 |

MAT achieved a 42.45% higher mean evaluation reward than MAT-Dec over the final one million training steps.

## Learning Curves

![MAT and MAT-Dec comparison](results/mujoco/HalfCheetah-v2/MAT_vs_MATDec_comparison.png)

## Saved Results

The `results/` directory contains the recorded reward logs, learning curves, and final model checkpoints for the replication experiments.

## Limitations

Both experiments were performed using a single random seed. Only the HalfCheetah-v2 environment with six agents was considered.

The results reproduce the relative performance reported in the original paper, although the exact numerical reward values differ.

## Reference

Wen et al., "Multi-Agent Reinforcement Learning is a Sequence Modeling Problem," NeurIPS 2022.

https://proceedings.neurips.cc/paper_files/paper/2022/hash/69413f87e5a34897cd010ca698097d0a-Abstract-Conference.html

