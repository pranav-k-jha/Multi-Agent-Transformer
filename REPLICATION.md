# Multi-Agent Transformer – Replication Study

## Overview

This project was carried out as part of the Foundations of Multiagent Systems course at Western University.

The project focuses on reproducing some of the results from the paper *Multi-Agent Reinforcement Learning is a Sequence Modeling Problem*, published at NeurIPS 2022.

The main goal was to compare the performance of MAT and MAT-Dec on the Multi-Agent MuJoCo HalfCheetah-v2 environment. Another goal was to see whether the original implementation could run on modern GPU hardware.

## Original Implementation

- Original repository: https://github.com/PKU-MARL/Multi-Agent-Transformer
- Original commit: `be3ff49c8264d454c1fe2c41582aa2bfc98498c8`

The implementation provided by the authors was used for this replication. Some changes were made to the software dependencies to run the implementation on the NVIDIA RTX 5080 GPU.

## Hardware and Software

The following hardware and software were used for both experiments.

| Component | Version / Configuration |
|---|---|
| GPU | NVIDIA RTX 5080 |
| Operating system | Ubuntu 22.04 (WSL2) |
| Python | 3.9.25 |
| PyTorch | 2.7.0+cu128 |
| CUDA (PyTorch build) | 12.8 |
| Torchvision | 0.22.0+cu128 |
| NumPy | 1.22.4 |
| Gym | 0.12.4 |
| MuJoCo | 2.1.0 |
| mujoco-py | 2.1.2.14 |

The software dependencies and installed package versions are available in the following files:

- `requirements-mat5080.txt`
- `environment-mat5080.yml`
- `installed-packages-mat5080.txt`

## Experimental Settings

Both MAT and MAT-Dec were trained using the same main training settings. The HalfCheetah robot consists of six agents, each controlling one action dimension of the robot.

| Parameter | Value |
|---|---|
| Environment | HalfCheetah-v2 |
| Agent configuration | 6x1 |
| Random seed | 1 |
| Total environment steps per algorithm | 10,000,000 |
| Number of training updates | 2,500 |
| Parallel environments | 40 |
| Rollout length | 100 |
| Number of training threads | 16 |
| Number of mini-batches | 40 |
| PPO epochs | 10 |
| PPO clipping parameter | 0.05 |
| Actor learning rate | 0.00005 |
| Critic learning rate | 0.00005 |
| Entropy coefficient | 0.001 |
| Maximum gradient norm | 0.5 |
| Evaluation interval | 25 updates |
| Evaluation episode target | 5 |
| Disabled joints | None |

## Running the Experiments

After setting up MuJoCo and the required software environment, the experiments can be run using the following commands.

Activate the Conda environment and go to the scripts directory:

```bash
conda activate mat5080
cd mat/scripts
```

For MAT:

```bash
sh train_mujoco_replication.sh
```

For MAT-Dec:

```bash
sh train_mujoco_matdec.sh
```

The MAT replication script was prepared from the original training script with the experiment name changed to match this replication.

## Results

Both algorithms were trained for 10 million environment steps. The following table compares the rewards obtained from both experiments.

| Reward metric | MAT | MAT-Dec |
|---|---:|---:|
| Final training episode reward | 8200.825 | 5741.022 |
| Highest training episode reward | 8292.379 | 5984.983 |
| Mean training reward (last 10%) | 8077.267 | 5772.105 |
| Final evaluation episode reward | 8724.147 | 6550.159 |
| Highest evaluation episode reward | 9111.576 | 6550.159 |
| Mean evaluation reward (last 10%) | 8899.372 | 6247.207 |
| Final average step reward | 7.991 | 5.909 |
| Highest average step reward | 8.740 | 6.213 |
| Mean step reward (last 10%) | 6.728 | 4.983 |

The mean rewards for the last 10% were calculated using the recorded reward values from 9 million environment steps onwards.

MAT achieved higher training and evaluation rewards than MAT-Dec. The mean evaluation reward of MAT over the final one million training steps was 42.45% higher than that of MAT-Dec.

## Learning Curves

The following figure shows the comparison between MAT and MAT-Dec based on the results obtained in this replication.

![MAT and MAT-Dec comparison](results/mujoco/HalfCheetah-v2/MAT_vs_MATDec_comparison.png)

## Saved Results

The `results/` directory contains the recorded reward values, learning curves and final trained model checkpoints for both MAT and MAT-Dec.

## Limitations

Both experiments were performed using a single random seed. Future experiments could use multiple random seeds to evaluate the consistency of the results.

This study was limited to the HalfCheetah environment with six agents. Future experiments could compare both algorithms in other environments and with different numbers of agents.

The exact reward values differ from those reported in the original paper. However, the overall finding remains the same, in other words, MAT performs better than MAT-Dec.

## Reference

Wen et al., *Multi-Agent Reinforcement Learning is a Sequence Modeling Problem*, NeurIPS 2022.

https://proceedings.neurips.cc/paper_files/paper/2022/hash/69413f87e5a34897cd010ca698097d0a-Abstract-Conference.html