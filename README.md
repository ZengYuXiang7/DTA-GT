# DTA-GT: Direction- and Topology-Aware Graph Transformer for Neural Network Representation Learning

<p align="center">
  <a href="https://github.com/ZengYuXiang7/DTA-GT"><img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github" alt="GitHub code"></a>
  <a href="https://neurips.cc/virtual/2026/poster/153021"><img src="https://img.shields.io/badge/NeurIPS-2026%20Accepted-b31b1b" alt="NeurIPS 2026 Accepted"></a>
  <img src="https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10–3.12">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#-method-at-a-glance">Overview</a> · <a href="#datasets">Datasets</a> · <a href="#reproduction">Reproduce</a> · <a href="#citation">Citation</a>
</p>

> 🎉 **DTA-GT was accepted at NeurIPS 2026.**

📄 **Paper** · [DTA-GT: Direction- and Topology-Aware Graph Transformer for Neural Network Representation Learning](https://neurips.cc/virtual/2026/poster/153021)

👥 **Authors** · Yuxiang Zeng, Kun Xie, Yang Wang, Jigang Wen, Xiaocan Li, Guangxing Zhang, Gaogang Xie, and Jiannong Cao

DTA-GT is a PyTorch model for predicting the accuracy and inference latency of neural architectures. It represents each architecture as a directed acyclic graph so that its predictions can account for the direction of computation and dependencies between operations.

## 🖼️ Method at a glance

![DTA-GT framework showing direction-aware node initialization, spectral encoding, structural attention, and feature updates](https://zengyuxiang7.github.io/assets/dta-gt-framework.svg?v=20261107)

DTA-GT preserves edge direction across four stages: topology-aware node initialization, magnetic Laplacian positional encoding, direction-dual structural attention, and a direction-sensitive mixture-of-experts feed-forward network.

Node initialization embeds five attributes independently: operation type, in-degree, out-degree, forward depth, and reverse depth. Forward depth is the longest directed path from an input to the node. Reverse depth is the longest directed path from the node to an output.

## Project structure

| Path | Purpose |
| --- | --- |
| `main.py` | Training and evaluation entry point |
| `preprocessing/` and `generate_data.py` | Benchmark export and training tensor generation |
| `datasets/` | NAS-Bench data loading, graph features, and batching |
| `models/dta_gt.py` | Main DTA-GT implementation |
| `models/ablation/` | Ablations and control models |
| `scripts/` | Accuracy and latency experiment launchers |

## Quick start

Train DTA-GT on NAS-Bench-201 for latency prediction using the paper's settings and a budget of 156 architectures. Use a CUDA GPU and Python 3.10–3.12 for the setup below.

### 1. Set up the environment

```bash
git clone https://github.com/ZengYuXiang7/DTA-GT.git
cd DTA-GT
python3 -m venv .venv
source .venv/bin/activate
```

Install the CUDA-enabled PyTorch 2.4.0 and matching torchvision wheels for your CUDA version using the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v240). Then install the remaining dependencies:

```bash
python -m pip install "numpy<2" scipy timm tqdm matplotlib
```

### 2. Prepare NAS-Bench-201

Download the NAS-Bench-201 file listed under [Datasets](#datasets) and place it at the path shown there. From the repository root, export the benchmark to JSON and generate the training tensors:

```bash
python preprocessing/gen_json_201.py
python generate_data.py --dataset nasbench201
```

### 3. Train DTA-GT

```bash
python main.py \
  --model dta-gt \
  --dataset nasbench201 \
  --predict_target latency \
  --percent 156 \
  --rounds 5 \
  --epochs 3000 \
  --patience 100 \
  --selection_metric tau \
  --device cuda \
  --graph_readout att \
  --pe_k 4 \
  --warmup_step 0.10 \
  --lambda_rank 0.2 \
  --use_aux_loss 1
```

Each round uses a different seed. Training stops early based on validation Kendall's τ, and evaluation uses the checkpoint with the highest validation τ. Run summaries and per-round histories are written under `results/nasbench201/dta-gt/<timestamp>/`.

## Datasets

Place the following files under `data/` using the paths shown below.

| Data | Download | Path |
| --- | --- | --- |
| NAS-Bench-101 benchmark | [Google Cloud Storage](https://storage.googleapis.com/nasbench/nasbench_full.tfrecord) | `data/nasbench101/nasbench_full.tfrecord` |
| NAS-Bench-101 latency measured on RTX 4090 | Public download pending | `data/nasbench101/nasbench101_latency.csv` |
| NAS-Bench-201 v1.1 benchmark with latency labels | [Google Drive](https://drive.google.com/file/d/16Y0UwGisiouVRxW-W5hEtbxmcHw_0hF_/view) | `data/nasbench201/NAS-Bench-201-v1_1-096897.pth` |

For NAS-Bench-101, install TensorFlow before exporting the TFRecord. The exporter joins the measured latency CSV by architecture hash and expects the header `hash,latency_mean_ms` for both prediction targets.

```bash
python preprocessing/gen_json_101.py
python generate_data.py --dataset nasbench101
```

For NAS-Bench-201, use the [preprocessing commands above](#2-prepare-nas-bench-201). Both pipelines generate `all_<dataset>.meta.pt` and the accompanying training tensors in `data/<dataset>/`.

## Reproduction

After preparing the corresponding benchmark, run a launcher from the repository root with `bash` and its path below.

| Benchmark | Target | Training architectures (paper) | Configuration |
| --- | --- | --- | --- |
| NAS-Bench-101 | Accuracy | 100, 172, 424, 4,236 | [`scripts/run_ours101_acc.sh`](scripts/run_ours101_acc.sh) |
| NAS-Bench-101 | Latency | 100, 172, 424, 4,236 | [`scripts/run_ours101_latency.sh`](scripts/run_ours101_latency.sh) |
| NAS-Bench-201 | Accuracy | 156, 469, 781, 1,563 | [`scripts/run_ours201_acc.sh`](scripts/run_ours201_acc.sh) |
| NAS-Bench-201 | Latency | 156, 469, 781, 1,563 | [`scripts/run_ours201_latency.sh`](scripts/run_ours201_latency.sh) |

| Setting | Value and command-line options |
| --- | --- |
| Training budget | `--percent` takes the number of training architectures in the table above |
| Repetitions and stopping | `--rounds 5 --epochs 3000 --patience 100 --selection_metric tau` |
| Optimizer | `--opt adamw --batch_size 128 --lr 1e-4 --weight_decay 0.01` with `--warmup_step 0.10` and cosine decay |
| Architecture | `--d_model 180 --gcn_layers 10 --pe_k 4 --graph_readout att`. The main model uses magnetic potential q = 0.25 |
| Loss | `--lambda_mse 1.0 --lambda_rank 0.2 --use_aux_loss 1`, with auxiliary weight 0.001 |

Run summaries, logs, and checkpoints are written under `results/<dataset>/dta-gt/<timestamp>/`.

For each seed, the training and validation sets are disjoint. The validation set contains 1,024 architectures, and final evaluation scores the complete benchmark.

## Citation

```bibtex
@misc{zeng2026dtagt,
  title         = {{DTA-GT}: Direction- and Topology-Aware Graph Transformer
                   for Neural Network Representation Learning},
  author        = {Zeng, Yuxiang and Xie, Kun and Wang, Yang and Wen, Jigang
                   and Li, Xiaocan and Zhang, Guangxing and Xie, Gaogang
                   and Cao, Jiannong},
  year          = {2026},
  eprint        = {2610.16822},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2610.16822}
}
```
