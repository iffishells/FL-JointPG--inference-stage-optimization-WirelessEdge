# Federated Split Learning with Joint Personalization–Generalization (SplitGP) — PyTorch re-implementation

An independent PyTorch re-implementation of **SplitGP**, the federated split learning method from:

> D.-J. Han, D.-Y. Kim, M. Choi, D. Nickel, J. Moon, M. Chiang and C. G. Brinton,
> "Federated Split Learning With Joint Personalization-Generalization for Inference-Stage Optimization in Wireless Edge Networks,"
> *IEEE Transactions on Mobile Computing*, vol. 23, no. 6, pp. 7048–7065, 2024.
> [doi:10.1109/TMC.2023.3331690](https://doi.org/10.1109/TMC.2023.3331690) · [arXiv:2212.08343](https://arxiv.org/abs/2212.08343)

This is not the authors' official code. It was written to study and reproduce the method's behaviour,
as part of my graduate research on federated split learning at the
[Wireless Intelligent Networks Lab](https://sites.google.com/view/minseokchoi), Kyung Hee University.

## The idea

In SplitGP, each client's model is split in two:

- **Client side (φ + κ):** a feature extractor φ and a small auxiliary classifier κ, trained on the client's
  own data to give a **personalized** model that answers most queries on-device.
- **Server side (θ):** the remaining layers, trained across all clients for a **generalized** model.

At inference, a client classifies a sample locally and **offloads it to the server only when its prediction
is uncertain** (prediction entropy above a threshold E<sub>th</sub>). The personalization weight λ trades off
how strongly the client model fits local data against how well the server model generalizes; λ = 0 gives
the multi-exit baseline.

## What is implemented

| Method (`--method`) | Description |
|---|---|
| `splitgp` | SplitGP: client φ + κ, server θ, joint loss weighted by γ and λ, entropy-based selective offloading |
| `multi-exit` | SplitGP with λ = 0 |
| `personalized` | Each client trains a full model locally |
| `fedavg` | Global full model trained with FedAvg |
| `all` | Runs all four for comparison |

- **Data:** MNIST, Fashion-MNIST and CIFAR-10, split across clients with shard-based non-IID partitioning.
- **Models:** a VGG-11 backbone for all three datasets (`code/split_gp.py`), split into φ / θ at a configurable
  layer (`--split_index`); `code/main.py` runs a compact comparison with a small CNN on MNIST.
- **Evaluation:** test accuracy as a function of *p*, the fraction of test samples drawn from outside a client's
  local distribution, written to CSV and plotted.

## Running

```bash
pip install -r requirements.txt

# SplitGP vs. baselines on CIFAR-10 (VGG-11)
python code/split_gp.py --dataset CIFAR10 --method all \
    --clients 50 --rounds 100 --lambda-splitgp 0.2 --gamma 0.5 --eth 0.5 --gpu 0
```

Main options: `--dataset {MNIST,FMNIST,CIFAR10}`, `--clients`, `--shards`, `--rounds`, `--local-epochs`,
`--batch-size`, `--lr`, `--gamma`, `--lambda-splitgp`, `--eth`, `--split_index`, `--small-classifier`
(smaller FC layers for small GPUs), `--seed`. Run `python code/split_gp.py --help` for the full list.

### Analysis scripts

| Script | Purpose |
|---|---|
| `code/analyze_lambda_sweep.py` | Effect of λ on accuracy vs. *p* across a sweep (`--base_folder results/...`) |
| `code/plot_lambda_effect.py`, `code/visualize_lambda_effect.py` | λ plots |
| `code/plot_eth_effect.py` | Effect of the entropy threshold E<sub>th</sub> |
| `code/assemble_results_table.py` | Collects results into λ × *p* × E<sub>th</sub> tables |
| `code/main.py` | Compact MNIST comparison of personalized FL, FedAvg, multi-exit and SplitGP |

## License

MIT — see [LICENSE](LICENSE).
