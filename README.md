# Molecule Toxicity Prediction: GNN vs. Classical Benchmarks

This repository contains a technical comparative analysis of **Graph Neural Networks (GNNs)** and **Classical Machine Learning** models on the **Tox21** dataset. The goal is to predict molecule toxicity across 12 distinct biological pathways.

---

## Technical Overview

The project implements three GNN architectures and two classical baselines to evaluate how structural "fingerprints" compare to learned graph representations.

* **Classical Models:** Random Forest and XGBoost (using 2048-bit Morgan Fingerprints).
* **GNN Architectures:** GCN, GAT (with multi-head attention), and GIN (Graph Isomorphism Network).
* **Scaffold Splitting:** Ensures the model generalizes to new chemical structures rather than just memorizing seen fragments.

---

## Installation

Run `install_packages.py` file to install required packages.

---

## How to Run the Benchmark

The project uses a CLI-based entry point to configure model parameters on the fly. Execute `src/benchmarks.py` and follow the prompts.
You can also edit `main.py` and use `benchmark_all()` method to create multiple benchmarks.

```python
benchmark_all(
    test_models="12345", # Which models to benchmark: 1. RF, 2. XGB, 3. GCN, 4. GAT, 5. GIN
    hidden_channels=128,
    num_layers=4,
    epochs=50,
    lr=0.001
)
```

1. **Select Models:** You can enter a single digit or multiple (e.g., `345` to test all GNNs).
2. **Hidden Channels:** Defines the width of the GNN layers (Recommended: `128` or `256`).
3. **Layers:** Sets the depth. 2 is standard; 4+ captures larger molecular substructures.
4. **Epochs:** Recommended `50` for quick tests or `100` for convergence.
5. **Learning Rate:** Recommended `0.001` or `0.0002` for GIN stability.

---

## Results Summary

| Model | Configuration | Avg ROC-AUC |
| --- | --- | --- |
| **GIN** | **4 Layers, LR 0.0002** | **0.8443** |
| **Random Forest** | 2048-bit Fingerprint | 0.8066 |
| **GAT** | 4 Layers, Standard | 0.8177 |
| **GCN** | 100 Epochs | 0.8081 |
| **XGBoost** | Standard | 0.7943 |
