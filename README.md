# CUDA-Based Shallow Neural Network Training

> Performance evaluation of a fully GPU-centric parallelization strategy vs. a reference CUDA implementation for shallow neural network training.

---

## Overview

This project implements and benchmarks two CUDA-based parallelization strategies for training a shallow neural network. The reference strategy parallelizes only matrix multiplications, while the proposed **alternative strategy** moves the entire training pipeline onto the GPU — eliminating repeated CPU–GPU data transfers and achieving up to **47× speedup** on large datasets.

Developed as an HPC course project at **ESI (École Nationale Supérieure d'Informatique)**, Algeria — 2CS Computer Systems specialization, 2025/2026.

---

## Network Architecture

- **Input layer**: 32 features  
- **Hidden layer**: 256 neurons + ReLU activation  
- **Output layer**: 1 neuron  
- **Loss function**: Mean Squared Error (MSE)  
- **Optimizer**: SGD (learning rate = 0.002, batch size = 256, 100 epochs)

---

## Strategies

### Reference Strategy
- Parallelizes only matrix multiplication (forward & backward pass)
- Remaining ops (ReLU, weight updates) run on CPU
- Suffers from repeated host↔device transfers and non-coalesced memory access

### Alternative Strategy (Proposed)
- Entire training loop runs on GPU via custom CUDA kernels
- Single upfront GPU memory allocation for all matrices, weights, and gradients
- Custom kernels: `mat_mult`, `relu`, `matrix_subtraction`, `mse`, `batch_extraction`, `weight_update`
- Optional k-dimension tiling in matrix multiplication

---

## Results

| Dataset | Reference (best) | Alternative (best) | Speedup |
|---------|------------------|--------------------|---------|
| Small   | ~0.49 s          | ~0.029 s           | ~16×    |
| Medium  | ~3.10 s          | ~0.13 s            | ~24×    |
| Large   | ~31.36 s         | ~0.25 s            | ~47×    |

*Tested on NVIDIA Tesla T4 (16 GB, Turing, 2560 CUDA cores) via Google Colab.*

---

## Project Structure

```
.
├── reference/          # Reference CUDA implementation
├── alternative/        # Proposed fully GPU-centric implementation
├── datasets/           # CSV datasets (32 features + 1 target)
├── results/            # Execution time tables and plots
└── report/             # Full project report (PDF)
```

---

## Requirements

- CUDA Toolkit 11.x+
- NVIDIA GPU (Compute Capability 7.5+ recommended)
- GCC / nvcc compiler
- OpenMP (for timing via `omp_get_wtime`)

---

## Build & Run

```bash
# Compile reference implementation
nvcc -O2 -Xcompiler -fopenmp -o reference reference/main.cu

# Compile alternative implementation
nvcc -O2 -Xcompiler -fopenmp -o alternative alternative/main.cu

# Run (provide dataset path as argument)
./alternative datasets/large.csv
```

---



Supervised by: **Haichour Amina Selma**
