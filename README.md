# Sparse Phased Array Optimization Using Deep Learning

A Python implementation attempting to reproduce the methodology from:

**Paper:** [Sparse Phased Array Optimization Using Deep Learning](https://arxiv.org/abs/2504.17073) (arXiv:2504.17073v1)

**Original Code:** https://github.com/david5010/Optimization-of-Antenna-Arrays

## Overview

This project implements a neural network surrogate model to optimize sparse phased array antenna configurations. The approach replaces expensive cost function evaluations with a fast neural network approximation, enabling gradient-based optimization.

### The Problem

Designing sparse phased arrays requires minimizing grating lobes (unwanted radiation peaks) while maintaining a minimum element spacing. The cost function involves computing array factors over a large wavenumber domain - computationally expensive for optimization.

### The Solution

1. **Generate training data** using the sub-array method
2. **Train a surrogate model** (FNN) to approximate the cost function
3. **Optimize** array configurations using gradient descent through the surrogate

## What We Implemented

### Cost Function (`main.py:108-167`)

Ported from the original repository's `antenna_array_conversion/true_function.py`:

```
Cost = -sum(|AF|^(2p) in main lobe) / sum(|AF|^(2p) outside main lobe)
```

Where:
- `AF(uy, uz) = sum(exp(j*(yn*uy + zn*uz)))` is the array factor
- `p = 4` (power exponent)
- Main lobe defined by scan angle limits

**Parameters from original code:**
- Wavelength: » = 0.1
- Elevation scan: ±10°
- Azimuth scan: ±20°
- Minimum spacing: 0.5»

### Sub-Array Generation (`main.py:170-248`)

Based on Section II.A of the paper:

1. Divide aperture into periodic sub-arrays
2. Each sub-array has different periodicity (2-8») and rotation
3. Combine sub-arrays and enforce minimum spacing
4. Pad to fixed size (1024 elements max)

**Note:** The exact algorithm references [22] in the paper, which we don't have access to. Our implementation is inferred from the paper's description.

### FNN Surrogate Model (`main.py:288-312`)

Architecture matching the paper:
```
Input (2048) ’ Linear(20) ’ ReLU ’ Linear(12) ’ ReLU ’ Linear(1)
```

Input: concatenated (y, z) coordinates, zero-padded to 1024 elements each.

### Training Pipeline (`main.py:327-377`)

- Optimizer: Adam
- Loss: MSE on normalized costs
- Normalization: `cost_scaled = (cost - mean) / std`

Paper specifications:
- 1000 epochs
- Learning rate: 1e-5
- Batch size: 128
- 70k training / 30k test samples

### Optimization with Penalty (`main.py:380-470`)

Gradient descent through the surrogate with spacing penalty:

```
L_total = surrogate(y, z) + epsilon * sum(P_ij)
P_ij = log(1 / (D_ij - theta))  for D_ij < theta + delta
```

Where:
- `epsilon = 12.5` (penalty weight for FNN)
- `theta = 0.5` (minimum spacing in wavelengths)
- `delta = 0.1` (penalty activation threshold)

## What We Understand Can Be Done

### Reproducibility Assessment

| Component | Status | Notes |
|-----------|--------|-------|
| Cost function | Implemented | Ported from original repo |
| Sub-array generation | Implemented | Inferred from paper, may differ from [22] |
| FNN architecture | Implemented | Matches paper specs |
| Training pipeline | Implemented | Matches paper specs |
| Optimization | Implemented | Penalty mechanism included |
| Training data | Not available | Must generate ourselves |

### Key Limitations

1. **Sub-array method uncertainty**: Reference [22] details are unavailable. Our implementation may produce different array distributions than the original.

2. **No reference dataset**: The original repository contains only a data loader class (`datasets/AntDataset.py`), not actual training data.

3. **Computational cost**: Generating 70k samples at ~5 sec/sample = ~97 hours. Requires optimization (vectorization, multiprocessing).

4. **Domain resolution**: We use 215,575 (uy, uz) points. The original resolution is unspecified and may affect results.

### Potential Improvements

1. **Vectorize cost function**: Use NumPy broadcasting to compute array factors for all domain points simultaneously.

2. **Multiprocessing**: Parallelize dataset generation across CPU cores.

3. **GPU acceleration**: Move cost computation to PyTorch for GPU speedup.

4. **Reduce domain**: Lower resolution for faster iteration during development.

### What Reproduction Would Demonstrate

If successful, we should observe:
- Surrogate model accurately predicting cost (low validation MSE)
- Optimization consistently improving arrays (lower cost after optimization)
- Grating lobe levels in the -20 to -30 dB range (as shown in paper figures)

**Exact numerical reproduction is unlikely** without the original training data and precise sub-array generation algorithm.

## Usage

### Installation

```bash
# Requires Python 3.12+
uv sync  # or pip install -e .
```

### Quick Validation Test

```bash
uv run python test_quick.py
```

This runs a small-scale test (100 samples, 10 epochs, 50 optimization iterations) to validate the implementation.

### Full Pipeline

```python
from main import (
    ArrayParams,
    analytic_uy_uz_mapping_quarter,
    generate_dataset,
    FNNSurrogate,
    AntennaDataset,
    train_surrogate,
    optimize_array,
)
from torch.utils.data import DataLoader

# Setup
params = ArrayParams()
uy, uz = analytic_uy_uz_mapping_quarter(
    params.az0_max, params.az0_min,
    params.el0_max, params.el0_min
)
uy, uz = uy * params.k, uz * params.k

# Generate dataset (slow - consider optimizing)
X, costs = generate_dataset(70000, params, uy, uz, seed=42)

# Train surrogate
train_dataset = AntennaDataset(X[:56000], costs[:56000])
val_dataset = AntennaDataset(X[56000:], costs[56000:])
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=128)

model = FNNSurrogate(input_dim=params.max_elements * 2)
history = train_surrogate(model, train_loader, val_loader, n_epochs=1000, lr=1e-5)

# Optimize an array
y_opt, z_opt, opt_history = optimize_array(
    y_init, z_init, model, train_dataset, params,
    n_iterations=500, lr=0.01, use_penalty=True, epsilon=12.5
)
```

## References

1. Original paper: https://arxiv.org/abs/2504.17073
2. Original code: https://github.com/david5010/Optimization-of-Antenna-Arrays
3. Sub-array method: Reference [22] in paper (R. L. Haupt, "Interleaved thinned linear arrays")
