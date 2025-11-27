"""
Sparse Phased Array Optimization Using Deep Learning

Reproduction of: Lu et al., "Sparse Phased Array Optimization Using Deep Learning" (arXiv:2504.17073v1)

This implementation includes:
1. Cost function for antenna array evaluation
2. Sub-array based data generation
3. FNN surrogate model
4. Gradient descent optimization with penalty mechanism
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass
from typing import Tuple, Optional
import matplotlib.pyplot as plt
from tqdm import tqdm


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ArrayParams:
    """Parameters for antenna array configuration."""
    wavelength: float = 0.1  # λ
    k: float = None  # wave number, computed from wavelength
    el0_max: float = 10.0  # elevation scan limit (degrees)
    el0_min: float = -10.0
    az0_max: float = 20.0  # azimuth scan limit (degrees)
    az0_min: float = -20.0
    p: int = 4  # power exponent for cost function
    max_elements: int = 1024  # maximum number of antenna elements
    min_spacing: float = 0.5  # minimum spacing in wavelengths (θ in paper)

    def __post_init__(self):
        self.k = 2 * np.pi / self.wavelength


# =============================================================================
# Cost Function (from repository: antenna_array_conversion/true_function.py)
# =============================================================================

def analytic_uy_uz_mapping_quarter(az0_max: float, az0_min: float,
                                    el0_max: float, el0_min: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate the (uy, uz) domain for antenna array factor evaluation.
    Maps the scan sector to normalized wavenumber coordinates.
    """
    n = int(1e5)

    # Section 1
    uz_sec1 = np.ones(n) * (1 + np.sin(np.deg2rad(np.abs(el0_min))))
    az0 = np.linspace(0, np.abs(az0_min), n)
    uy_sec1 = np.cos(np.deg2rad(el0_min)) * np.sin(np.deg2rad(az0))

    # Section 2
    uz_sec2 = np.linspace(2 * np.sin(np.deg2rad(np.abs(el0_min))),
                          1 + np.sin(np.deg2rad(np.abs(el0_min))), n)
    uy_sec2 = np.sqrt(1 - (uz_sec2 - np.sin(np.deg2rad(np.abs(el0_min))))**2) - \
              np.cos(np.deg2rad(el0_min)) * np.sin(np.deg2rad(az0_min))

    # Section 3
    el0_temp = np.linspace(0, np.abs(el0_min), n)
    uz_sec3 = np.linspace(0, 2 * np.sin(np.deg2rad(np.abs(el0_min))), 2 * n)
    el0_vec = np.zeros(uz_sec3.shape)
    el0_vec[::2] = el0_temp
    el0_vec[1::2] = el0_temp
    uy_sec3 = np.sqrt(1 - (uz_sec3 - np.sin(np.deg2rad(el0_vec)))**2) - \
              np.cos(np.deg2rad(el0_vec)) * np.sin(np.deg2rad(az0_min))

    uy_vec = np.concatenate([uy_sec1, uy_sec2, uy_sec3])
    uz_vec = np.concatenate([uz_sec1, uz_sec2, uz_sec3])

    # Normalize to grid
    n_grid = 500
    duz = np.max(uz_vec) / n_grid
    duy = np.max(uy_vec) / n_grid
    uz_norm, uy_norm = [], []

    for i in range(1, n_grid + 1):
        mask = (uy_vec >= (i - 1) * duy) & (uy_vec <= i * duy)
        if mask.any():
            uzsample_max = np.max(uz_vec[mask])
        else:
            uzsample_max = 0
        a = np.arange(0, uzsample_max + duz, duz)
        uz_norm.extend(a)
        uy_norm.extend(np.ones(len(a)) * duy * (i - 1))

    return np.array(uy_norm), np.array(uz_norm)


def compute_cost(y_ant: np.ndarray, z_ant: np.ndarray,
                 params: ArrayParams, uy: np.ndarray, uz: np.ndarray) -> Tuple[float, float]:
    """
    Compute the cost function for an antenna array configuration.

    Cost = -Σ|AF|^(2p) in main lobe / Σ|AF|^(2p) outside main lobe

    Args:
        y_ant: Y coordinates of antenna elements (in wavelengths)
        z_ant: Z coordinates of antenna elements (in wavelengths)
        params: Array parameters
        uy, uz: Normalized wavenumber domain

    Returns:
        cost: The cost value (more negative = better)
        grating_lobes_db: Grating lobe level in dB
    """
    # Scale coordinates to physical units
    y_phys = y_ant * params.wavelength
    z_phys = z_ant * params.wavelength

    # Compute array factor: AF = Σ exp(j(y_n * uy + z_n * uz))
    AF = np.zeros(uy.shape, dtype=np.complex128)
    for i in range(len(y_phys)):
        AF += np.exp(1j * (y_phys[i] * uy + z_phys[i] * uz))

    # Define main lobe region based on 3dB beamwidth
    uy_3db = params.k * (params.wavelength / max(y_phys)) / 2 * 1.3
    uz_3db = params.k * (params.wavelength / max(z_phys)) / 2 * 1.3

    idx_ml = (uy <= uy_3db) & (uz <= uz_3db)

    ML = AF[idx_ml]
    SLL = AF[~idx_ml]

    # Grating lobe level
    grating_lobes_db = 20 * np.log10(np.abs(np.max(ML)) / np.abs(np.max(SLL)))

    # Cost function (Equation 3 in paper)
    AF_p = np.power(np.abs(AF) ** 2, params.p)
    numerator = np.sum(AF_p[idx_ml])
    denominator = np.sum(AF_p[~idx_ml])

    cost = -numerator / denominator

    return cost, grating_lobes_db


# =============================================================================
# Sub-Array Data Generation
# Based on Section II.A of the paper and reference [22]
# =============================================================================

@dataclass
class SubArrayConfig:
    """Configuration for a single sub-array."""
    period_y: float  # periodicity along Y axis (in wavelengths)
    period_z: float  # periodicity along Z axis (in wavelengths)
    rotation: float  # rotation angle (radians)
    offset_y: float  # position offset Y
    offset_z: float  # position offset Z
    region_y: Tuple[float, float]  # Y bounds of sub-array region
    region_z: Tuple[float, float]  # Z bounds of sub-array region


def generate_periodic_subarray(config: SubArrayConfig, min_spacing: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate antenna positions for a periodic sub-array.

    Args:
        config: Sub-array configuration
        min_spacing: Minimum element spacing in wavelengths

    Returns:
        y_coords, z_coords: Arrays of element positions
    """
    y_coords, z_coords = [], []

    # Generate grid within the region
    y_range = config.region_y[1] - config.region_y[0]
    z_range = config.region_z[1] - config.region_z[0]

    # Ensure periods are at least min_spacing
    period_y = max(config.period_y, min_spacing)
    period_z = max(config.period_z, min_spacing)

    n_y = int(y_range / period_y)
    n_z = int(z_range / period_z)

    for i in range(n_y):
        for j in range(n_z):
            # Base position
            y = config.region_y[0] + i * period_y + config.offset_y
            z = config.region_z[0] + j * period_z + config.offset_z

            # Apply rotation around region center
            center_y = (config.region_y[0] + config.region_y[1]) / 2
            center_z = (config.region_z[0] + config.region_z[1]) / 2

            y_rel = y - center_y
            z_rel = z - center_z

            y_rot = center_y + y_rel * np.cos(config.rotation) - z_rel * np.sin(config.rotation)
            z_rot = center_z + y_rel * np.sin(config.rotation) + z_rel * np.cos(config.rotation)

            # Check if within region bounds
            if (config.region_y[0] <= y_rot <= config.region_y[1] and
                config.region_z[0] <= z_rot <= config.region_z[1]):
                y_coords.append(y_rot)
                z_coords.append(z_rot)

    return np.array(y_coords), np.array(z_coords)


def generate_sparse_array(aperture_size: float = 70.0,
                          n_subarrays: int = 4,
                          min_spacing: float = 0.5,
                          rng: np.random.Generator = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a sparse antenna array using the sub-array method.

    The aperture is divided into subdomains, each containing a periodic
    sub-array with potentially different periodicity and rotation.

    Args:
        aperture_size: Total aperture size in wavelengths
        n_subarrays: Number of sub-arrays (will be sqrt(n) x sqrt(n) grid)
        min_spacing: Minimum element spacing in wavelengths
        rng: Random number generator

    Returns:
        y_coords, z_coords: Element coordinates in wavelengths
    """
    if rng is None:
        rng = np.random.default_rng()

    # Divide aperture into sub-array regions
    n_side = int(np.sqrt(n_subarrays))
    region_size = aperture_size / n_side

    all_y, all_z = [], []

    for i in range(n_side):
        for j in range(n_side):
            # Define region bounds
            region_y = (i * region_size - aperture_size/2,
                       (i + 1) * region_size - aperture_size/2)
            region_z = (j * region_size - aperture_size/2,
                       (j + 1) * region_size - aperture_size/2)

            # Random sub-array parameters
            config = SubArrayConfig(
                period_y=rng.uniform(min_spacing, min_spacing * 3),
                period_z=rng.uniform(min_spacing, min_spacing * 3),
                rotation=rng.uniform(-np.pi/6, np.pi/6),  # ±30 degrees
                offset_y=rng.uniform(0, min_spacing),
                offset_z=rng.uniform(0, min_spacing),
                region_y=region_y,
                region_z=region_z
            )

            y, z = generate_periodic_subarray(config, min_spacing)
            all_y.extend(y)
            all_z.extend(z)

    return np.array(all_y), np.array(all_z)


def enforce_minimum_spacing(y: np.ndarray, z: np.ndarray,
                            min_spacing: float) -> Tuple[np.ndarray, np.ndarray]:
    """Remove elements that violate minimum spacing constraint."""
    if len(y) == 0:
        return y, z

    keep = [0]  # Always keep first element

    for i in range(1, len(y)):
        # Check distance to all kept elements
        distances = np.sqrt((y[i] - y[keep])**2 + (z[i] - z[keep])**2)
        if np.all(distances >= min_spacing):
            keep.append(i)

    return y[keep], z[keep]


def generate_dataset(n_samples: int,
                     params: ArrayParams,
                     uy: np.ndarray,
                     uz: np.ndarray,
                     seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a dataset of sparse array configurations with their costs.

    Args:
        n_samples: Number of configurations to generate
        params: Array parameters
        uy, uz: Wavenumber domain for cost evaluation
        seed: Random seed

    Returns:
        X: Array of shape (n_samples, max_elements * 2) containing [Y, Z] coords
        costs: Array of shape (n_samples,) containing cost values
    """
    rng = np.random.default_rng(seed)

    X = np.zeros((n_samples, params.max_elements * 2), dtype=np.float32)
    costs = np.zeros(n_samples, dtype=np.float32)

    aperture_sizes = [50, 60, 70, 80]  # Various aperture sizes in wavelengths
    n_subarrays_options = [4, 9, 16]  # 2x2, 3x3, 4x4 sub-array grids

    for i in tqdm(range(n_samples), desc="Generating dataset"):
        # Randomly select configuration parameters
        aperture = rng.choice(aperture_sizes)
        n_subarrays = rng.choice(n_subarrays_options)

        # Generate array
        y, z = generate_sparse_array(
            aperture_size=aperture,
            n_subarrays=n_subarrays,
            min_spacing=params.min_spacing,
            rng=rng
        )

        # Enforce minimum spacing
        y, z = enforce_minimum_spacing(y, z, params.min_spacing)

        # Skip if too few elements
        if len(y) < 10:
            i -= 1
            continue

        # Truncate to max_elements if needed
        if len(y) > params.max_elements:
            idx = rng.choice(len(y), params.max_elements, replace=False)
            y, z = y[idx], z[idx]

        # Sort by Y then Z for consistent ordering (as mentioned in paper)
        sort_idx = np.lexsort((z, y))
        y, z = y[sort_idx], z[sort_idx]

        # Compute cost
        try:
            cost, _ = compute_cost(y, z, params, uy, uz)
        except Exception:
            continue

        # Store in dataset (pad with zeros)
        n_elem = len(y)
        X[i, :n_elem] = y
        X[i, params.max_elements:params.max_elements + n_elem] = z
        costs[i] = cost

    return X, costs


# =============================================================================
# Neural Network Surrogate Model (Section III.A.1 of paper)
# =============================================================================

class FNNSurrogate(nn.Module):
    """
    Feedforward Neural Network surrogate for cost function approximation.

    Architecture from paper:
    - Input: 2048 (1024 Y coords + 1024 Z coords)
    - Hidden 1: 20 neurons + ReLU
    - Hidden 2: 12 neurons + ReLU
    - Output: 1 (cost prediction)
    """

    def __init__(self, input_dim: int = 2048):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 20),
            nn.ReLU(),
            nn.Linear(20, 12),
            nn.ReLU(),
            nn.Linear(12, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class AntennaDataset(Dataset):
    """PyTorch Dataset for antenna array configurations."""

    def __init__(self, X: np.ndarray, costs: np.ndarray,
                 normalize: bool = True):
        self.X = torch.from_numpy(X).float()
        self.costs = torch.from_numpy(costs).float()

        # Normalize costs (Equation 4 in paper)
        if normalize:
            self.cost_mean = self.costs.mean()
            self.cost_std = self.costs.std()
            self.costs_normalized = (self.costs - self.cost_mean) / self.cost_std
        else:
            self.cost_mean = 0.0
            self.cost_std = 1.0
            self.costs_normalized = self.costs

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.costs_normalized[idx]

    def denormalize_cost(self, cost_normalized: torch.Tensor) -> torch.Tensor:
        """Convert normalized cost back to original scale (Equation 5)."""
        return cost_normalized * self.cost_std + self.cost_mean


def train_surrogate(model: nn.Module,
                    train_loader: DataLoader,
                    val_loader: DataLoader,
                    n_epochs: int = 1000,
                    lr: float = 1e-5,
                    device: str = "cpu") -> dict:
    """
    Train the surrogate neural network.

    Args:
        model: Neural network model
        train_loader: Training data loader
        val_loader: Validation data loader
        n_epochs: Number of training epochs
        lr: Learning rate
        device: Device to train on

    Returns:
        Dictionary with training history
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}

    for epoch in tqdm(range(n_epochs), desc="Training"):
        # Training
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            pred = model(X_batch).squeeze()
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        history["train_loss"].append(train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch).squeeze()
                loss = criterion(pred, y_batch)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        history["val_loss"].append(val_loss)

        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch+1}/{n_epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

    return history


# =============================================================================
# Optimization with Penalty Mechanism (Section III.D of paper)
# =============================================================================

def compute_penalty(y: torch.Tensor, z: torch.Tensor,
                    min_distance: float = 0.5,
                    epsilon: float = 12.5) -> torch.Tensor:
    """
    Compute repulsion penalty for minimum distance constraint.

    Penalty from Equations 6-7:
    P_ij = log(1 / (D_ij - θ))
    P = ε * Σ P_ij

    Args:
        y, z: Antenna coordinates (in wavelengths)
        min_distance: Minimum distance threshold θ
        epsilon: Penalty scaling factor ε

    Returns:
        Total penalty value
    """
    n = len(y)
    if n < 2:
        return torch.tensor(0.0)

    # Compute pairwise distances
    y_diff = y.unsqueeze(0) - y.unsqueeze(1)  # (n, n)
    z_diff = z.unsqueeze(0) - z.unsqueeze(1)
    distances = torch.sqrt(y_diff**2 + z_diff**2 + 1e-8)

    # Mask diagonal (self-distances)
    mask = ~torch.eye(n, dtype=torch.bool, device=y.device)
    distances = distances[mask]

    # Compute penalty (Equation 6)
    # Only penalize distances close to threshold
    margin = distances - min_distance
    # Use smooth approximation to avoid log(0)
    penalty = torch.log(1.0 / (margin.clamp(min=1e-6)))

    # Only sum positive penalties (elements too close)
    penalty = torch.clamp(penalty, min=0)

    return epsilon * penalty.sum()


def optimize_array(initial_y: np.ndarray,
                   initial_z: np.ndarray,
                   surrogate_model: nn.Module,
                   dataset: AntennaDataset,
                   params: ArrayParams,
                   n_iterations: int = 1000,
                   lr: float = 0.01,
                   use_penalty: bool = True,
                   epsilon: float = 12.5,
                   device: str = "cpu") -> Tuple[np.ndarray, np.ndarray, list]:
    """
    Optimize antenna array positions using gradient descent on surrogate.

    Args:
        initial_y, initial_z: Initial antenna positions
        surrogate_model: Trained surrogate neural network
        dataset: Dataset object (for normalization parameters)
        params: Array parameters
        n_iterations: Number of optimization iterations
        lr: Learning rate for Adam optimizer
        use_penalty: Whether to use minimum distance penalty
        epsilon: Penalty scaling factor (ε in paper)
        device: Device for computation

    Returns:
        optimized_y, optimized_z: Optimized coordinates
        history: List of loss values during optimization
    """
    surrogate_model.eval()
    surrogate_model = surrogate_model.to(device)

    n_elem = len(initial_y)

    # Initialize coordinates as learnable parameters
    y = torch.tensor(initial_y, dtype=torch.float32, device=device, requires_grad=True)
    z = torch.tensor(initial_z, dtype=torch.float32, device=device, requires_grad=True)

    optimizer = torch.optim.Adam([y, z], lr=lr)

    history = []
    best_loss = float('inf')
    best_y, best_z = initial_y.copy(), initial_z.copy()

    for iteration in range(n_iterations):
        optimizer.zero_grad()

        # Prepare input for surrogate (sorted, padded)
        sort_idx = torch.argsort(y)
        y_sorted = y[sort_idx]
        z_sorted = z[sort_idx]

        # Create padded input
        x_input = torch.zeros(params.max_elements * 2, device=device)
        x_input[:n_elem] = y_sorted
        x_input[params.max_elements:params.max_elements + n_elem] = z_sorted

        # Get surrogate prediction
        cost_pred = surrogate_model(x_input.unsqueeze(0)).squeeze()

        # Add penalty if enabled (Equation 8)
        if use_penalty:
            penalty = compute_penalty(y, z, params.min_spacing, epsilon)
            loss = cost_pred + penalty
        else:
            loss = cost_pred

        # Backpropagate
        loss.backward()
        optimizer.step()

        # Record history
        current_loss = loss.item()
        history.append(current_loss)

        # Track best configuration
        if current_loss < best_loss:
            best_loss = current_loss
            best_y = y.detach().cpu().numpy().copy()
            best_z = z.detach().cpu().numpy().copy()

        if (iteration + 1) % 200 == 0:
            print(f"Iteration {iteration+1}/{n_iterations} - Loss: {current_loss:.4f}")

    return best_y, best_z, history


# =============================================================================
# Visualization
# =============================================================================

def plot_array(y: np.ndarray, z: np.ndarray, title: str = "Array Configuration"):
    """Plot antenna array configuration."""
    plt.figure(figsize=(8, 8))
    plt.scatter(y, z, s=10, alpha=0.6)
    plt.xlabel("Y (wavelengths)")
    plt.ylabel("Z (wavelengths)")
    plt.title(title)
    plt.axis("equal")
    plt.grid(True)
    plt.tight_layout()
    return plt.gcf()


def plot_training_history(history: dict):
    """Plot training and validation loss."""
    plt.figure(figsize=(10, 5))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training History")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    return plt.gcf()


# =============================================================================
# Main Pipeline
# =============================================================================

def main():
    # Configuration
    params = ArrayParams()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Generate (uy, uz) domain
    print("Generating wavenumber domain...")
    uy, uz = analytic_uy_uz_mapping_quarter(
        params.az0_max, params.az0_min,
        params.el0_max, params.el0_min
    )
    uy = uy * params.k
    uz = uz * params.k
    print(f"Domain size: {len(uy)} points")

    # Generate dataset
    print("\nGenerating training dataset...")
    n_train = 70000
    n_test = 30000

    X_train, costs_train = generate_dataset(n_train, params, uy, uz, seed=42)
    X_test, costs_test = generate_dataset(n_test, params, uy, uz, seed=123)

    print(f"Training samples: {n_train}")
    print(f"Test samples: {n_test}")
    print(f"Cost range: [{costs_train.min():.2f}, {costs_train.max():.2f}]")

    # Create datasets and dataloaders
    train_dataset = AntennaDataset(X_train, costs_train)
    test_dataset = AntennaDataset(X_test, costs_test)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128)

    # Create and train surrogate model
    print("\nTraining FNN surrogate model...")
    model = FNNSurrogate(input_dim=params.max_elements * 2)
    history = train_surrogate(
        model, train_loader, test_loader,
        n_epochs=1000, lr=1e-5, device=device
    )

    # Save model
    torch.save({
        "model_state_dict": model.state_dict(),
        "cost_mean": train_dataset.cost_mean,
        "cost_std": train_dataset.cost_std,
    }, "surrogate_model.pt")
    print("Model saved to surrogate_model.pt")

    # Plot training history
    plot_training_history(history)
    plt.savefig("training_history.png")
    print("Training history saved to training_history.png")

    # Optimize best configurations
    print("\nOptimizing top 10 configurations...")

    # Find configurations with lowest initial costs
    top_indices = np.argsort(costs_train)[:10]

    results = []
    for rank, idx in enumerate(top_indices):
        print(f"\n--- Configuration {rank+1} (initial cost: {costs_train[idx]:.2f}) ---")

        # Extract coordinates
        n_elem = np.sum(X_train[idx, :params.max_elements] != 0)
        y_init = X_train[idx, :n_elem]
        z_init = X_train[idx, params.max_elements:params.max_elements + n_elem]

        # Optimize with penalty
        y_opt, z_opt, opt_history = optimize_array(
            y_init, z_init, model, train_dataset, params,
            n_iterations=1000, lr=0.01, use_penalty=True,
            epsilon=12.5, device=device
        )

        # Compute true costs
        cost_before, _ = compute_cost(y_init, z_init, params, uy, uz)
        cost_after, _ = compute_cost(y_opt, z_opt, params, uy, uz)

        improvement = (cost_after - cost_before) / abs(cost_before) * 100

        print(f"Cost before: {cost_before:.2f}")
        print(f"Cost after: {cost_after:.2f}")
        print(f"Improvement: {improvement:.2f}%")

        results.append({
            "config": rank,
            "cost_before": cost_before,
            "cost_after": cost_after,
            "improvement": improvement
        })

    # Summary
    print("\n" + "="*60)
    print("OPTIMIZATION RESULTS SUMMARY")
    print("="*60)
    avg_improvement = np.mean([r["improvement"] for r in results])
    print(f"Average improvement: {avg_improvement:.2f}%")
    print(f"Best improvement: {max(r['improvement'] for r in results):.2f}%")
    print(f"Worst improvement: {min(r['improvement'] for r in results):.2f}%")


if __name__ == "__main__":
    main()
