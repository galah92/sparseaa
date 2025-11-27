"""Quick test to validate the implementation with a small dataset."""

import numpy as np
from main import (
    ArrayParams,
    analytic_uy_uz_mapping_quarter,
    generate_sparse_array,
    enforce_minimum_spacing,
    compute_cost,
    generate_dataset,
    FNNSurrogate,
    AntennaDataset,
    train_surrogate,
    optimize_array,
    plot_array,
)
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


def test_quick():
    print("=" * 60)
    print("QUICK VALIDATION TEST")
    print("=" * 60)

    # Initialize parameters
    params = ArrayParams()
    device = "cpu"
    print(f"\nParameters:")
    print(f"  Wavelength: {params.wavelength}")
    print(f"  Min spacing: {params.min_spacing}λ")
    print(f"  Max elements: {params.max_elements}")

    # Test 1: Generate (uy, uz) domain
    print("\n[Test 1] Generating wavenumber domain...")
    uy, uz = analytic_uy_uz_mapping_quarter(
        params.az0_max, params.az0_min,
        params.el0_max, params.el0_min
    )
    uy = uy * params.k
    uz = uz * params.k
    print(f"  Domain size: {len(uy)} points")
    assert len(uy) > 0, "Domain should not be empty"
    print("  ✓ PASSED")

    # Test 2: Generate a single sparse array
    print("\n[Test 2] Generating sparse array...")
    rng = np.random.default_rng(42)
    y, z = generate_sparse_array(aperture_size=70, n_subarrays=4, min_spacing=0.5, rng=rng)
    y, z = enforce_minimum_spacing(y, z, params.min_spacing)
    print(f"  Generated {len(y)} elements")
    assert len(y) > 10, "Should generate more than 10 elements"
    print("  ✓ PASSED")

    # Test 3: Compute cost
    print("\n[Test 3] Computing cost function...")
    cost, grating_db = compute_cost(y, z, params, uy, uz)
    print(f"  Cost: {cost:.4f}")
    print(f"  Grating lobe level: {grating_db:.2f} dB")
    assert np.isfinite(cost), "Cost should be finite"
    assert cost < 0, "Cost should be negative"
    print("  ✓ PASSED")

    # Test 4: Generate small dataset
    print("\n[Test 4] Generating small dataset (100 samples)...")
    X, costs = generate_dataset(100, params, uy, uz, seed=42)
    print(f"  Dataset shape: {X.shape}")
    print(f"  Cost range: [{costs.min():.2f}, {costs.max():.2f}]")
    assert X.shape == (100, params.max_elements * 2), "Unexpected shape"
    print("  ✓ PASSED")

    # Test 5: Create and train model (10 epochs)
    print("\n[Test 5] Training FNN surrogate (10 epochs)...")
    train_dataset = AntennaDataset(X[:80], costs[:80])
    val_dataset = AntennaDataset(X[80:], costs[80:])
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)

    model = FNNSurrogate(input_dim=params.max_elements * 2)
    history = train_surrogate(model, train_loader, val_loader, n_epochs=10, lr=1e-4, device=device)
    print(f"  Final train loss: {history['train_loss'][-1]:.6f}")
    print(f"  Final val loss: {history['val_loss'][-1]:.6f}")
    print("  ✓ PASSED")

    # Test 6: Optimization
    print("\n[Test 6] Testing optimization (50 iterations)...")
    best_idx = np.argmin(costs)
    n_elem = np.sum(X[best_idx, :params.max_elements] != 0)
    y_init = X[best_idx, :n_elem]
    z_init = X[best_idx, params.max_elements:params.max_elements + n_elem]

    y_opt, z_opt, opt_history = optimize_array(
        y_init, z_init, model, train_dataset, params,
        n_iterations=50, lr=0.01, use_penalty=True,
        epsilon=12.5, device=device
    )

    cost_before, _ = compute_cost(y_init, z_init, params, uy, uz)
    cost_after, _ = compute_cost(y_opt, z_opt, params, uy, uz)
    print(f"  Cost before: {cost_before:.4f}")
    print(f"  Cost after: {cost_after:.4f}")
    print("  ✓ PASSED")

    # Visualize
    print("\n[Test 7] Generating visualization...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].scatter(y_init, z_init, s=5, alpha=0.6)
    axes[0].set_xlabel("Y (wavelengths)")
    axes[0].set_ylabel("Z (wavelengths)")
    axes[0].set_title(f"Initial Array (cost={cost_before:.2f})")
    axes[0].set_aspect("equal")
    axes[0].grid(True)

    axes[1].scatter(y_opt, z_opt, s=5, alpha=0.6)
    axes[1].set_xlabel("Y (wavelengths)")
    axes[1].set_ylabel("Z (wavelengths)")
    axes[1].set_title(f"Optimized Array (cost={cost_after:.2f})")
    axes[1].set_aspect("equal")
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("test_result.png", dpi=150)
    print("  Saved to test_result.png")
    print("  ✓ PASSED")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    test_quick()
