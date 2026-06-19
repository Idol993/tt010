"""
拓扑感知训练调度器 - 完整使用示例

演示如何将 TopologyAwareScheduler 集成到 PyTorch 多模块训练流程中，
实现对参数流形缠绕的自动检测与庞加莱截面脱耦。
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def demo_numpy_pipeline():
    """
    演示1：基于纯NumPy的拓扑分析与脱耦流程（不依赖PyTorch）。
    适用于了解各模块的独立功能。
    """
    print("=" * 70)
    print("Demo 1: NumPy Pipeline - Topology Analysis & Decoupling")
    print("=" * 70)

    from topology_scheduler import (
        DimensionalityReducer,
        TopologyMetrics,
        PoincareDecoupler,
        IsometricMapper,
    )

    np.random.seed(42)
    T = 80
    D = 50

    theta = np.linspace(0, 6 * np.pi, T)
    phi = np.linspace(0, 6 * np.pi + np.pi / 2, T)
    noise_level = 0.05

    t1_base = np.zeros((T, 3))
    t1_base[:, 0] = (3 + np.cos(2 * theta)) * np.cos(theta)
    t1_base[:, 1] = (3 + np.cos(2 * theta)) * np.sin(theta)
    t1_base[:, 2] = np.sin(2 * theta)

    t2_base = np.zeros((T, 3))
    t2_base[:, 0] = (3 + np.cos(2 * phi)) * np.cos(phi + np.pi / 3) + 1.5
    t2_base[:, 1] = (3 + np.cos(2 * phi)) * np.sin(phi + np.pi / 3)
    t2_base[:, 2] = np.sin(2 * phi)

    projection_matrix = np.random.randn(3, D) * 0.1
    module_a = t1_base @ projection_matrix + np.random.randn(T, D) * noise_level
    module_b = t2_base @ projection_matrix + np.random.randn(T, D) * noise_level

    module_params = {
        "module_A": module_a,
        "module_B": module_b,
    }

    print(f"\n[Step 1] Dimensionality Reduction (UMAP)...")
    reducer = DimensionalityReducer(
        method="umap", n_components=2, random_state=42, n_neighbors=10
    )
    embeddings = reducer.fit_transform(module_params)
    for name, emb in embeddings.items():
        print(f"  {name}: {module_params[name].shape} -> {emb.shape}")

    print(f"\n[Step 2] Topology Metrics (Winding / Linking)...")
    metrics_calc = TopologyMetrics(
        winding_threshold=1.0, linking_threshold=0.15
    )
    metrics = metrics_calc.compute_all_metrics(embeddings)
    print(f"  Winding numbers: {metrics['winding_numbers']}")
    links_str = {f"{a}-{b}": f"{v:.4f}" for (a, b), v in metrics["linking_numbers"].items()}
    print(f"  Linking numbers: {links_str}")
    print(f"  Global entanglement: {metrics['global_entanglement']:.4f}")
    print(f"  Coupled pairs: {metrics['coupled_pairs']}")
    print(f"  Needs decoupling: {metrics['needs_decoupling']}")

    print(f"\n[Step 3] Isometric Mapping Test...")
    iso = IsometricMapper(max_distortion=0.03)
    test_points = module_params["module_A"]
    target_coords = embeddings["module_A"]
    if target_coords.shape[1] < test_points.shape[1]:
        target_padded = np.hstack([
            target_coords,
            np.zeros((T, test_points.shape[1] - target_coords.shape[1]))
        ])
    else:
        target_padded = target_coords

    geodesic = reducer.get_last_geodesic_distances()
    if geodesic is not None:
        n_a = module_a.shape[0]
        geo_a = geodesic[:n_a, :n_a]
    else:
        geo_a = None

    mapped, distortion = iso.fit_preserving_map(
        original_params=test_points,
        target_coords=target_padded,
        original_geodesic=geo_a,
    )
    print(f"  Mapped shape: {mapped.shape}")
    print(f"  Isometric distortion: {distortion:.6f}")
    print(f"  Distortion within 3% threshold: {distortion < 0.03}")

    print(f"\n[Step 4] Poincare Section Decoupling...")
    decoupler = PoincareDecoupler(isometry=iso)
    decoupled, info = decoupler.decouple_modules(
        module_params=module_params,
        embeddings=embeddings,
        coupled_pairs=metrics["coupled_pairs"],
    )
    if not info.get("skipped", False):
        print(f"  Section normal shape: {info['section_normal'].shape}")
        print(f"  Section offset: {info['section_offset']:.4f}")
        print(f"  Distortion: {info['distortion']:.6f} (< 3%: {info['distortion_ok']})")
        print(f"  Section intersections per module: {info['section_intersections']}")
        for name in decoupled.keys():
            print(f"  {name} shape: {module_params[name].shape} -> {decoupled[name].shape}")

        new_embeddings = reducer.fit_transform(decoupled)
        new_metrics = metrics_calc.compute_all_metrics(new_embeddings)
        print(f"\n[Verification] After decoupling:")
        print(f"  Global entanglement: {metrics['global_entanglement']:.4f} -> {new_metrics['global_entanglement']:.4f}")
        reduction = max(0, metrics["global_entanglement"] - new_metrics["global_entanglement"])
        print(f"  Entanglement reduction: {reduction:.4f} ({reduction / max(metrics['global_entanglement'], 1e-8) * 100:.1f}%)")
    else:
        print(f"  Skipped: {info.get('reason', 'unknown')}")

    print("\n" + "=" * 70)
    print("Demo 1 Complete.")
    print("=" * 70)


def demo_pytorch_integration():
    """
    演示2：与PyTorch训练循环集成（如PyTorch可用）。
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("\n" + "=" * 70)
        print("Demo 2: PyTorch Integration - SKIPPED (torch not installed)")
        print("Install torch to run this demo: pip install torch")
        print("=" * 70)
        return

    print("\n" + "=" * 70)
    print("Demo 2: PyTorch Integration - Training Loop")
    print("=" * 70)

    from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

    torch.manual_seed(42)
    device = "cpu"

    class MultiModuleNet(nn.Module):
        def __init__(self, input_dim=10, hidden_dim=32, output_dim=2):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim),
            )

        def forward(self, x):
            enc = self.encoder(x)
            attn_out, _ = self.attention(enc.unsqueeze(1), enc.unsqueeze(1), enc.unsqueeze(1))
            out = self.decoder(attn_out.squeeze(1))
            return out

    model = MultiModuleNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    scheduler = TopologyAwareScheduler(
        model=model,
        module_extractor=lambda m: {
            "encoder": m.encoder,
            "decoder": m.decoder,
            "attention": m.attention,
        },
        config=SchedulerConfig(
            check_interval_steps=15,
            trajectory_max_len=100,
            min_trajectory_for_check=20,
            dim_reduce_method="tsne",
            winding_threshold=0.8,
            linking_threshold=0.1,
            decoupling_cooldown_steps=30,
            verbose=True,
        ),
        optimizer=optimizer,
    )

    batch_size = 16
    input_dim = 10
    output_dim = 2
    n_steps = 60

    print(f"\nStarting training for {n_steps} steps...\n")

    for step in range(n_steps):
        x = torch.randn(batch_size, input_dim, device=device)
        y = torch.randn(batch_size, output_dim, device=device)

        pred = model(x)
        loss = criterion(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        result = scheduler.step(extra_metrics={"loss": loss.item()})

        if (step + 1) % 10 == 0:
            print(f"[Step {step + 1}/{n_steps}] loss={loss.item():.4f} | action={result.get('action', 'N/A')}")

    summary = scheduler.get_summary()
    print(f"\n{'-' * 50}")
    print("Training Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"\nTotal decoupling events: {summary['total_decouplings']}")
    if summary["total_decouplings"] > 0:
        print(f"Avg isometric distortion: {summary['avg_isometric_distortion']:.6f}")
        print(f"Avg entanglement reduction: {summary['avg_entanglement_reduction']:.4f}")

    print("\n" + "=" * 70)
    print("Demo 2 Complete.")
    print("=" * 70)


def demo_synthetic_entanglement():
    """
    演示3：生成高度缠绕的合成轨迹，验证脱耦效果。
    """
    print("\n" + "=" * 70)
    print("Demo 3: Synthetic Entanglement - Linked Tori Verification")
    print("=" * 70)

    from topology_scheduler import (
        DimensionalityReducer,
        TopologyMetrics,
        PoincareDecoupler,
    )

    np.random.seed(123)
    T = 120
    D = 30

    t = np.linspace(0, 8 * np.pi, T)

    R, r = 5.0, 1.8
    torus1 = np.column_stack([
        (R + r * np.cos(4 * t)) * np.cos(t),
        (R + r * np.cos(4 * t)) * np.sin(t),
        r * np.sin(4 * t),
    ])

    torus2 = np.column_stack([
        (R + r * np.cos(4 * t + np.pi)) * np.cos(t + np.pi / 4) + R,
        (R + r * np.cos(4 * t + np.pi)) * np.sin(t + np.pi / 4),
        r * np.sin(4 * t + np.pi) + R * 0.3,
    ])

    proj = np.random.randn(3, D) / np.sqrt(3)
    noise = 0.03

    params = {
        "Torus1": torus1 @ proj + np.random.randn(T, D) * noise,
        "Torus2": torus2 @ proj + np.random.randn(T, D) * noise,
    }

    reducer = DimensionalityReducer(method="umap", n_components=2, random_state=123, n_neighbors=12)
    embeddings = reducer.fit_transform(params)

    metrics_calc = TopologyMetrics(winding_threshold=1.0, linking_threshold=0.15)
    metrics_before = metrics_calc.compute_all_metrics(embeddings)

    print(f"\nBefore decoupling:")
    winding_str = {k: f"{v:.3f}" for k, v in metrics_before['winding_numbers'].items()}
    print(f"  Winding numbers: {winding_str}")
    linking_str = {f"{a}-{b}": f"{v:.4f}" for (a, b), v in metrics_before["linking_numbers"].items()}
    print(f"  Linking numbers: {linking_str}")
    print(f"  Global entanglement: {metrics_before['global_entanglement']:.4f}")
    print(f"  Coupled pairs: {metrics_before['coupled_pairs']}")

    decoupler = PoincareDecoupler()
    decoupled, info = decoupler.decouple_modules(
        module_params=params,
        embeddings=embeddings,
        coupled_pairs=metrics_before["coupled_pairs"],
    )

    if not info.get("skipped", False):
        print(f"\nDecoupling performed:")
        print(f"  Isometric distortion: {info['distortion']:.6f} (< 3%: {info['distortion_ok']})")

        new_emb = reducer.fit_transform(decoupled)
        metrics_after = metrics_calc.compute_all_metrics(new_emb)

        print(f"\nAfter decoupling:")
        print(f"  Global entanglement: {metrics_before['global_entanglement']:.4f} -> {metrics_after['global_entanglement']:.4f}")
        print(f"  Reduction: {max(0, metrics_before['global_entanglement'] - metrics_after['global_entanglement']):.4f}")

        distortion_ok = info.get("distortion_ok", False)
        reduction = metrics_before['global_entanglement'] - metrics_after['global_entanglement']
        success = distortion_ok and reduction > 0
        print(f"\n  Test {'PASSED' if success else 'PARTIAL'}: "
              f"distortion < 3% = {distortion_ok}, "
              f"entanglement reduced = {reduction > 0}")
    else:
        print(f"\nDecoupling skipped: {info.get('reason')}")

    print("\n" + "=" * 70)
    print("Demo 3 Complete.")
    print("=" * 70)


if __name__ == "__main__":
    demo_numpy_pipeline()
    demo_pytorch_integration()
    demo_synthetic_entanglement()
    print("\n\nAll demos completed successfully!")
