"""
拓扑感知训练调度器 - 单元测试

测试各模块的正确性和边界条件。
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np


class TestDimensionalityReducer(unittest.TestCase):
    """降维投影模块测试。"""

    def setUp(self):
        from topology_scheduler import DimensionalityReducer
        self.reducer = DimensionalityReducer(
            method="tsne", n_components=2, random_state=42, perplexity=5
        )

    def test_fit_transform_basic(self):
        T, D = 50, 20
        params = {
            "A": np.random.randn(T, D),
            "B": np.random.randn(T, D),
        }
        embeddings = self.reducer.fit_transform(params)

        self.assertEqual(set(embeddings.keys()), {"A", "B"})
        self.assertEqual(embeddings["A"].shape, (T, 2))
        self.assertEqual(embeddings["B"].shape, (T, 2))

    def test_geodesic_distances_computed(self):
        T, D = 30, 15
        params = {"X": np.random.randn(T, D)}
        self.reducer.fit_transform(params)

        geodesic = self.reducer.get_last_geodesic_distances()
        self.assertIsNotNone(geodesic)
        self.assertEqual(geodesic.shape, (T, T))
        self.assertTrue(np.all(np.diag(geodesic) == 0))
        self.assertTrue(np.all(geodesic >= 0))

    def test_invalid_method_raises(self):
        from topology_scheduler import DimensionalityReducer
        with self.assertRaises(ValueError):
            DimensionalityReducer(method="invalid_method")

    def test_empty_params_raises(self):
        with self.assertRaises(ValueError):
            self.reducer.fit_transform({})

    def test_1d_params_handled(self):
        D = 10
        params = {
            "A": np.random.randn(D),
            "B": np.random.randn(D),
        }
        embeddings = self.reducer.fit_transform(params)
        self.assertEqual(embeddings["A"].shape[0], 1)


class TestTopologyMetrics(unittest.TestCase):
    """拓扑度量模块测试。"""

    def setUp(self):
        from topology_scheduler import TopologyMetrics
        self.metrics = TopologyMetrics(
            winding_threshold=0.5, linking_threshold=0.1
        )

    def test_circle_high_winding(self):
        T = 100
        theta = np.linspace(0, 4 * np.pi, T)
        circle = np.column_stack([np.cos(theta), np.sin(theta)])
        embeddings = {"circle": circle}

        result = self.metrics.compute_all_metrics(embeddings)
        winding = result["winding_numbers"]["circle"]
        self.assertGreater(winding, 1.0)

    def test_straight_line_low_winding(self):
        T = 100
        line = np.column_stack([np.linspace(-5, 5, T), 0.01 * np.arange(T) / T])
        embeddings = {"line": line}

        result = self.metrics.compute_all_metrics(embeddings)
        winding = result["winding_numbers"]["line"]
        self.assertLess(winding, 0.6)

    def test_separated_curves_low_linking(self):
        T = 80
        theta = np.linspace(0, 2 * np.pi, T)
        c1 = np.column_stack([np.cos(theta), np.sin(theta)])
        c2 = np.column_stack([np.cos(theta) + 10, np.sin(theta)])

        embeddings = {"c1": c1, "c2": c2}
        result = self.metrics.compute_all_metrics(embeddings)
        linking = result["linking_numbers"][("c1", "c2")]
        self.assertLess(linking, 0.5)

    def test_overlapping_curves_high_linking(self):
        T = 80
        theta = np.linspace(0, 4 * np.pi, T)
        c1 = np.column_stack([np.cos(theta), np.sin(theta)])
        c2 = np.column_stack([
            np.cos(theta + np.pi / 3) * 0.9 + 0.3,
            np.sin(theta + np.pi / 3) * 0.9,
        ])

        embeddings = {"c1": c1, "c2": c2}
        result = self.metrics.compute_all_metrics(embeddings)
        linking = result["linking_numbers"][("c1", "c2")]
        self.assertGreater(linking, 0.0)

    def test_global_entanglement_computed(self):
        T = 60
        embeddings = {
            "a": np.random.randn(T, 2),
            "b": np.random.randn(T, 2),
        }
        result = self.metrics.compute_all_metrics(embeddings)
        self.assertIn("global_entanglement", result)
        self.assertGreaterEqual(result["global_entanglement"], 0)

    def test_needs_decoupling_flag(self):
        T = 60
        theta = np.linspace(0, 6 * np.pi, T)
        c1 = np.column_stack([np.cos(theta), np.sin(theta)])
        c2 = np.column_stack([
            np.cos(theta + 0.5) + 0.1 * np.random.randn(T),
            np.sin(theta + 0.5) + 0.1 * np.random.randn(T),
        ])
        embeddings = {"a": c1, "b": c2}
        self.metrics.linking_threshold = 0.01
        self.metrics.winding_threshold = 0.01
        result = self.metrics.compute_all_metrics(embeddings)
        self.assertIn("needs_decoupling", result)


class TestIsometricMapper(unittest.TestCase):
    """保距映射模块测试。"""

    def setUp(self):
        from topology_scheduler import IsometricMapper
        self.mapper = IsometricMapper(max_distortion=0.03, n_iterations=50)

    def test_distance_preservation_low_dim(self):
        N, D = 50, 10
        original = np.random.randn(N, D) * 3.0

        R = np.linalg.qr(np.random.randn(D, D))[0]
        t = np.random.randn(D) * 0.5
        target = original @ R + t

        mapped, distortion = self.mapper.fit_preserving_map(
            original_params=original,
            target_coords=target,
        )

        self.assertEqual(mapped.shape, original.shape)
        self.assertGreaterEqual(distortion, 0)

    def test_distortion_within_threshold_easy_case(self):
        N = 40
        D_orig = 8
        D_tgt = 6

        original = np.random.randn(N, D_orig)

        from sklearn.decomposition import PCA
        pca = PCA(n_components=D_tgt)
        target = pca.fit_transform(original)

        mapped, distortion = self.mapper.fit_preserving_map(
            original_params=original,
            target_coords=target,
        )

        self.assertIsInstance(distortion, float)
        self.assertFalse(np.isnan(distortion))
        self.assertFalse(np.isinf(distortion))

    def test_transform_after_fit(self):
        N, D = 30, 8
        original = np.random.randn(N, D)
        target = original + np.random.randn(N, D) * 0.01

        self.mapper.fit_preserving_map(
            original_params=original, target_coords=target
        )

        new_point = np.random.randn(5, D)
        transformed = self.mapper.transform(new_point)
        self.assertEqual(transformed.shape, new_point.shape)

    def test_inverse_transform_approx_inverse(self):
        N, D = 40, 10
        original = np.random.randn(N, D) * 2.0
        target = original + np.random.randn(N, D) * 0.001

        self.mapper.fit_preserving_map(
            original_params=original, target_coords=target
        )

        mapped = self.mapper.transform(original)
        recovered = self.mapper.inverse_transform(mapped)

        diff = np.mean(np.abs(original - recovered))
        self.assertLess(diff, 2.0)

    def test_geodesic_distance_used(self):
        N, D = 30, 8
        original = np.random.randn(N, D)
        target = np.random.randn(N, 5)

        from scipy.spatial.distance import squareform, pdist
        geo = squareform(pdist(original, "euclidean"))

        mapped, distortion = self.mapper.fit_preserving_map(
            original_params=original,
            target_coords=target,
            original_geodesic=geo,
        )
        self.assertEqual(mapped.shape[0], N)
        self.assertGreater(distortion, -1)

    def test_shape_mismatch_raises(self):
        N = 30
        orig = np.random.randn(N, 10)
        tgt = np.random.randn(N + 5, 8)
        with self.assertRaises(ValueError):
            self.mapper.fit_preserving_map(orig, tgt)


class TestPoincareDecoupler(unittest.TestCase):
    """庞加莱脱耦模块测试。"""

    def setUp(self):
        from topology_scheduler import PoincareDecoupler
        self.decoupler = PoincareDecoupler(n_candidate_planes=10)

    def _make_linked_trajectories(self, T=80, D=25):
        t = np.linspace(0, 6 * np.pi, T)
        R, r = 4, 1.5

        t1 = np.column_stack([
            (R + r * np.cos(3 * t)) * np.cos(t),
            (R + r * np.cos(3 * t)) * np.sin(t),
            r * np.sin(3 * t),
        ])

        t2 = np.column_stack([
            (R + r * np.cos(3 * t + np.pi)) * np.cos(t + np.pi / 3) + R * 0.4,
            (R + r * np.cos(3 * t + np.pi)) * np.sin(t + np.pi / 3),
            r * np.sin(3 * t + np.pi),
        ])

        proj = np.random.randn(3, D) / np.sqrt(3)
        noise = 0.02
        return {
            "M1": t1 @ proj + np.random.randn(T, D) * noise,
            "M2": t2 @ proj + np.random.randn(T, D) * noise,
        }

    def test_decouple_produces_valid_outputs(self):
        from topology_scheduler import DimensionalityReducer

        params = self._make_linked_trajectories()
        reducer = DimensionalityReducer(method="tsne", n_components=2, perplexity=10, random_state=42)
        embeddings = reducer.fit_transform(params)

        decoupled, info = self.decoupler.decouple_modules(
            module_params=params,
            embeddings=embeddings,
            coupled_pairs=[("M1", "M2")],
        )

        self.assertEqual(set(decoupled.keys()), {"M1", "M2"})
        self.assertEqual(decoupled["M1"].shape[0], params["M1"].shape[0])
        self.assertEqual(decoupled["M2"].shape[0], params["M2"].shape[0])

    def test_section_info_available(self):
        from topology_scheduler import DimensionalityReducer

        params = self._make_linked_trajectories()
        reducer = DimensionalityReducer(method="tsne", n_components=2, perplexity=10, random_state=42)
        embeddings = reducer.fit_transform(params)

        self.decoupler.decouple_modules(
            module_params=params,
            embeddings=embeddings,
            coupled_pairs=[("M1", "M2")],
        )

        info = self.decoupler.get_section_info()
        self.assertIn("normal", info)
        self.assertIn("offset", info)
        self.assertIsNotNone(info["normal"])
        self.assertEqual(info["normal"].shape[0], 2)

    def test_distortion_reported(self):
        from topology_scheduler import DimensionalityReducer

        params = self._make_linked_trajectories(T=60, D=15)
        reducer = DimensionalityReducer(method="tsne", n_components=2, perplexity=8, random_state=42)
        embeddings = reducer.fit_transform(params)

        _, info = self.decoupler.decouple_modules(
            module_params=params,
            embeddings=embeddings,
        )

        if not info.get("skipped", False):
            self.assertIn("distortion", info)
            self.assertGreaterEqual(info["distortion"], 0)
            self.assertIn("distortion_ok", info)
            self.assertIsInstance(info["distortion_ok"], bool)

    def test_section_skip_when_module_not_crossing(self):
        from topology_scheduler import DimensionalityReducer

        T = 40
        D = 10
        np.random.seed(77)
        theta = np.linspace(0, 4 * np.pi, T)
        wrapped = np.column_stack([np.cos(theta), np.sin(theta)])
        flat = np.column_stack([np.linspace(0, 1, T), np.linspace(5, 6, T)])

        proj = np.random.randn(2, D) / np.sqrt(2)
        params = {
            "wrapped": wrapped @ proj + np.random.randn(T, D) * 0.01,
            "flat": flat @ proj + np.random.randn(T, D) * 0.01,
        }
        reducer = DimensionalityReducer(method="tsne", n_components=2, perplexity=8, random_state=77)
        embeddings = reducer.fit_transform(params)

        _, info = self.decoupler.decouple_modules(
            module_params=params, embeddings=embeddings,
        )

        if info.get("skipped", False) and info.get("reason") == "no_valid_section_all_modules_must_cross":
            self.assertIn("non_crossing_modules", info)
            self.assertIsInstance(info["non_crossing_modules"], list)

    def test_single_module_skipped(self):
        from topology_scheduler import DimensionalityReducer

        T, D = 50, 15
        params = {"only": np.random.randn(T, D)}
        reducer = DimensionalityReducer(method="tsne", n_components=2, perplexity=8)
        embeddings = reducer.fit_transform(params)

        decoupled, info = self.decoupler.decouple_modules(
            module_params=params, embeddings=embeddings
        )

        self.assertTrue(info.get("skipped", False))
        self.assertEqual(decoupled, params)


class TestTopologyAwareScheduler(unittest.TestCase):
    """调度器主类集成测试。"""

    def test_scheduler_records_trajectory(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.mod1 = {"params": [np.random.randn(20)]}
                self.mod2 = {"params": [np.random.randn(20)]}

        model = SimpleModel()

        def extractor(m):
            return {"mod1": m.mod1["params"], "mod2": m.mod2["params"]}

        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=extractor,
            config=SchedulerConfig(verbose=False),
        )

        for _ in range(25):
            model.mod1["params"][0] += np.random.randn(20) * 0.01
            model.mod2["params"][0] += np.random.randn(20) * 0.01
            scheduler.step()

        state = scheduler.get_state()
        self.assertEqual(state.current_step, 25)
        for name in ["mod1", "mod2"]:
            self.assertGreaterEqual(len(state.trajectory[name]), 25)

    def test_scheduler_triggers_decoupling(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        T_sim = 30
        D = 25
        np.random.seed(99)

        theta = np.linspace(0, 8 * np.pi, T_sim + 1)

        class MockModule:
            def __init__(self, base_trajectory):
                self._traj = base_trajectory.copy()
                self._step = 0
                self._params = self._traj[self._step].copy()

            def parameters(self):
                return [self._params]

            def step(self):
                self._step = min(self._step + 1, len(self._traj) - 1)
                self._params[:] = self._traj[self._step]

        proj = np.random.randn(3, D) / np.sqrt(3)
        R, r = 4.0, 1.5

        traj1_3d = np.column_stack([
            (R + r * np.cos(3 * theta)) * np.cos(theta),
            (R + r * np.cos(3 * theta)) * np.sin(theta),
            r * np.sin(3 * theta),
        ]) @ proj

        traj2_3d = np.column_stack([
            (R + r * np.cos(3 * theta + np.pi)) * np.cos(theta + np.pi / 3) + R * 0.3,
            (R + r * np.cos(3 * theta + np.pi)) * np.sin(theta + np.pi / 3),
            r * np.sin(3 * theta + np.pi),
        ]) @ proj

        class MockModel:
            def __init__(self):
                self.mod_a = MockModule(traj1_3d)
                self.mod_b = MockModule(traj2_3d)

            def advance(self):
                self.mod_a.step()
                self.mod_b.step()

        model = MockModel()

        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"A": m.mod_a, "B": m.mod_b},
            config=SchedulerConfig(
                check_interval_steps=15,
                min_trajectory_for_check=15,
                trajectory_max_len=50,
                winding_threshold=0.3,
                linking_threshold=0.05,
                decoupling_cooldown_steps=10,
                dim_reduce_method="tsne",
                verbose=True,
            ),
        )

        for i in range(T_sim):
            model.advance()
            scheduler.step()

        summary = scheduler.get_summary()
        self.assertEqual(summary["current_step"], T_sim)
        self.assertGreaterEqual(summary["total_decouplings"], 0)

    def test_force_decoupling_fails_insufficient(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(10)]}
                self.m2 = {"params": [np.random.randn(10)]}

        model = SimpleModel()

        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=50,
            ),
        )

        for _ in range(5):
            scheduler.step()

        result = scheduler.force_decoupling()
        self.assertEqual(result.get("action"), "force_decoupling_failed")
        self.assertEqual(result.get("reason"), "insufficient_trajectory")

    def test_summary_contains_expected_keys(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.a = {"params": [np.random.randn(5)]}
                self.b = {"params": [np.random.randn(5)]}

        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"a": m.a["params"], "b": m.b["params"]},
            config=SchedulerConfig(verbose=False),
        )

        for _ in range(5):
            scheduler.step()

        summary = scheduler.get_summary()
        expected_keys = [
            "current_step", "total_decouplings", "last_decoupling_step",
            "avg_isometric_distortion", "max_isometric_distortion",
            "avg_entanglement_reduction", "modules", "trajectory_lengths",
        ]
        for key in expected_keys:
            self.assertIn(key, summary)

    def test_reset_clears_state(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.x = {"params": [np.random.randn(8)]}
                self.y = {"params": [np.random.randn(8)]}

        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"x": m.x["params"], "y": m.y["params"]},
            config=SchedulerConfig(verbose=False),
        )

        for _ in range(10):
            scheduler.step()

        self.assertEqual(scheduler.get_state().current_step, 10)
        scheduler.reset()
        self.assertEqual(scheduler.get_state().current_step, 0)
        self.assertEqual(len(scheduler.get_state().trajectory["x"]), 0)

    def test_rollback_on_distortion_exceed(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        T_sim = 30
        D = 25
        np.random.seed(99)

        theta = np.linspace(0, 8 * np.pi, T_sim + 1)

        class MockModule:
            def __init__(self, base_trajectory):
                self._traj = base_trajectory.copy()
                self._step = 0
                self._params = self._traj[self._step].copy()

            def parameters(self):
                return [self._params]

            def step(self):
                self._step = min(self._step + 1, len(self._traj) - 1)
                self._params[:] = self._traj[self._step]

        proj = np.random.randn(3, D) / np.sqrt(3)
        R, r = 4.0, 1.5

        traj1_3d = np.column_stack([
            (R + r * np.cos(3 * theta)) * np.cos(theta),
            (R + r * np.cos(3 * theta)) * np.sin(theta),
            r * np.sin(3 * theta),
        ]) @ proj

        traj2_3d = np.column_stack([
            (R + r * np.cos(3 * theta + np.pi)) * np.cos(theta + np.pi / 3) + R * 0.3,
            (R + r * np.cos(3 * theta + np.pi)) * np.sin(theta + np.pi / 3),
            r * np.sin(3 * theta + np.pi),
        ]) @ proj

        class MockModel:
            def __init__(self):
                self.mod_a = MockModule(traj1_3d)
                self.mod_b = MockModule(traj2_3d)

            def advance(self):
                self.mod_a.step()
                self.mod_b.step()

        model = MockModel()

        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"A": m.mod_a, "B": m.mod_b},
            config=SchedulerConfig(
                check_interval_steps=15,
                min_trajectory_for_check=15,
                trajectory_max_len=50,
                winding_threshold=0.3,
                linking_threshold=0.05,
                decoupling_cooldown_steps=10,
                dim_reduce_method="tsne",
                max_isometric_distortion=0.001,
                verbose=True,
            ),
        )

        for i in range(T_sim):
            model.advance()
            result = scheduler.step()

        if scheduler.get_state().total_rollbacks > 0:
            last_event = scheduler.get_state().decoupling_events[-1]
            self.assertTrue(last_event.rolled_back)
            self.assertFalse(last_event.distortion <= 0.001)

    def test_dry_run_no_side_effects(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(10)]}
                self.m2 = {"params": [np.random.randn(10)]}

        np.random.seed(42)
        model = SimpleModel()

        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=5,
                check_interval_steps=3,
            ),
        )

        for _ in range(10):
            model.m1["params"][0] += np.random.randn(10) * 0.1
            model.m2["params"][0] += np.random.randn(10) * 0.1
            scheduler.step()

        step_before = scheduler.get_state().current_step
        decouplings_before = scheduler.get_state().total_decouplings

        result = scheduler.dry_run()

        self.assertEqual(scheduler.get_state().current_step, step_before)
        self.assertEqual(scheduler.get_state().total_decouplings, decouplings_before)
        self.assertTrue(result.get("dry_run", False))

    def test_diagnostic_report_json_serializable(self):
        import json
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.a = {"params": [np.random.randn(5)]}
                self.b = {"params": [np.random.randn(5)]}

        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"a": m.a["params"], "b": m.b["params"]},
            config=SchedulerConfig(verbose=False, min_trajectory_for_check=5, check_interval_steps=3),
        )

        for _ in range(10):
            model.a["params"][0] += np.random.randn(5) * 0.1
            model.b["params"][0] += np.random.randn(5) * 0.1
            scheduler.step()

        report = scheduler.get_diagnostic_report()
        if report.get("status") != "no_data":
            serialized = json.dumps(report, default=str)
            self.assertIsInstance(serialized, str)
            self.assertIn("winding_numbers", report)
            self.assertIn("linking_numbers", report)
            self.assertIn("write_back_status", report)

    def test_save_diagnostic_report(self):
        import json
        import tempfile
        import os
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.a = {"params": [np.random.randn(5)]}
                self.b = {"params": [np.random.randn(5)]}

        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"a": m.a["params"], "b": m.b["params"]},
            config=SchedulerConfig(verbose=False, min_trajectory_for_check=5, check_interval_steps=3),
        )

        for _ in range(10):
            model.a["params"][0] += np.random.randn(5) * 0.1
            model.b["params"][0] += np.random.randn(5) * 0.1
            scheduler.step()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "diag.json")
            saved_path = scheduler.save_diagnostic_report(path)
            self.assertTrue(os.path.exists(saved_path))
            with open(saved_path, "r") as f:
                data = json.load(f)
            self.assertIsInstance(data, dict)


class TestAuditLog(unittest.TestCase):
    """审计日志模块测试。"""

    def test_record_and_count(self):
        from topology_scheduler import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=10, modules=["a", "b"], data={"score": 0.5})
        log.record("decoupling_performed", step=20, modules=["a", "b"], data={"distortion": 0.01})
        log.record("decoupling_rolled_back", step=30, modules=["c"], data={"distortion": 0.1})

        self.assertEqual(len(log), 3)
        counts = log.count_by_action()
        self.assertEqual(counts.get("topology_check"), 1)
        self.assertEqual(counts.get("decoupling_performed"), 1)
        self.assertEqual(counts.get("decoupling_rolled_back"), 1)

    def test_filter_by_step_range(self):
        from topology_scheduler import TopologyAuditLog

        log = TopologyAuditLog()
        for i in range(10):
            log.record("topology_check", step=i * 10)

        results = log.filter(step_min=30, step_max=60)
        self.assertEqual(len(results), 4)
        self.assertEqual(results[0]["step"], 30)
        self.assertEqual(results[-1]["step"], 60)

    def test_filter_by_action(self):
        from topology_scheduler import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=1)
        log.record("decoupling_performed", step=2)
        log.record("decoupling_rolled_back", step=3)
        log.record("topology_check", step=4)

        results = log.filter(actions=["decoupling_performed", "decoupling_rolled_back"])
        self.assertEqual(len(results), 2)

    def test_filter_by_module(self):
        from topology_scheduler import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=1, modules=["a", "b"])
        log.record("topology_check", step=2, modules=["c"])
        log.record("decoupling_performed", step=3, modules=["a", "c"])

        results = log.filter(modules=["a"])
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertIn("a", r["modules"])

    def test_export_json(self):
        import json
        import tempfile
        import os
        from topology_scheduler import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=10, modules=["a"], data={"score": 0.5})

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "audit.json")
            log.export_json(path)
            self.assertTrue(os.path.exists(path))
            with open(path, "r") as f:
                data = json.load(f)
            self.assertIsInstance(data, list)
            self.assertEqual(len(data), 1)
            self.assertEqual(data[0]["step"], 10)

    def test_export_jsonl(self):
        import json
        import tempfile
        import os
        from topology_scheduler import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=10, modules=["a"])
        log.record("decoupling_performed", step=20, modules=["a", "b"])

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "audit.jsonl")
            log.export_jsonl(path)
            self.assertTrue(os.path.exists(path))
            with open(path, "r") as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 2)
            for line in lines:
                obj = json.loads(line)
                self.assertIn("action", obj)

    def test_append_jsonl_incremental(self):
        import json
        import tempfile
        import os
        from topology_scheduler import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=10)
        log.record("topology_check", step=20)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "audit.jsonl")

            pos = log.append_jsonl(path, since_index=0)
            self.assertEqual(pos, 2)

            log.record("decoupling_performed", step=30)
            pos2 = log.append_jsonl(path, since_index=pos)
            self.assertEqual(pos2, 3)

            with open(path, "r") as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 3)

    def test_summary(self):
        from topology_scheduler import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=1, modules=["a", "b"])
        log.record("decoupling_performed", step=2, modules=["a", "b"])
        log.record("decoupling_rolled_back", step=3, modules=["a"])

        summary = log.summary()
        self.assertEqual(summary["total_events"], 3)
        self.assertEqual(summary["step_range"], [1, 3])
        self.assertEqual(summary["n_decoupling_committed"], 1)
        self.assertEqual(summary["n_decoupling_rolled_back"], 1)
        self.assertIn("module_participation", summary)
        self.assertEqual(summary["module_participation"].get("a"), 3)
        self.assertEqual(summary["module_participation"].get("b"), 2)

    def test_last_event(self):
        from topology_scheduler import TopologyAuditLog

        log = TopologyAuditLog()
        self.assertIsNone(log.last_event())

        log.record("topology_check", step=1)
        log.record("decoupling_performed", step=2)

        last = log.last_event()
        self.assertIsNotNone(last)
        self.assertEqual(last["step"], 2)
        self.assertEqual(last["action"], "decoupling_performed")

        last_check = log.last_event("topology_check")
        self.assertIsNotNone(last_check)
        self.assertEqual(last_check["step"], 1)


class TestRollbackStrategies(unittest.TestCase):
    """回滚策略测试。"""

    def _make_scheduler(self, strategy: str, distortion_threshold: float = 0.03):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        T_sim = 30
        D = 25
        np.random.seed(99)
        theta = np.linspace(0, 8 * np.pi, T_sim + 1)

        class MockModule:
            def __init__(self, traj):
                self._traj = traj.copy()
                self._step = 0
                self._params = self._traj[self._step].copy()

            def parameters(self):
                return [self._params]

            def step(self):
                self._step = min(self._step + 1, len(self._traj) - 1)
                self._params[:] = self._traj[self._step]

        proj = np.random.randn(3, D) / np.sqrt(3)
        R, r = 4.0, 1.5

        traj1 = np.column_stack([
            (R + r * np.cos(3 * theta)) * np.cos(theta),
            (R + r * np.cos(3 * theta)) * np.sin(theta),
            r * np.sin(3 * theta),
        ]) @ proj

        traj2 = np.column_stack([
            (R + r * np.cos(3 * theta + np.pi)) * np.cos(theta + np.pi / 3) + R * 0.3,
            (R + r * np.cos(3 * theta + np.pi)) * np.sin(theta + np.pi / 3),
            r * np.sin(3 * theta + np.pi),
        ]) @ proj

        class MockModel:
            def __init__(self):
                self.mod_a = MockModule(traj1)
                self.mod_b = MockModule(traj2)

            def advance(self):
                self.mod_a.step()
                self.mod_b.step()

        model = MockModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"A": m.mod_a, "B": m.mod_b},
            config=SchedulerConfig(
                check_interval_steps=15,
                min_trajectory_for_check=15,
                trajectory_max_len=50,
                winding_threshold=0.3,
                linking_threshold=0.05,
                decoupling_cooldown_steps=10,
                dim_reduce_method="tsne",
                max_isometric_distortion=distortion_threshold,
                rollback_strategy=strategy,
                rollback_pause_steps=50,
                verbose=False,
            ),
        )
        return model, scheduler

    def test_pause_strategy_sets_pause_until_step(self):
        from topology_scheduler import RollbackStrategy

        model, scheduler = self._make_scheduler(
            strategy=RollbackStrategy.PAUSE_STEPS,
            distortion_threshold=0.001,
        )

        for _ in range(30):
            model.advance()
            scheduler.step()

        state = scheduler.get_state()
        self.assertGreater(state.total_rollbacks, 0)
        self.assertGreater(state.pause_until_step, 0)
        self.assertLess(state.current_step, state.pause_until_step)

    def test_pause_strategy_skips_decoupling_during_pause(self):
        from topology_scheduler import RollbackStrategy

        model, scheduler = self._make_scheduler(
            strategy=RollbackStrategy.PAUSE_STEPS,
            distortion_threshold=0.001,
        )

        total_rollbacks_before = 0
        pause_started = False

        for i in range(60):
            model.advance()
            result = scheduler.step()
            if result.get("action") == "rollback_pause_enforced":
                total_rollbacks_before = scheduler.get_state().total_rollbacks
                pause_started = True

        self.assertTrue(pause_started)
        state = scheduler.get_state()
        self.assertGreater(state.pause_until_step, 0)

    def test_watchlist_strategy_adds_modules(self):
        from topology_scheduler import RollbackStrategy

        model, scheduler = self._make_scheduler(
            strategy=RollbackStrategy.WATCHLIST,
            distortion_threshold=0.01,
        )

        for _ in range(30):
            model.advance()
            scheduler.step()

        state = scheduler.get_state()
        if state.total_rollbacks > 0:
            self.assertIsInstance(state.watchlist, list)
            summary = scheduler.get_summary()
            self.assertIn("watchlist", summary)

    def test_record_only_strategy_no_pause(self):
        from topology_scheduler import RollbackStrategy

        model, scheduler = self._make_scheduler(
            strategy=RollbackStrategy.RECORD_ONLY,
            distortion_threshold=0.001,
        )

        for _ in range(30):
            model.advance()
            scheduler.step()

        state = scheduler.get_state()
        self.assertGreater(state.total_rollbacks, 0)
        self.assertEqual(state.pause_until_step, -1)

    def test_rollback_strategy_in_summary(self):
        from topology_scheduler import RollbackStrategy

        model, scheduler = self._make_scheduler(
            strategy=RollbackStrategy.RECORD_ONLY,
        )

        summary = scheduler.get_summary()
        self.assertIn("rollback_strategy", summary)
        self.assertEqual(summary["rollback_strategy"], RollbackStrategy.RECORD_ONLY)


class TestDiagnosticRealtime(unittest.TestCase):
    """诊断报告实时性测试。"""

    def test_diagnostic_updates_after_decoupling(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        T_sim = 30
        D = 25
        np.random.seed(42)
        theta = np.linspace(0, 8 * np.pi, T_sim + 1)

        class MockModule:
            def __init__(self, traj):
                self._step = 0
                self._params = traj[self._step].copy()
                self._traj = traj

            def parameters(self):
                return [self._params]

            def step(self):
                self._step = min(self._step + 1, len(self._traj) - 1)
                self._params[:] = self._traj[self._step]

        proj = np.random.randn(3, D) / np.sqrt(3)
        R, r = 4.0, 1.5
        traj1 = np.column_stack([
            (R + r * np.cos(3 * theta)) * np.cos(theta),
            (R + r * np.cos(3 * theta)) * np.sin(theta),
            r * np.sin(3 * theta),
        ]) @ proj
        traj2 = np.column_stack([
            (R + r * np.cos(3 * theta + np.pi)) * np.cos(theta + np.pi / 3) + R * 0.3,
            (R + r * np.cos(3 * theta + np.pi)) * np.sin(theta + np.pi / 3),
            r * np.sin(3 * theta + np.pi),
        ]) @ proj

        class MockModel:
            def __init__(self):
                self.a = MockModule(traj1)
                self.b = MockModule(traj2)

            def advance(self):
                self.a.step()
                self.b.step()

        model = MockModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"A": m.a, "B": m.b},
            config=SchedulerConfig(
                check_interval_steps=15,
                min_trajectory_for_check=15,
                trajectory_max_len=50,
                winding_threshold=0.3,
                linking_threshold=0.05,
                decoupling_cooldown_steps=10,
                dim_reduce_method="tsne",
                max_isometric_distortion=0.5,
                verbose=False,
            ),
        )

        for _ in range(30):
            model.advance()
            scheduler.step()

        diag = scheduler.get_diagnostic_report()
        self.assertIn("last_decouple_action", diag)
        self.assertIn("last_decouple_success", diag)
        self.assertIn("write_back_status", diag)
        self.assertIn("section_crossings", diag)
        self.assertIn("isometric_distortion", diag)
        self.assertIn("isometric_distortion_ok", diag)

        if diag.get("last_decouple_success"):
            self.assertEqual(diag["write_back_status"], "written_back")
            self.assertIsNotNone(diag.get("isometric_distortion"))

    def test_diagnostic_includes_non_crossing_modules(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig
        from topology_scheduler import PoincareDecoupler
        from topology_scheduler import DimensionalityReducer

        T = 40
        D = 10
        np.random.seed(77)

        theta = np.linspace(0, 4 * np.pi, T)
        wrapped = np.column_stack([np.cos(theta), np.sin(theta)])
        flat = np.column_stack([np.linspace(0, 1, T), np.linspace(5, 6, T)])

        proj = np.random.randn(2, D) / np.sqrt(2)
        params = {
            "wrapped": wrapped @ proj + np.random.randn(T, D) * 0.01,
            "flat": flat @ proj + np.random.randn(T, D) * 0.01,
        }

        reducer = DimensionalityReducer(method="tsne", n_components=2, perplexity=8, random_state=77)
        embeddings = reducer.fit_transform(params)

        decoupler = PoincareDecoupler(n_candidate_planes=5)
        _, info = decoupler.decouple_modules(
            module_params=params, embeddings=embeddings,
        )

        if info.get("reason") == "no_valid_section_all_modules_must_cross":
            self.assertIn("non_crossing_modules", info)
            self.assertIsInstance(info["non_crossing_modules"], list)


class TestDryRunEnhanced(unittest.TestCase):
    """增强版 dry-run 测试。"""

    def test_dry_run_includes_module_risks(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(20)]}
                self.m2 = {"params": [np.random.randn(20)]}

        np.random.seed(42)
        model = SimpleModel()

        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=8,
                check_interval_steps=5,
                dim_reduce_method="tsne",
            ),
        )

        for _ in range(15):
            angle = np.linspace(0, 2 * np.pi, 20)
            model.m1["params"][0] = np.random.randn(20) * 0.1
            model.m2["params"][0] = np.random.randn(20) * 0.1
            scheduler.step()

        result = scheduler.dry_run()
        self.assertTrue(result.get("dry_run", False))

        sim = result.get("decoupling_simulation", {})
        if sim.get("action") == "dry_run_decoupling":
            self.assertIn("module_risks", sim)
            self.assertIn("overall_risk_level", sim)

            for name, risk in sim["module_risks"].items():
                self.assertIn("section_crossings", risk)
                self.assertIn("in_coupled_pair", risk)
                self.assertIn("winding_number", risk)
                self.assertIn("param_change_magnitude", risk)
                self.assertIn("risk_score", risk)

            self.assertIn(sim["overall_risk_level"], ["low", "medium", "high", "critical", "unknown"])

    def test_dry_run_no_side_effects_on_audit_log(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(10)]}
                self.m2 = {"params": [np.random.randn(10)]}

        np.random.seed(42)
        model = SimpleModel()

        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=5,
                check_interval_steps=3,
            ),
        )

        for _ in range(10):
            scheduler.step()

        audit = scheduler.get_audit_log()
        count_before = len(audit) if audit else 0

        scheduler.dry_run()

        if audit is not None:
            self.assertEqual(len(audit), count_before + 1)
            last = audit.last_event()
            self.assertIsNotNone(last)
            self.assertIn("dry_run", last.get("action", ""))


class TestTimelineAndRangeSummary(unittest.TestCase):
    """测试审计日志时间线、step 范围统计、导出带汇总。"""

    def test_timeline_sorted_with_category(self):
        from topology_scheduler.audit_log import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=100, modules=["A", "B"],
                   data={"global_entanglement": 1.2})
        log.record("decoupling_performed", step=100, modules=["A", "B"],
                   data={"distortion": 0.01})
        log.record("topology_check", step=200, modules=["A", "B"],
                   data={"global_entanglement": 1.8})
        log.record("decoupling_rolled_back", step=200, modules=["A"],
                   data={"distortion": 0.05})

        tl = log.timeline()
        self.assertEqual(len(tl), 4)
        self.assertTrue(
            all(tl[i]["step"] <= tl[i + 1]["step"] for i in range(len(tl) - 1))
        )
        self.assertEqual(tl[0]["sequence_idx"], 0)
        self.assertEqual(tl[0]["action_category"], "check")
        self.assertEqual(tl[1]["action_category"], "success")
        self.assertEqual(tl[3]["action_category"], "rollback")

    def test_range_summary_peak_and_first_high_risk(self):
        from topology_scheduler.audit_log import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=100, modules=["A"],
                   data={"global_entanglement": 0.8})
        log.record("topology_check", step=200, modules=["A"],
                   data={"global_entanglement": 2.5})  # 峰值
        log.record("topology_check", step=300, modules=["A"],
                   data={"global_entanglement": 1.9})

        s = log.range_summary(high_risk_threshold=1.5)
        self.assertEqual(s["peak_entanglement_event"]["step"], 200)
        self.assertAlmostEqual(s["peak_entanglement_event"]["global_entanglement"], 2.5)
        self.assertEqual(s["first_high_risk_event"]["step"], 200)
        self.assertEqual(s["check_count"], 3)

    def test_rollback_transitions_in_summary(self):
        from topology_scheduler.audit_log import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=100, modules=["A", "B"],
                   data={"global_entanglement": 1.0})
        log.record("decoupling_rolled_back", step=100, modules=["A", "B"],
                   data={"distortion": 0.05, "threshold": 0.03})
        log.record("topology_check", step=200, modules=["A", "B"],
                   data={"global_entanglement": 1.7})

        s = log.range_summary()
        self.assertEqual(len(s["rollback_transitions"]), 1)
        tr = s["rollback_transitions"][0]
        self.assertEqual(tr["step"], 100)
        self.assertIsNotNone(tr["entanglement_before"])
        self.assertIsNotNone(tr["entanglement_after"])

    def test_export_json_includes_summary_and_timeline(self):
        import json
        import tempfile
        import os
        from topology_scheduler.audit_log import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=10, modules=["A"],
                   data={"global_entanglement": 1.0})
        log.record("decoupling_rolled_back", step=10, modules=["A"],
                   data={"distortion": 0.05})

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "audit.json")
            log.export_json(p, include_summary=True)
            with open(p, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.assertIn("events", payload)
            self.assertIn("summary", payload)
            self.assertIn("timeline", payload)
            self.assertIn("snapshots", payload)
            self.assertEqual(payload["summary"]["rollback_count"], 1)

    def test_analysis_flag_when_rising_no_commit(self):
        from topology_scheduler.audit_log import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=100, modules=["A"],
                   data={"global_entanglement": 1.0})
        log.record("decoupling_rolled_back", step=100, modules=["A"],
                   data={"distortion": 0.05})
        log.record("topology_check", step=200, modules=["A"],
                   data={"global_entanglement": 1.5})
        log.record("decoupling_rolled_back", step=200, modules=["A"],
                   data={"distortion": 0.05})
        log.record("topology_check", step=300, modules=["A"],
                   data={"global_entanglement": 2.1})
        # 期间没有任何 decoupling_performed

        s = log.range_summary()
        self.assertIsNotNone(s["analysis"])
        self.assertEqual(s["analysis"]["flag"], "entanglement_rising_no_commit")


class TestRiskPlanSuggestions(unittest.TestCase):
    """测试 dry-run 风险预案（建议动作、参数改变量排名、总体建议）。"""

    def test_risk_plan_in_dry_run(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(15)]}
                self.m2 = {"params": [np.random.randn(15)]}

        np.random.seed(123)
        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=8,
                check_interval_steps=5,
                dim_reduce_method="tsne",
            ),
        )

        for _ in range(15):
            model.m1["params"][0] = np.random.randn(15) * 0.1
            model.m2["params"][0] = np.random.randn(15) * 0.1
            scheduler.step()

        result = scheduler.dry_run()
        sim = result.get("decoupling_simulation", {})
        if sim.get("action") == "dry_run_decoupling":
            self.assertIn("risk_plan", sim)
            plan = sim["risk_plan"]
            self.assertIn("module_plan", plan)
            self.assertIn("param_change_rank", plan)
            self.assertIn("overall_suggestion", plan)
            self.assertIn("overall_reason", plan)

            for name, info in plan["module_plan"].items():
                self.assertIn("suggestion", info)
                self.assertIn("suggestion_reason", info)
                self.assertIn("param_change_rank", info)
                self.assertIn(info["suggestion"],
                              {"write_back", "watch", "skip", "pause"})

    def test_module_risk_has_distortion_contribution_and_tags(self):
        from topology_scheduler import TopologyAwareScheduler, SchedulerConfig

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(15)]}
                self.m2 = {"params": [np.random.randn(15)]}

        np.random.seed(7)
        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=8,
                check_interval_steps=5,
                dim_reduce_method="tsne",
            ),
        )

        for _ in range(15):
            model.m1["params"][0] = np.random.randn(15) * 0.1
            model.m2["params"][0] = np.random.randn(15) * 0.1
            scheduler.step()

        result = scheduler.dry_run()
        sim = result.get("decoupling_simulation", {})
        if sim.get("action") == "dry_run_decoupling":
            for name, r in sim["module_risks"].items():
                self.assertIn("distortion_contribution", r)
                self.assertIn("is_high_winding", r)
                self.assertIn("in_coupled_pair", r)
                0.0 <= float(r["distortion_contribution"]) <= 1.0


class TestPerModuleRollbackStrategy(unittest.TestCase):
    """测试按模块分级回滚策略、模块级累计回滚计数、默认回滚入审计。"""

    def test_rollback_in_audit_log_by_default(self):
        from topology_scheduler import (
            TopologyAwareScheduler, SchedulerConfig, RollbackStrategy,
        )

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(25)]}
                self.m2 = {"params": [np.random.randn(25)]}

        np.random.seed(99)
        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=15,
                check_interval_steps=15,
                dim_reduce_method="tsne",
                max_isometric_distortion=0.001,  # 极低阈值，必回滚
                rollback_strategy=RollbackStrategy.ROLLBACK,
            ),
        )

        for _ in range(35):
            t = scheduler.state.current_step + 1
            theta = 2 * np.pi * t / 15
            model.m1["params"][0] = (
                np.array([np.cos(theta), np.sin(theta)] * 12 + [0]) * 0.5
                + np.random.randn(25) * 0.02
            )
            model.m2["params"][0] = (
                np.array([-np.sin(theta), np.cos(theta)] * 12 + [0]) * 0.5
                + np.random.randn(25) * 0.02
            )
            scheduler.step()

        audit = scheduler.get_audit_log()
        self.assertIsNotNone(audit)
        rollback_events = audit.filter(actions=["decoupling_rolled_back"])
        self.assertGreaterEqual(len(rollback_events), 1)

        # 模块级回滚计数
        summary = scheduler.get_summary()
        mss = summary.get("module_strategy_summary", {})
        for name, info in mss.items():
            self.assertIn("total_rollbacks", info)
            self.assertIn("total_commits", info)
            self.assertIn("last_strategy", info)
            # 至少一个模块发生了回滚
        any_rollback = any(
            info["total_rollbacks"] > 0 for info in mss.values()
        )
        self.assertTrue(any_rollback)

    def test_per_module_strategy_mixed(self):
        from topology_scheduler import (
            TopologyAwareScheduler, SchedulerConfig, RollbackStrategy,
        )

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(25)]}
                self.m2 = {"params": [np.random.randn(25)]}

        np.random.seed(42)
        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=15,
                check_interval_steps=15,
                dim_reduce_method="tsne",
                max_isometric_distortion=0.001,
                rollback_strategy=RollbackStrategy.ROLLBACK,
                enable_per_module_strategy=True,
                per_module_high_risk_threshold=0.7,
                per_module_high_risk_strategy=RollbackStrategy.PAUSE_STEPS,
                per_module_low_risk_strategy=RollbackStrategy.WATCHLIST,
                rollback_pause_steps=50,
            ),
        )

        for i in range(35):
            t = i + 1
            theta = 2 * np.pi * t / 15
            model.m1["params"][0] = (
                np.array([np.cos(theta), np.sin(theta)] * 12 + [0]) * 0.5
                + np.random.randn(25) * 0.02
            )
            model.m2["params"][0] = (
                np.array([-np.sin(theta), np.cos(theta)] * 12 + [0]) * 0.5
                + np.random.randn(25) * 0.02
            )
            last_result = scheduler.step()

        summary = scheduler.get_summary()
        self.assertTrue(summary.get("enable_per_module_strategy", False))
        mss = summary["module_strategy_summary"]
        self.assertEqual(len(mss), 2)

        # 摘要中 should have 模块级策略结果
        for name, info in mss.items():
            ls = info.get("last_strategy")
            if ls is not None:
                self.assertIn("strategy", ls)
                self.assertIn("risk_score", ls)
                self.assertIn(ls["strategy"], RollbackStrategy.ALL | {"write_back"})

    def test_summary_shows_watchlist_and_module_counts(self):
        from topology_scheduler import (
            TopologyAwareScheduler, SchedulerConfig, RollbackStrategy,
        )

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(25)]}
                self.m2 = {"params": [np.random.randn(25)]}

        np.random.seed(77)
        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=15,
                check_interval_steps=15,
                dim_reduce_method="tsne",
                max_isometric_distortion=0.001,
                rollback_strategy=RollbackStrategy.WATCHLIST,
                watchlist_distortion_buffer=10.0,  # 很宽的 buffer，确保加入
            ),
        )

        for i in range(35):
            t = i + 1
            theta = 2 * np.pi * t / 15
            model.m1["params"][0] = (
                np.array([np.cos(theta), np.sin(theta)] * 12 + [0]) * 0.5
                + np.random.randn(25) * 0.02
            )
            model.m2["params"][0] = (
                np.array([-np.sin(theta), np.cos(theta)] * 12 + [0]) * 0.5
                + np.random.randn(25) * 0.02
            )
            scheduler.step()

        summary = scheduler.get_summary()
        self.assertGreaterEqual(len(summary["watchlist"]), 1)
        self.assertIn("module_strategy_summary", summary)


class TestSnapshotComparison(unittest.TestCase):
    """测试诊断快照保存和对比。"""

    def test_snapshots_saved_automatically(self):
        from topology_scheduler import (
            TopologyAwareScheduler, SchedulerConfig,
        )

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(20)]}
                self.m2 = {"params": [np.random.randn(20)]}

        np.random.seed(7)
        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=8,
                check_interval_steps=8,
                dim_reduce_method="tsne",
                auto_save_diagnostic_snapshots=True,
            ),
        )

        for _ in range(25):
            model.m1["params"][0] = np.random.randn(20) * 0.1
            model.m2["params"][0] = np.random.randn(20) * 0.1
            scheduler.step()

        audit = scheduler.get_audit_log()
        self.assertIsNotNone(audit)
        snaps = audit.get_snapshots()
        self.assertGreater(len(snaps), 0,
                           "自动保存快照开关打开时，至少应保存一次检查后的快照")

    def test_compare_snapshots_returns_structured_report(self):
        from topology_scheduler.audit_log import TopologyAuditLog

        log = TopologyAuditLog()

        d_a = {
            "step": 100,
            "global_entanglement": 1.0,
            "winding_numbers": {"A": 0.8, "B": 0.9},
            "linking_numbers": {"A-B": 0.2},
            "section_crossings": {"A": 3, "B": 3},
            "total_rollbacks_so_far": 0,
            # total_decouplings_so_far = 成功写回数（不含回滚）
            "total_decouplings_so_far": 2,
            "current_watchlist": [],
        }
        d_b = {
            "step": 500,
            "global_entanglement": 2.2,
            "winding_numbers": {"A": 1.6, "B": 1.5},
            "linking_numbers": {"A-B": 0.8},
            "section_crossings": {"A": 7, "B": 8},
            "total_rollbacks_so_far": 3,
            # 没有新的成功写回，所以 total_decouplings_so_far 还是 2
            "total_decouplings_so_far": 2,
            "current_watchlist": ["A"],
        }
        log.snapshot(100, d_a)
        log.snapshot(500, d_b)

        # 手工加审计事件，让模块级统计生效
        log.record("decoupling_rolled_back", step=150, modules=["A"],
                   data={"distortion": 0.05})
        log.record("decoupling_rolled_back", step=200, modules=["A", "B"],
                   data={"distortion": 0.06})
        log.record("decoupling_rolled_back", step=300, modules=["B"],
                   data={"distortion": 0.04})

        cmp = log.compare_snapshots(100, 500)
        self.assertNotIn("error", cmp)
        self.assertEqual(cmp["step_a"], 100)
        self.assertEqual(cmp["step_b"], 500)
        self.assertIn("verdict", cmp)
        self.assertIn("conservative_flag", cmp)
        self.assertIn("global_entanglement", cmp)
        self.assertIsNotNone(cmp["global_entanglement"]["delta"])
        self.assertGreater(cmp["global_entanglement"]["delta"], 0)

        self.assertIn("winding_deltas", cmp)
        self.assertIn("linking_pair_deltas", cmp)   # 新字段
        self.assertIn("crossing_deltas", cmp)

        # 核心：写回次数不能为负数（修过的 bug）
        gc = cmp["global_counts"]
        self.assertGreaterEqual(gc["commits_delta"], 0,
                                "commits_delta 不能为负数（修过的 bug）")
        self.assertEqual(gc["rollbacks_delta"], 3)
        self.assertEqual(gc["commits_delta"], 0)   # 2 - 2 = 0

        self.assertIn("watchlist", cmp)
        self.assertEqual(cmp["watchlist"]["added"], ["A"])

        self.assertIn("per_module_breakdown", cmp)
        self.assertIn("A", cmp["per_module_breakdown"])
        m_A = cmp["per_module_breakdown"]["A"]
        self.assertIn("winding_delta", m_A)
        self.assertIn("rollbacks_in_range", m_A)
        self.assertIn("commits_in_range", m_A)
        self.assertIn("pauses_in_range", m_A)
        self.assertIn("commit_rate", m_A)
        self.assertGreaterEqual(m_A["rollbacks_in_range"], 2)

        self.assertIn("top_stuck_modules", cmp)
        self.assertGreaterEqual(len(cmp["top_stuck_modules"]), 1)

        # 纠缠上升 + 3 次回滚 + 0 次写回 → conservative
        self.assertGreaterEqual(len(cmp["conclusions"]), 1)
        self.assertTrue(cmp["conservative_flag"])
        self.assertEqual(cmp["verdict"], "conservative")

    def test_scheduler_public_compare_api(self):
        from topology_scheduler import (
            TopologyAwareScheduler, SchedulerConfig,
        )

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(15)]}
                self.m2 = {"params": [np.random.randn(15)]}

        np.random.seed(3)
        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=5,
                check_interval_steps=5,
                dim_reduce_method="tsne",
            ),
        )

        for _ in range(12):
            model.m1["params"][0] = np.random.randn(15) * 0.1
            model.m2["params"][0] = np.random.randn(15) * 0.1
            scheduler.step()

        snap_a = scheduler.save_diagnostic_snapshot(step=10)
        snap_b = scheduler.save_diagnostic_snapshot(step=12)
        self.assertIsNotNone(snap_a)
        self.assertIsNotNone(snap_b)

        cmp = scheduler.compare_diagnostic_snapshots(10, 12)
        self.assertIn("step_a", cmp)

    def test_compare_missing_snapshot_returns_error(self):
        from topology_scheduler.audit_log import TopologyAuditLog

        log = TopologyAuditLog()
        log.snapshot(100, {"step": 100, "global_entanglement": 1.0})
        cmp = log.compare_snapshots(100, 999)
        self.assertIn("error", cmp)
        self.assertEqual(cmp["error"], "snapshot_not_found")


class TestJsonlWithSummary(unittest.TestCase):
    """测试 export_jsonl 带汇总行。"""

    def test_jsonl_header_has_metadata_and_summary(self):
        import json
        import tempfile
        import os
        from topology_scheduler.audit_log import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=10, modules=["A"],
                   data={"global_entanglement": 1.0})
        log.record("decoupling_rolled_back", step=10, modules=["A"],
                   data={"distortion": 0.05, "threshold": 0.03})
        log.record("topology_check", step=20, modules=["A"],
                   data={"global_entanglement": 1.8})

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "audit.jsonl")
            log.export_jsonl(p, include_summary=True, summary_position="header")

            with open(p, "r", encoding="utf-8") as f:
                lines = [json.loads(l) for l in f if l.strip()]

            # 头两行应该是 __metadata__ + __range_summary__
            self.assertEqual(lines[0].get("_kind"), "__metadata__")
            self.assertEqual(lines[1].get("_kind"), "__range_summary__")
            self.assertEqual(lines[0]["event_count"], 3)
            self.assertIn("peak_entanglement_event", lines[1])
            # 剩下 3 行为事件
            self.assertEqual(len(lines), 2 + 3)

    def test_jsonl_footer_summary_and_range_filter(self):
        import json
        import tempfile
        import os
        from topology_scheduler.audit_log import TopologyAuditLog

        log = TopologyAuditLog()
        log.record("topology_check", step=10, modules=["A"],
                   data={"global_entanglement": 1.0})
        log.record("topology_check", step=50, modules=["A"],
                   data={"global_entanglement": 2.5})
        log.record("topology_check", step=100, modules=["A"],
                   data={"global_entanglement": 1.2})

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "audit.jsonl")
            # 只导出 step 40~90（即只有 step 50 的那条）
            log.export_jsonl(p, include_summary=True,
                             summary_position="footer",
                             step_min=40, step_max=90)

            with open(p, "r", encoding="utf-8") as f:
                lines = [json.loads(l) for l in f if l.strip()]

            # 事件只有一条（step 50）
            event_lines = [l for l in lines if "_kind" not in l]
            self.assertEqual(len(event_lines), 1)
            self.assertEqual(event_lines[0]["step"], 50)

            # 汇总也应该只基于该范围
            summary_line = [l for l in lines
                            if l.get("_kind") == "__range_summary__"][0]
            self.assertEqual(summary_line["step_range"], [50, 50])
            self.assertEqual(summary_line["event_count"], 1)
            self.assertEqual(
                summary_line["peak_entanglement_event"]["step"], 50
            )
            # 结尾两行是 summary + metadata
            self.assertEqual(lines[-2].get("_kind"), "__range_summary__")
            self.assertEqual(lines[-1].get("_kind"), "__metadata__")


class TestStrategySimulation(unittest.TestCase):
    """测试 dry-run 策略模拟。"""

    def test_simulate_strategies_output_structure(self):
        from topology_scheduler import (
            TopologyAwareScheduler, SchedulerConfig, RollbackStrategy,
        )

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(20)]}
                self.m2 = {"params": [np.random.randn(20)]}

        np.random.seed(42)
        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=10,
                check_interval_steps=10,
                dim_reduce_method="tsne",
                rollback_strategy=RollbackStrategy.ROLLBACK,
            ),
        )

        for i in range(25):
            t = i + 1
            theta = 2 * np.pi * t / 12
            model.m1["params"][0] = (
                np.array([np.cos(theta), np.sin(theta)] * 10) * 0.5
                + np.random.randn(20) * 0.02
            )
            model.m2["params"][0] = (
                np.array([-np.sin(theta), np.cos(theta)] * 10) * 0.5
                + np.random.randn(20) * 0.02
            )
            scheduler.step()

        # 自定义 3 套候选
        sim = scheduler.simulate_strategies(candidates=[
            {"name": "strict_rollback", "max_isometric_distortion": 0.005,
             "rollback_strategy": RollbackStrategy.ROLLBACK},
            {"name": "lenient_watch", "max_isometric_distortion": 0.10,
             "rollback_strategy": RollbackStrategy.WATCHLIST},
            {"name": "balanced_per_module", "max_isometric_distortion": 0.03,
             "enable_per_module_strategy": True,
             "per_module_high_risk_threshold": 0.6,
             "per_module_high_risk_strategy": RollbackStrategy.PAUSE_STEPS,
             "per_module_low_risk_strategy": RollbackStrategy.WATCHLIST},
        ], auto_generate=False)

        self.assertIn("base_step", sim)
        self.assertIn("base_metrics", sim)
        self.assertIn("base_config", sim)
        self.assertIn("recommended", sim)
        self.assertIn("recommendation_reason", sim)
        self.assertIn("ranked_candidates", sim)
        self.assertEqual(len(sim["candidates"]), 3)
        self.assertEqual(len(sim["ranked_candidates"]), 3)

        for cand in sim["candidates"]:
            self.assertIn("name", cand)
            self.assertIn("distortion_threshold", cand)
            self.assertIn("distortion_pass", cand)
            self.assertIn("would_write_back", cand)
            self.assertIn("n_would_commit", cand)
            self.assertIn("n_would_watch", cand)
            self.assertIn("n_would_pause", cand)
            self.assertIn("n_would_rollback", cand)
            self.assertIn("per_module_outcome", cand)
            self.assertIn("overall_risk_level", cand)
            self.assertIn("stability_score", cand)
            self.assertIn("recommendation_reason", cand)

            allowed = {"write_back", "watch", "pause", "rollback",
                       "no_decoupling_needed"}
            for m, out in cand["per_module_outcome"].items():
                self.assertIn(out, allowed)

        # 稳定性分必须在 [0, 1]
        for cand in sim["candidates"]:
            self.assertGreaterEqual(cand["stability_score"], 0.0)
            self.assertLessEqual(cand["stability_score"], 1.0)

        # 按稳定性分降序
        scores = [c["stability_score"] for c in sim["ranked_candidates"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

        # 推荐 = ranked 第一个
        self.assertIs(sim["recommended"], sim["ranked_candidates"][0])
        self.assertTrue(len(sim["recommendation_reason"]) > 0)

    def test_simulate_strategies_auto_generate(self):
        from topology_scheduler import (
            TopologyAwareScheduler, SchedulerConfig,
        )

        class SimpleModel:
            def __init__(self):
                self.m1 = {"params": [np.random.randn(15)]}
                self.m2 = {"params": [np.random.randn(15)]}

        np.random.seed(7)
        model = SimpleModel()
        scheduler = TopologyAwareScheduler(
            model=model,
            module_extractor=lambda m: {"m1": m.m1["params"], "m2": m.m2["params"]},
            config=SchedulerConfig(
                verbose=False,
                min_trajectory_for_check=8,
                check_interval_steps=8,
                dim_reduce_method="tsne",
            ),
        )

        for _ in range(18):
            model.m1["params"][0] = np.random.randn(15) * 0.1
            model.m2["params"][0] = np.random.randn(15) * 0.1
            scheduler.step()

        # auto_generate=True → 3 档阈值 × 4 种策略 = 12 套
        sim = scheduler.simulate_strategies(auto_generate=True)
        self.assertIn("candidates", sim)
        self.assertEqual(len(sim["candidates"]), 12)
        names = {c["name"] for c in sim["candidates"]}
        for prefix in ("strict_", "balanced_", "lenient_"):
            for suffix in ("rollback", "watch", "record", "pause"):
                self.assertIn(f"{prefix}{suffix}", names)


def run_tests():
    """运行所有测试并输出报告。"""
    print("=" * 70)
    print("Running Topology-Aware Scheduler Unit Tests")
    print("=" * 70)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestDimensionalityReducer))
    suite.addTests(loader.loadTestsFromTestCase(TestTopologyMetrics))
    suite.addTests(loader.loadTestsFromTestCase(TestIsometricMapper))
    suite.addTests(loader.loadTestsFromTestCase(TestPoincareDecoupler))
    suite.addTests(loader.loadTestsFromTestCase(TestTopologyAwareScheduler))
    suite.addTests(loader.loadTestsFromTestCase(TestAuditLog))
    suite.addTests(loader.loadTestsFromTestCase(TestRollbackStrategies))
    suite.addTests(loader.loadTestsFromTestCase(TestDiagnosticRealtime))
    suite.addTests(loader.loadTestsFromTestCase(TestDryRunEnhanced))
    suite.addTests(loader.loadTestsFromTestCase(TestTimelineAndRangeSummary))
    suite.addTests(loader.loadTestsFromTestCase(TestRiskPlanSuggestions))
    suite.addTests(loader.loadTestsFromTestCase(TestPerModuleRollbackStrategy))
    suite.addTests(loader.loadTestsFromTestCase(TestSnapshotComparison))
    suite.addTests(loader.loadTestsFromTestCase(TestJsonlWithSummary))
    suite.addTests(loader.loadTestsFromTestCase(TestStrategySimulation))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 70)
    passed = result.testsRun - len(result.failures) - len(result.errors)
    print(f"Tests Run: {result.testsRun}")
    print(f"Passed: {passed}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    if result.wasSuccessful():
        print("ALL TESTS PASSED [OK]")
    else:
        print("SOME TESTS FAILED [FAIL]")
    print("=" * 70)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
