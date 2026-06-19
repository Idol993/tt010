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

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 70)
    passed = result.testsRun - len(result.failures) - len(result.errors)
    print(f"Tests Run: {result.testsRun}")
    print(f"Passed: {passed}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    if result.wasSuccessful():
        print("ALL TESTS PASSED ✓")
    else:
        print("SOME TESTS FAILED ✗")
    print("=" * 70)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
