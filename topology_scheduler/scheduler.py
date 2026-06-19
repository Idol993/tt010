from __future__ import annotations

import time
from typing import (
    Dict, List, Optional, Tuple, Any, Callable,
    Union, TYPE_CHECKING,
)
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np

from .dim_reducer import DimensionalityReducer
from .topology_metrics import TopologyMetrics
from .poincare_decoupler import PoincareDecoupler
from .isometry import IsometricMapper

if TYPE_CHECKING:
    import torch
    from torch import nn


def _json_default(obj: Any) -> Any:
    """JSON序列化回调：处理numpy类型和不可序列化对象。"""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return str(obj)


@dataclass
class SchedulerConfig:
    """调度器配置。"""

    check_interval_steps: int = 100
    trajectory_max_len: int = 200
    min_trajectory_for_check: int = 20
    dim_reduce_method: str = "umap"
    dim_reduce_components: int = 2
    winding_threshold: float = 1.5
    linking_threshold: float = 0.3
    max_isometric_distortion: float = 0.03
    decoupling_cooldown_steps: int = 200
    enable_poincare_section: bool = True
    verbose: bool = True
    random_state: int = 42


@dataclass
class DecouplingEvent:
    """记录一次脱耦事件。"""

    step: int
    timestamp: float
    global_entanglement_before: float
    global_entanglement_after: float
    distortion: float
    coupled_pairs: List[Tuple[str, str]]
    rolled_back: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SchedulerState:
    """调度器运行时状态。"""

    current_step: int = 0
    last_check_step: int = -1
    last_decoupling_step: int = -99999
    total_decouplings: int = 0
    total_rollbacks: int = 0
    trajectory: Dict[str, List[np.ndarray]] = field(default_factory=lambda: defaultdict(list))
    history: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    decoupling_events: List[DecouplingEvent] = field(default_factory=list)
    module_param_shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    last_diagnostic: Dict[str, Any] = field(default_factory=dict)


class TopologyAwareScheduler:
    """
    拓扑感知训练调度器。

    核心功能：
    1. 周期性记录各模块参数形成轨迹
    2. 使用t-SNE/UMAP将高维轨迹降维到低维空间
    3. 计算环绕数和互缠绕度检测拓扑缠绕
    4. 超过阈值时触发庞加莱截面脱耦操作
    5. 确保脱耦后参数空间距离保持（误差<3%）
    6. 将解耦后的参数重新写回模型继续训练

    典型使用：
    ```python
    model = MultiModuleModel()
    optimizer = torch.optim.Adam(model.parameters())

    scheduler = TopologyAwareScheduler(
        model=model,
        module_extractor=lambda m: {
            "encoder": m.encoder,
            "decoder": m.decoder,
            "attention": m.attention,
        },
        config=SchedulerConfig(check_interval_steps=50),
    )

    for step in range(total_steps):
        loss = train_step(model, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        scheduler.step()
    ```
    """

    def __init__(
        self,
        model: Any,
        module_extractor: Callable[[Any], Dict[str, Any]],
        config: Optional[SchedulerConfig] = None,
        optimizer: Optional[Any] = None,
    ) -> None:
        self.model = model
        self.module_extractor = module_extractor
        self.config = config or SchedulerConfig()
        self.optimizer = optimizer

        self.state = SchedulerState()

        self.dim_reducer = DimensionalityReducer(
            method=self.config.dim_reduce_method,
            n_components=self.config.dim_reduce_components,
            random_state=self.config.random_state,
        )
        self.topology_metrics = TopologyMetrics(
            winding_threshold=self.config.winding_threshold,
            linking_threshold=self.config.linking_threshold,
        )
        self.isometry = IsometricMapper(
            max_distortion=self.config.max_isometric_distortion,
        )
        self.decoupler = PoincareDecoupler(isometry=self.isometry)

        self._detect_modules()
        self._initial_check()

    def _detect_modules(self) -> None:
        """检测模型中的模块并记录参数形状。"""
        modules = self.module_extractor(self.model)
        for name, module in modules.items():
            params = self._extract_module_params(module)
            self.state.module_param_shapes[name] = params.shape

        if self.config.verbose:
            print(f"[TopologyScheduler] Detected {len(modules)} modules:")
            for name, shape in self.state.module_param_shapes.items():
                param_count = np.prod(shape) if shape else 0
                print(f"  - {name}: {shape} = {param_count:,} params")

    def _initial_check(self) -> None:
        """初始化时的检查。"""
        n_modules = len(self.state.module_param_shapes)
        if n_modules < 2:
            print(f"[TopologyScheduler] Warning: Only {n_modules} module(s) detected. "
                  f"Topology analysis requires at least 2 modules.")

        total_params = sum(
            np.prod(s) for s in self.state.module_param_shapes.values()
        )
        if total_params > 1_000_000 and self.config.dim_reduce_method == "tsne":
            print(f"[TopologyScheduler] Warning: Large parameter count ({total_params:,}). "
                  f"Consider using UMAP for better performance.")

    def _extract_module_params(self, module: Any) -> np.ndarray:
        """
        从模块中提取展平后的参数向量。
        支持PyTorch nn.Module和通用的可迭代参数对象。
        """
        try:
            import torch
            if isinstance(module, torch.nn.Module):
                params = []
                for p in module.parameters():
                    params.append(p.detach().cpu().numpy().flatten())
                if params:
                    return np.concatenate(params)
                else:
                    return np.array([])
        except ImportError:
            pass

        if hasattr(module, "parameters"):
            params = []
            for p in module.parameters():
                if hasattr(p, "detach"):
                    p = p.detach()
                if hasattr(p, "cpu"):
                    p = p.cpu()
                if hasattr(p, "numpy"):
                    p = p.numpy()
                params.append(np.asarray(p).flatten())
            if params:
                return np.concatenate(params)

        if hasattr(module, "__iter__"):
            params = []
            for p in module:
                if hasattr(p, "detach"):
                    p = p.detach()
                if hasattr(p, "cpu"):
                    p = p.cpu()
                if hasattr(p, "numpy"):
                    p = p.numpy()
                params.append(np.asarray(p).flatten())
            if params:
                return np.concatenate(params)

        arr = np.asarray(module).flatten()
        return arr.astype(np.float64)

    def _apply_params_to_module(self, module: Any, flat_params: np.ndarray) -> None:
        """
        将展平后的参数向量写回模块。
        """
        idx = 0

        try:
            import torch
            if isinstance(module, torch.nn.Module):
                for p in module.parameters():
                    p_np = p.detach().cpu().numpy()
                    size = p_np.size
                    chunk = flat_params[idx:idx + size].reshape(p_np.shape).astype(p_np.dtype)
                    with torch.no_grad():
                        p.copy_(torch.from_numpy(chunk).to(p.device))
                    idx += size
                return
        except ImportError:
            pass

        if hasattr(module, "parameters"):
            for p in module.parameters():
                if hasattr(p, "detach"):
                    p_data = p.detach()
                else:
                    p_data = p
                if hasattr(p_data, "cpu"):
                    p_data = p_data.cpu()
                if hasattr(p_data, "numpy"):
                    p_np = p_data.numpy()
                else:
                    p_np = np.asarray(p_data)
                size = p_np.size
                chunk = flat_params[idx:idx + size].reshape(p_np.shape)

                if hasattr(p, "copy_"):
                    try:
                        import torch
                        with torch.no_grad():
                            p.copy_(torch.from_numpy(chunk.astype(p_np.dtype)).to(p.device))
                    except Exception:
                        p[:] = chunk
                else:
                    p[:] = chunk
                idx += size
            return

        if hasattr(module, "__iter__"):
            for i, p in enumerate(module):
                if hasattr(p, "detach"):
                    p_data = p.detach()
                else:
                    p_data = p
                if hasattr(p_data, "numpy"):
                    p_np = p_data.numpy()
                else:
                    p_np = np.asarray(p_data)
                size = p_np.size
                chunk = flat_params[idx:idx + size].reshape(p_np.shape)
                if hasattr(p, "copy_"):
                    p.copy_(chunk)
                else:
                    p[:] = chunk
                idx += size
            return

    def step(self, extra_metrics: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        每步训练后调用。记录参数轨迹，周期性检测缠绕并可能触发脱耦。

        Args:
            extra_metrics: 可选的额外训练指标（如loss、accuracy等）

        Returns:
            包含本步操作信息的字典
        """
        self.state.current_step += 1
        step = self.state.current_step
        result: Dict[str, Any] = {
            "step": step,
            "action": "record_trajectory",
        }

        self._record_trajectory()

        if extra_metrics:
            for key, val in extra_metrics.items():
                self.state.history[key].append(float(val))

        should_check = (
            step - self.state.last_check_step >= self.config.check_interval_steps
            and self._has_sufficient_trajectory()
        )

        if should_check:
            result.update(self._perform_topology_check())
            self.state.last_check_step = step

        return result

    def _record_trajectory(self) -> None:
        """记录当前各模块的参数到轨迹中。"""
        modules = self.module_extractor(self.model)
        for name, module in modules.items():
            params = self._extract_module_params(module)
            self.state.trajectory[name].append(params)

            max_len = self.config.trajectory_max_len
            if len(self.state.trajectory[name]) > max_len:
                self.state.trajectory[name] = self.state.trajectory[name][-max_len:]

    def _has_sufficient_trajectory(self) -> bool:
        """检查是否有足够的轨迹数据用于拓扑分析。"""
        if not self.state.trajectory:
            return False

        min_len = min(
            len(traj) for traj in self.state.trajectory.values()
        ) if self.state.trajectory else 0

        return min_len >= self.config.min_trajectory_for_check

    def _collect_trajectory_arrays(self) -> Dict[str, np.ndarray]:
        """将轨迹列表收集为numpy数组。"""
        arrays: Dict[str, np.ndarray] = {}
        min_len = min(
            len(traj) for traj in self.state.trajectory.values()
        )
        for name, traj in self.state.trajectory.items():
            arrays[name] = np.array(traj[-min_len:])
        return arrays

    def _perform_topology_check(self) -> Dict[str, Any]:
        """执行完整的拓扑检查流程。"""
        step = self.state.current_step
        check_result: Dict[str, Any] = {
            "action": "topology_check",
            "step": step,
        }

        if self.config.verbose:
            print(f"\n[TopologyScheduler] Step {step}: Running topology analysis...")

        trajectory_arrays = self._collect_trajectory_arrays()

        if self.config.verbose:
            total_points = sum(t.shape[0] for t in trajectory_arrays.values())
            dim = list(trajectory_arrays.values())[0].shape[1]
            print(f"  Trajectory: {total_points} points total, dim={dim}")

        t0 = time.time()
        embeddings = self.dim_reducer.fit_transform(trajectory_arrays)
        t_dim = time.time() - t0

        metrics = self.topology_metrics.compute_all_metrics(embeddings)
        t_met = time.time() - t0 - t_dim

        check_result["dim_reduce_time"] = t_dim
        check_result["metrics_time"] = t_met
        check_result["winding_numbers"] = metrics["winding_numbers"]
        check_result["linking_numbers"] = {
            f"{a}-{b}": v for (a, b), v in metrics["linking_numbers"].items()
        }
        check_result["global_entanglement"] = metrics["global_entanglement"]
        check_result["coupled_pairs"] = metrics["coupled_pairs"]
        check_result["needs_decoupling"] = metrics["needs_decoupling"]

        self.state.history["global_entanglement"].append(metrics["global_entanglement"])
        self.state.history["n_coupled_pairs"].append(len(metrics["coupled_pairs"]))

        if self.config.verbose:
            print(f"  Dim reduce: {t_dim:.2f}s, Metrics: {t_met:.3f}s")
            print(f"  Global entanglement index: {metrics['global_entanglement']:.4f}")
            if metrics["winding_numbers"]:
                print(f"  Winding numbers: max={max(metrics['winding_numbers'].values()):.3f}, "
                      f"mean={np.mean(list(metrics['winding_numbers'].values())):.3f}")
            if metrics["linking_numbers"]:
                links = list(metrics["linking_numbers"].values())
                print(f"  Linking numbers: max={max(links):.3f}, mean={np.mean(links):.3f}")
            print(f"  Coupled pairs: {metrics['coupled_pairs']}")

        can_decouple = (
            metrics["needs_decoupling"]
            and self.config.enable_poincare_section
            and (step - self.state.last_decoupling_step) >= self.config.decoupling_cooldown_steps
        )

        self._update_diagnostic(
            embeddings, metrics, check_result, can_decouple
        )

        if can_decouple:
            decouple_result = self._perform_decoupling(
                trajectory_arrays, embeddings, metrics
            )
            check_result.update(decouple_result)
        elif metrics["needs_decoupling"]:
            remaining = self.config.decoupling_cooldown_steps - (step - self.state.last_decoupling_step)
            check_result["action"] = "decoupling_cooldown"
            check_result["cooldown_remaining_steps"] = max(0, remaining)
            if self.config.verbose:
                print(f"  Decoupling needed but in cooldown: {max(0, remaining)} steps remaining")

        return check_result

    def _perform_decoupling(
        self,
        trajectory_arrays: Dict[str, np.ndarray],
        embeddings: Dict[str, np.ndarray],
        metrics: Dict,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        执行庞加莱截面脱耦操作。

        安全闸门机制：
        - 保距误差超过配置上限时，不将新参数写回模型，标记 rolled_back=True
        - 保留原来的轨迹和模型参数不变
        - 只有误差达标时才正常写回并记录脱耦事件

        Args:
            trajectory_arrays: 各模块参数轨迹
            embeddings: 低维嵌入
            metrics: 拓扑度量结果
            dry_run: 为True时只分析不写回，用于预判
        """
        step = self.state.current_step
        coupled_pairs = metrics["coupled_pairs"]
        entanglement_before = metrics["global_entanglement"]

        if self.config.verbose:
            prefix = "[DRY-RUN] " if dry_run else ""
            print(f"\n  {prefix}=== Triggering Poincare Section Decoupling ===")
            print(f"  {prefix}Coupled module pairs: {coupled_pairs}")

        t0 = time.time()

        decoupled_arrays, info = self.decoupler.decouple_modules(
            module_params=trajectory_arrays,
            embeddings=embeddings,
            coupled_pairs=coupled_pairs if coupled_pairs else None,
        )

        if info.get("skipped", False):
            return {
                "action": "decoupling_skipped",
                "reason": info.get("reason", "unknown"),
                "dry_run": dry_run,
            }

        t_decouple = time.time() - t0

        distortion = info.get("distortion", -1)
        max_distortion = info.get("max_distortion", distortion)
        distortion_ok = info.get("distortion_ok", False)
        should_rollback = not distortion_ok

        if dry_run:
            entanglement_after = entanglement_before
            write_back_success = False

            if self.config.verbose:
                print(f"  [DRY-RUN] Decoupling simulation completed in {t_decouple:.2f}s")
                print(f"  [DRY-RUN] Isometric distortion: {distortion:.4f} "
                      f"(max: {max_distortion:.4f})")
                print(f"  [DRY-RUN] Distortion threshold: {self.config.max_isometric_distortion:.4f}")
                print(f"  [DRY-RUN] Would write back: {not should_rollback}")
                if "section_intersections" in info:
                    print(f"  [DRY-RUN] Section intersections: {info['section_intersections']}")

            result = {
                "action": "dry_run_decoupling",
                "dry_run": True,
                "decouple_time": t_decouple,
                "entanglement_before": entanglement_before,
                "distortion": distortion,
                "max_distortion": max_distortion,
                "distortion_ok": distortion_ok,
                "would_write_back": not should_rollback,
                "would_rollback": should_rollback,
                "coupled_pairs": coupled_pairs,
                "decoupled_modules": list(info.get("section_intersections", {}).keys()),
                "section_intersections": info.get("section_intersections", {}),
                "section_normal_shape": list(info["section_normal"].shape) if "section_normal" in info else None,
            }
            return result

        if should_rollback:
            self.state.total_rollbacks += 1

            event = DecouplingEvent(
                step=step,
                timestamp=time.time(),
                global_entanglement_before=entanglement_before,
                global_entanglement_after=entanglement_before,
                distortion=distortion,
                coupled_pairs=list(coupled_pairs),
                rolled_back=True,
                info=info,
            )
            self.state.decoupling_events.append(event)

            self.state.history["decoupling_triggered"].append(1.0)
            self.state.history["distortion"].append(distortion)
            self.state.history["entanglement_reduction"].append(0.0)
            self.state.history["rollbacks"].append(1.0)

            if self.config.verbose:
                print(f"  Decoupling ROLLED BACK in {t_decouple:.2f}s")
                print(f"  Isometric distortion: {distortion:.4f} (max: {max_distortion:.4f}) "
                      f"EXCEEDS threshold {self.config.max_isometric_distortion:.4f}")
                print(f"  Model parameters NOT modified. Original trajectory preserved.")
                if "section_intersections" in info:
                    print(f"  Section intersections: {info['section_intersections']}")

            result = {
                "action": "decoupling_rolled_back",
                "decouple_time": t_decouple,
                "entanglement_before": entanglement_before,
                "entanglement_after": entanglement_before,
                "entanglement_reduction": 0.0,
                "distortion": distortion,
                "max_distortion": max_distortion,
                "distortion_ok": False,
                "rolled_back": True,
                "coupled_pairs": coupled_pairs,
                "decoupled_modules": list(info.get("section_intersections", {}).keys()),
                "total_decouplings": self.state.total_decouplings,
                "total_rollbacks": self.state.total_rollbacks,
            }
            return result

        modules = self.module_extractor(self.model)
        for name, module in modules.items():
            if name in decoupled_arrays:
                original_dim = trajectory_arrays[name].shape[1]

                if decoupled_arrays[name].shape[1] >= original_dim:
                    final_params = decoupled_arrays[name][-1, :original_dim]
                else:
                    final_params = np.zeros(original_dim)
                    n_min = min(original_dim, decoupled_arrays[name].shape[1])
                    final_params[:n_min] = decoupled_arrays[name][-1, :n_min]

                self._apply_params_to_module(module, final_params)

                self._update_trajectory_after_decoupling(
                    name, decoupled_arrays[name], trajectory_arrays[name]
                )

        new_embeddings = self.dim_reducer.fit_transform(
            self._collect_trajectory_arrays()
        )
        new_metrics = self.topology_metrics.compute_all_metrics(new_embeddings)
        entanglement_after = new_metrics["global_entanglement"]

        self.state.last_decoupling_step = step
        self.state.total_decouplings += 1

        event = DecouplingEvent(
            step=step,
            timestamp=time.time(),
            global_entanglement_before=entanglement_before,
            global_entanglement_after=entanglement_after,
            distortion=distortion,
            coupled_pairs=list(coupled_pairs),
            rolled_back=False,
            info=info,
        )
        self.state.decoupling_events.append(event)

        self.state.history["decoupling_triggered"].append(1.0)
        self.state.history["distortion"].append(distortion)
        self.state.history["entanglement_reduction"].append(
            max(0, entanglement_before - entanglement_after)
        )

        if self.config.verbose:
            print(f"  Decoupling completed in {t_decouple:.2f}s")
            print(f"  Entanglement: {entanglement_before:.4f} -> {entanglement_after:.4f} "
                  f"(reduction: {max(0, entanglement_before - entanglement_after):.4f})")
            print(f"  Isometric distortion: {distortion:.4f} (max: {max_distortion:.4f})")
            print(f"  Distortion OK: True — parameters written back successfully")
            if "section_intersections" in info:
                print(f"  Section intersections: {info['section_intersections']}")

        result = {
            "action": "decoupling_performed",
            "decouple_time": t_decouple,
            "entanglement_before": entanglement_before,
            "entanglement_after": entanglement_after,
            "entanglement_reduction": max(0, entanglement_before - entanglement_after),
            "distortion": distortion,
            "max_distortion": max_distortion,
            "distortion_ok": True,
            "rolled_back": False,
            "decoupled_modules": list(info.get("section_intersections", {}).keys()),
            "total_decouplings": self.state.total_decouplings,
            "total_rollbacks": self.state.total_rollbacks,
            "section_normal_shape": list(info["section_normal"].shape) if "section_normal" in info else None,
        }

        return result

    def _update_trajectory_after_decoupling(
        self,
        module_name: str,
        decoupled_trajectory: np.ndarray,
        original_trajectory: np.ndarray,
    ) -> None:
        """
        脱耦后更新模块的参数轨迹。

        使用插值平滑过渡，避免轨迹出现不连续跳变。
        """
        T = decoupled_trajectory.shape[0]
        orig_D = original_trajectory.shape[1]

        adjusted = np.zeros_like(original_trajectory)

        if decoupled_trajectory.shape[1] >= orig_D:
            adjusted = decoupled_trajectory[:, :orig_D]
        else:
            d_new = decoupled_trajectory.shape[1]
            blend_window = min(10, T)

            for t in range(T):
                if t < T - blend_window:
                    adjusted[t] = original_trajectory[t]
                else:
                    alpha = (t - (T - blend_window)) / blend_window
                    mixed = np.zeros(orig_D)
                    mixed[:d_new] = (1 - alpha) * original_trajectory[t, :d_new] + alpha * decoupled_trajectory[t, :d_new]
                    if orig_D > d_new:
                        mixed[d_new:] = original_trajectory[t, d_new:]
                    adjusted[t] = mixed

        trajectory_list = list(adjusted)
        max_len = self.config.trajectory_max_len
        if len(trajectory_list) > max_len:
            trajectory_list = trajectory_list[-max_len:]
        self.state.trajectory[module_name] = trajectory_list

    def get_state(self) -> SchedulerState:
        """获取调度器的完整运行时状态。"""
        return self.state

    def get_summary(self) -> Dict[str, Any]:
        """获取调度器的摘要统计。"""
        step = self.state.current_step
        total_decouplings = self.state.total_decouplings
        total_rollbacks = self.state.total_rollbacks
        events = self.state.decoupling_events

        committed_events = [e for e in events if not e.rolled_back]
        rolled_back_events = [e for e in events if e.rolled_back]

        avg_distortion = float(np.mean([e.distortion for e in committed_events])) if committed_events else 0.0
        max_distortion = float(np.max([e.distortion for e in committed_events])) if committed_events else 0.0

        avg_reduction = float(np.mean([
            e.global_entanglement_before - e.global_entanglement_after
            for e in committed_events
        ])) if committed_events else 0.0

        return {
            "current_step": step,
            "total_decouplings": total_decouplings,
            "total_rollbacks": total_rollbacks,
            "total_committed_decouplings": len(committed_events),
            "last_decoupling_step": self.state.last_decoupling_step,
            "avg_isometric_distortion": avg_distortion,
            "max_isometric_distortion": max_distortion,
            "avg_entanglement_reduction": avg_reduction,
            "modules": list(self.state.module_param_shapes.keys()),
            "trajectory_lengths": {
                n: len(t) for n, t in self.state.trajectory.items()
            },
        }

    def save_topology_plot(
        self,
        save_path: str,
        use_latest: bool = True,
    ) -> None:
        """
        保存当前拓扑结构的可视化图。
        """
        trajectory_arrays = self._collect_trajectory_arrays()
        if not trajectory_arrays:
            print("[TopologyScheduler] No trajectory for plotting")
            return

        embeddings = self.dim_reducer.fit_transform(trajectory_arrays)
        self.topology_metrics.plot_topology(embeddings, save_path=save_path)

    def reset(self) -> None:
        """重置调度器状态（但保留配置和检测到的模块）。"""
        self.state = SchedulerState(
            module_param_shapes=dict(self.state.module_param_shapes),
        )

    def force_decoupling(self) -> Dict[str, Any]:
        """
        强制执行一次脱耦操作（忽略冷却和阈值）。
        主要用于调试或紧急情况。
        """
        if not self._has_sufficient_trajectory():
            return {
                "action": "force_decoupling_failed",
                "reason": "insufficient_trajectory",
                "required": self.config.min_trajectory_for_check,
                "current": min((len(t) for t in self.state.trajectory.values()), default=0),
            }

        trajectory_arrays = self._collect_trajectory_arrays()
        embeddings = self.dim_reducer.fit_transform(trajectory_arrays)
        metrics = self.topology_metrics.compute_all_metrics(embeddings)

        return self._perform_decoupling(trajectory_arrays, embeddings, metrics)

    def dry_run(self) -> Dict[str, Any]:
        """
        Dry-run 模式：只分析和模拟脱耦，不改模型参数也不动优化器。

        返回结果包含：
        - 哪些模块会被判定为缠绕（coupled_pairs）
        - 预计保距误差是多少（distortion / max_distortion）
        - 是否满足写回条件（would_write_back / would_rollback）
        - 截面穿越次数（section_intersections）

        适用于训练前预判或在需要评估时使用，完全无副作用。
        """
        if not self._has_sufficient_trajectory():
            return {
                "action": "dry_run_failed",
                "reason": "insufficient_trajectory",
                "required": self.config.min_trajectory_for_check,
                "current": min((len(t) for t in self.state.trajectory.values()), default=0),
            }

        trajectory_arrays = self._collect_trajectory_arrays()
        embeddings = self.dim_reducer.fit_transform(trajectory_arrays)
        metrics = self.topology_metrics.compute_all_metrics(embeddings)

        result: Dict[str, Any] = {
            "action": "dry_run_analysis",
            "dry_run": True,
            "step": self.state.current_step,
            "global_entanglement": metrics["global_entanglement"],
            "winding_numbers": metrics["winding_numbers"],
            "linking_numbers": {
                f"{a}-{b}": v for (a, b), v in metrics["linking_numbers"].items()
            },
            "coupled_pairs": metrics["coupled_pairs"],
            "needs_decoupling": metrics["needs_decoupling"],
            "high_winding_modules": metrics["high_winding_modules"],
        }

        if metrics["needs_decoupling"]:
            decouple_result = self._perform_decoupling(
                trajectory_arrays, embeddings, metrics, dry_run=True
            )
            result["decoupling_simulation"] = decouple_result
        else:
            result["decoupling_simulation"] = {
                "action": "dry_run_no_decoupling_needed",
                "dry_run": True,
                "message": "Current topology metrics do not exceed decoupling thresholds.",
            }

        if self.config.verbose:
            print(f"\n[DRY-RUN] Step {self.state.current_step}: Analysis complete")
            print(f"  Global entanglement: {metrics['global_entanglement']:.4f}")
            print(f"  Coupled pairs: {metrics['coupled_pairs']}")
            sim = result.get("decoupling_simulation", {})
            if sim.get("action") == "dry_run_decoupling":
                print(f"  Simulated distortion: {sim.get('distortion', 'N/A'):.4f} "
                      f"(max: {sim.get('max_distortion', 'N/A'):.4f})")
                print(f"  Would write back: {sim.get('would_write_back', 'N/A')}")

        return result

    def get_diagnostic_report(self) -> Dict[str, Any]:
        """
        获取最近一次拓扑分析的诊断报告。

        报告内容涵盖：
        - 降维方法与配置
        - 各模块的环绕数
        - 模块间的互缠绕度
        - 截面穿越次数（如果执行了脱耦）
        - 保距误差
        - 是否写回成功

        所有值均为 JSON 可序列化类型，可直接 json.dumps() 导出。
        """
        diag = dict(self.state.last_diagnostic)
        if not diag:
            return {
                "status": "no_data",
                "message": "No topology analysis has been performed yet. "
                           "Call step() enough times to trigger a check.",
            }
        return diag

    def save_diagnostic_report(self, path: str) -> str:
        """
        将诊断报告保存为 JSON 文件。

        Args:
            path: 保存路径（如 "diagnostics/step_1000.json"）

        Returns:
            保存的文件路径
        """
        import json
        import os

        report = self.get_diagnostic_report()

        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=_json_default)

        if self.config.verbose:
            print(f"[TopologyScheduler] Diagnostic report saved to {path}")

        return path

    def _update_diagnostic(
        self,
        embeddings: Dict[str, np.ndarray],
        metrics: Dict,
        check_result: Dict[str, Any],
        can_decouple: bool,
    ) -> None:
        """更新内部诊断数据快照（每次拓扑检查后调用）。"""
        step = self.state.current_step

        winding = {}
        for k, v in metrics["winding_numbers"].items():
            winding[k] = float(v)

        linking = {}
        for (a, b), v in metrics["linking_numbers"].items():
            linking[f"{a}-{b}"] = float(v)

        section_crossings = {}
        distortion = None
        distortion_ok = None
        write_back_status = "not_attempted"

        last_event = self.state.decoupling_events[-1] if self.state.decoupling_events else None
        if last_event and last_event.step == step:
            section_crossings = last_event.info.get("section_intersections", {})
            distortion = float(last_event.distortion)
            if last_event.rolled_back:
                distortion_ok = False
                write_back_status = "rolled_back"
            else:
                distortion_ok = True
                write_back_status = "written_back"

        diag = {
            "step": step,
            "timestamp": time.time(),
            "dim_reduce_method": self.config.dim_reduce_method,
            "dim_reduce_components": self.config.dim_reduce_components,
            "global_entanglement": float(metrics["global_entanglement"]),
            "winding_numbers": winding,
            "linking_numbers": linking,
            "coupled_pairs": [f"{a}-{b}" for (a, b) in metrics["coupled_pairs"]],
            "high_winding_modules": metrics["high_winding_modules"],
            "needs_decoupling": metrics["needs_decoupling"],
            "can_decouple": can_decouple,
            "section_crossings": section_crossings,
            "isometric_distortion": distortion,
            "isometric_distortion_ok": distortion_ok,
            "max_isometric_distortion_config": self.config.max_isometric_distortion,
            "write_back_status": write_back_status,
            "total_decouplings_so_far": self.state.total_decouplings,
            "total_rollbacks_so_far": self.state.total_rollbacks,
        }

        self.state.last_diagnostic = diag
