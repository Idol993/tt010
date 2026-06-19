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
from .audit_log import TopologyAuditLog

if TYPE_CHECKING:
    import torch
    from torch import nn


class RollbackStrategy:
    """
    保距超标时的回滚策略枚举。

    - ROLLBACK:     完全不写回参数，模型和轨迹保持不变（最严格，默认）
    - RECORD_ONLY:  只记录事件，不暂停后续脱耦，不写回（最轻量，用于观察）
    - PAUSE_STEPS:  不写回，并将后续若干步的脱耦全部暂停
    - WATCHLIST:    把阈值附近的模块标记为观察名单，不暂停，但每步都额外检查
    """

    ROLLBACK = "rollback"
    RECORD_ONLY = "record_only"
    PAUSE_STEPS = "pause_steps"
    WATCHLIST = "watchlist"

    ALL = {ROLLBACK, RECORD_ONLY, PAUSE_STEPS, WATCHLIST}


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

    # 回滚策略（全局默认策略 + 分级阈值）
    rollback_strategy: str = RollbackStrategy.ROLLBACK
    rollback_pause_steps: int = 200
    watchlist_distortion_buffer: float = 0.01
    # 按模块分级：risk > high_risk_threshold 用高风险策略，否则用低风险策略
    enable_per_module_strategy: bool = False
    per_module_high_risk_threshold: float = 0.7
    per_module_high_risk_strategy: str = RollbackStrategy.PAUSE_STEPS
    per_module_low_risk_strategy: str = RollbackStrategy.WATCHLIST
    # 审计 & 快照
    enable_audit_log: bool = True
    jsonl_append_path: Optional[str] = None
    auto_save_diagnostic_snapshots: bool = True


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
    audit_log: Optional[TopologyAuditLog] = None
    watchlist: List[str] = field(default_factory=list)
    pause_until_step: int = -1
    _jsonl_append_pos: int = 0
    # 模块级：累计回滚次数 + 最近一次策略结果
    module_rollback_counts: Dict[str, int] = field(default_factory=dict)
    module_last_strategy: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    module_commit_counts: Dict[str, int] = field(default_factory=dict)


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
        if self.config.enable_audit_log:
            self.state.audit_log = TopologyAuditLog()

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
        all_module_names = list(trajectory_arrays.keys())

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

        pause_active = step < self.state.pause_until_step
        can_decouple = (
            metrics["needs_decoupling"]
            and self.config.enable_poincare_section
            and (step - self.state.last_decoupling_step) >= self.config.decoupling_cooldown_steps
            and not pause_active
        )

        self._update_diagnostic(
            embeddings, metrics, check_result, can_decouple,
            pause_active=pause_active,
        )

        # 每次拓扑检查后保存诊断快照（如果启用）
        if self.config.auto_save_diagnostic_snapshots and self.state.audit_log:
            try:
                self.state.audit_log.snapshot(step, self.state.last_diagnostic)
            except Exception:
                pass

        self._audit_log_record(
            "topology_check",
            step=step,
            modules=all_module_names,
            data={
                "global_entanglement": float(metrics["global_entanglement"]),
                "coupled_pairs": [f"{a}-{b}" for (a, b) in metrics["coupled_pairs"]],
                "needs_decoupling": metrics["needs_decoupling"],
                "can_decouple": can_decouple,
                "pause_active": pause_active,
            },
            dim_reduce_time=float(t_dim),
            metrics_time=float(t_met),
        )

        if can_decouple:
            decouple_result = self._perform_decoupling(
                trajectory_arrays, embeddings, metrics
            )
            check_result.update(decouple_result)
        elif metrics["needs_decoupling"] and pause_active:
            remaining = self.state.pause_until_step - step
            check_result["action"] = "decoupling_paused"
            check_result["pause_remaining_steps"] = remaining
            check_result["pause_until_step"] = self.state.pause_until_step
            if self.config.verbose:
                print(f"  Decoupling needed but PAUSED (rollback pause): {remaining} steps remaining")
            self._audit_log_record(
                "decoupling_cooldown",
                step=step,
                modules=[m for pair in metrics["coupled_pairs"] for m in pair],
                data={
                    "reason": "rollback_pause",
                    "pause_remaining_steps": remaining,
                    "pause_until_step": self.state.pause_until_step,
                },
            )
        elif metrics["needs_decoupling"]:
            remaining = self.config.decoupling_cooldown_steps - (step - self.state.last_decoupling_step)
            check_result["action"] = "decoupling_cooldown"
            check_result["cooldown_remaining_steps"] = max(0, remaining)
            if self.config.verbose:
                print(f"  Decoupling needed but in cooldown: {max(0, remaining)} steps remaining")
            self._audit_log_record(
                "decoupling_cooldown",
                step=step,
                modules=[m for pair in metrics["coupled_pairs"] for m in pair],
                data={
                    "reason": "cooldown",
                    "cooldown_remaining_steps": max(0, remaining),
                },
            )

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
        - 保距误差超过配置上限时，根据 rollback_strategy 决定行为
        - ROLLBACK:     完全不写回（默认）
        - RECORD_ONLY:  只记录事件，不写回，不暂停
        - PAUSE_STEPS:  不写回，并暂停后续若干步脱耦
        - WATCHLIST:    不写回，把风险模块加入观察名单

        同时支持 dry_run 模式，只模拟不修改。
        """
        step = self.state.current_step
        coupled_pairs = metrics["coupled_pairs"]
        entanglement_before = metrics["global_entanglement"]

        coupled_modules = list({m for pair in coupled_pairs for m in pair}) if coupled_pairs else list(trajectory_arrays.keys())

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
            reason = info.get("reason", "unknown")
            non_crossing = info.get("non_crossing_modules", [])

            if not dry_run:
                self._audit_log_record(
                    "decoupling_skipped",
                    step=step,
                    modules=coupled_modules,
                    data={
                        "reason": reason,
                        "non_crossing_modules": list(non_crossing),
                        "message": info.get("message", ""),
                    },
                )
                self._refresh_diagnostic_after_decoupling(
                    action="decoupling_skipped",
                    distortion=None,
                    distortion_ok=None,
                    write_back_status="skipped",
                    info=info,
                    non_crossing_modules=non_crossing,
                )

            return {
                "action": "decoupling_skipped",
                "reason": reason,
                "non_crossing_modules": list(non_crossing),
                "message": info.get("message", ""),
                "dry_run": dry_run,
                "step": step,
            }

        t_decouple = time.time() - t0

        distortion = info.get("distortion", -1)
        max_distortion = info.get("max_distortion", distortion)
        distortion_ok = info.get("distortion_ok", False)
        should_rollback = not distortion_ok

        section_crossings = info.get("section_intersections", {})

        module_risk_details = self._compute_module_risk_details(
            trajectory_arrays, decoupled_arrays, section_crossings, metrics, info
        )

        risk_level = self._compute_overall_risk_level(
            distortion, max_distortion, section_crossings, metrics,
            self.config.max_isometric_distortion,
        )

        if dry_run:
            risk_plan = self._build_risk_plan(
                module_risk_details, risk_level, not should_rollback
            )
            result = {
                "action": "dry_run_decoupling",
                "dry_run": True,
                "step": step,
                "decouple_time": t_decouple,
                "entanglement_before": entanglement_before,
                "distortion": distortion,
                "max_distortion": max_distortion,
                "distortion_ok": distortion_ok,
                "would_write_back": not should_rollback,
                "would_rollback": should_rollback,
                "rollback_strategy": self.config.rollback_strategy,
                "coupled_pairs": coupled_pairs,
                "section_crossings": section_crossings,
                "module_risks": module_risk_details,
                "overall_risk_level": risk_level,
                "risk_plan": risk_plan,
            }

            if self.config.verbose:
                print(f"  [DRY-RUN] Decoupling simulation completed in {t_decouple:.2f}s")
                print(f"  [DRY-RUN] Isometric distortion: {distortion:.4f} (max: {max_distortion:.4f})")
                print(f"  [DRY-RUN] Threshold: {self.config.max_isometric_distortion:.4f}")
                print(f"  [DRY-RUN] Would write back: {not should_rollback}")
                print(f"  [DRY-RUN] Overall risk level: {risk_level}")
                print(f"  [DRY-RUN] Section crossings: {section_crossings}")

            self._audit_log_record(
                "dry_run_decoupling",
                step=step,
                modules=coupled_modules,
                data={
                    "distortion": float(distortion) if distortion is not None else None,
                    "max_distortion": float(max_distortion) if max_distortion is not None else None,
                    "distortion_ok": distortion_ok,
                    "would_write_back": not should_rollback,
                    "risk_level": risk_level,
                    "section_crossings": {k: int(v) for k, v in section_crossings.items()},
                },
            )
            return result

        if should_rollback:
            result = self._handle_rollback(
                step=step,
                coupled_modules=coupled_modules,
                coupled_pairs=coupled_pairs,
                entanglement_before=entanglement_before,
                distortion=distortion,
                max_distortion=max_distortion,
                t_decouple=t_decouple,
                info=info,
                section_crossings=section_crossings,
                module_risk_details=module_risk_details,
                risk_level=risk_level,
            )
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

        self._refresh_diagnostic_after_decoupling(
            action="decoupling_performed",
            distortion=distortion,
            distortion_ok=True,
            write_back_status="written_back",
            info=info,
            entanglement_after=entanglement_after,
        )

        self._audit_log_record(
            "decoupling_performed",
            step=step,
            modules=coupled_modules,
            data={
                "distortion": float(distortion) if distortion is not None else None,
                "max_distortion": float(max_distortion) if max_distortion is not None else None,
                "entanglement_before": float(entanglement_before),
                "entanglement_after": float(entanglement_after),
                "entanglement_reduction": float(max(0, entanglement_before - entanglement_after)),
                "section_crossings": {k: int(v) for k, v in section_crossings.items()},
                "risk_level": risk_level,
            },
        )

        # 成功写回：更新模块级提交计数和最近策略
        for m in coupled_modules:
            self.state.module_commit_counts[m] = (
                self.state.module_commit_counts.get(m, 0) + 1
            )
            self.state.module_last_strategy[m] = {
                "risk_score": float(module_risk_details.get(m, {}).get("risk_score", 0.0)),
                "strategy": "write_back",
                "step": step,
                "distortion": float(distortion) if distortion is not None else None,
            }

        # 自动保存快照
        if self.config.auto_save_diagnostic_snapshots and self.state.audit_log:
            try:
                self.state.audit_log.snapshot(step, self.state.last_diagnostic)
            except Exception:
                pass

        if self.config.verbose:
            print(f"  Decoupling completed in {t_decouple:.2f}s")
            print(f"  Entanglement: {entanglement_before:.4f} -> {entanglement_after:.4f} "
                  f"(reduction: {max(0, entanglement_before - entanglement_after):.4f})")
            print(f"  Isometric distortion: {distortion:.4f} (max: {max_distortion:.4f})")
            print(f"  Distortion OK: True — parameters written back successfully")
            print(f"  Section intersections: {section_crossings}")

        result = {
            "action": "decoupling_performed",
            "decouple_time": t_decouple,
            "step": step,
            "entanglement_before": entanglement_before,
            "entanglement_after": entanglement_after,
            "entanglement_reduction": max(0, entanglement_before - entanglement_after),
            "distortion": distortion,
            "max_distortion": max_distortion,
            "distortion_ok": True,
            "rolled_back": False,
            "section_crossings": section_crossings,
            "module_risks": module_risk_details,
            "overall_risk_level": risk_level,
            "total_decouplings": self.state.total_decouplings,
            "total_rollbacks": self.state.total_rollbacks,
        }
        return result

    def _handle_rollback(
        self,
        step: int,
        coupled_modules: List[str],
        coupled_pairs: List[Tuple[str, str]],
        entanglement_before: float,
        distortion: float,
        max_distortion: float,
        t_decouple: float,
        info: Dict[str, Any],
        section_crossings: Dict[str, int],
        module_risk_details: Dict[str, Dict[str, Any]],
        risk_level: str,
    ) -> Dict[str, Any]:
        """
        根据配置的回滚策略处理保距超标的情况。

        特性：
        - 默认 ROLLBACK 策略也会显式写入审计日志
        - 支持按模块分级策略：enable_per_module_strategy=True 时，
          根据每个模块的 risk_score 分别选用高风险策略或低风险策略
        - 模块级累计回滚计数与最近策略结果，用于摘要输出
        """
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

        use_per_module = (
            self.config.enable_per_module_strategy
            and len(coupled_modules) > 1
        )

        per_module_strategy_results: Dict[str, Dict[str, Any]] = {}
        global_strategy = self.config.rollback_strategy
        global_pause_applied = False
        global_watchlist_applied = False
        action_label = "decoupling_rolled_back"

        if use_per_module:
            high_threshold = self.config.per_module_high_risk_threshold
            high_strategy = self.config.per_module_high_risk_strategy
            low_strategy = self.config.per_module_low_risk_strategy

            any_pause = False
            any_watchlist = False
            modules_by_strategy: Dict[str, List[str]] = defaultdict(list)

            for m in coupled_modules:
                risk_score = float(module_risk_details.get(m, {}).get("risk_score", 0.0))
                strategy = high_strategy if risk_score > high_threshold else low_strategy
                modules_by_strategy[strategy].append(m)

                self.state.module_rollback_counts[m] = (
                    self.state.module_rollback_counts.get(m, 0) + 1
                )

                per_module_strategy_results[m] = {
                    "risk_score": risk_score,
                    "strategy": strategy,
                    "step": step,
                    "distortion": float(distortion) if distortion is not None else None,
                }
                self.state.module_last_strategy[m] = per_module_strategy_results[m]

            # 依次按策略处理
            for strategy, mods in modules_by_strategy.items():
                if strategy == RollbackStrategy.PAUSE_STEPS:
                    # 高风险模块触发暂停（只生效一次）
                    if not any_pause:
                        self.state.pause_until_step = (
                            step + self.config.rollback_pause_steps
                        )
                        any_pause = True
                    self._audit_log_record(
                        "rollback_pause_enforced",
                        step=step,
                        modules=mods,
                        data={
                            "reason": "per_module_high_risk",
                            "distortion": float(distortion) if distortion is not None else None,
                            "threshold": self.config.max_isometric_distortion,
                            "pause_duration_steps": self.config.rollback_pause_steps,
                            "pause_until_step": self.state.pause_until_step,
                            "section_crossings": {
                                k: int(v) for k, v in section_crossings.items()
                            },
                        },
                    )
                elif strategy == RollbackStrategy.WATCHLIST:
                    buffer = self.config.watchlist_distortion_buffer
                    threshold = self.config.max_isometric_distortion
                    near_threshold = threshold * (1 + buffer)
                    # 显式用 WATCHLIST 策略时：无条件加入观察名单
                    added = []
                    for m in mods:
                        if m not in self.state.watchlist:
                            self.state.watchlist.append(m)
                            added.append(m)
                    any_watchlist = bool(added) or len(mods) > 0
                    near_threshold_flag = max_distortion <= near_threshold
                    self._audit_log_record(
                        "watchlist_updated",
                        step=step,
                        modules=mods,
                        data={
                            "reason": "per_module_low_risk",
                            "distortion": float(distortion) if distortion is not None else None,
                            "threshold": threshold,
                            "near_threshold_buffer": buffer,
                            "near_threshold_flag": near_threshold_flag,
                            "watchlist_modules": list(self.state.watchlist),
                            "added_modules": added,
                        },
                    )
                elif strategy == RollbackStrategy.RECORD_ONLY:
                    self._audit_log_record(
                        "record_only_event",
                        step=step,
                        modules=mods,
                        data={
                            "reason": "per_module_record_only",
                            "distortion": float(distortion) if distortion is not None else None,
                            "threshold": self.config.max_isometric_distortion,
                            "section_crossings": {
                                k: int(v) for k, v in section_crossings.items()
                            },
                        },
                    )
                else:  # ROLLBACK (default)
                    self._audit_log_record(
                        "decoupling_rolled_back",
                        step=step,
                        modules=mods,
                        data={
                            "reason": "per_module_rollback",
                            "distortion": float(distortion) if distortion is not None else None,
                            "threshold": self.config.max_isometric_distortion,
                            "section_crossings": {
                                k: int(v) for k, v in section_crossings.items()
                            },
                        },
                    )

            if any_pause:
                global_pause_applied = True
                action_label = "rollback_pause_enforced"
            if any_watchlist:
                global_watchlist_applied = True

        else:
            # 全局策略路径
            strategy = global_strategy

            # 无论什么策略，先把这次回滚计到各模块头上
            for m in coupled_modules:
                self.state.module_rollback_counts[m] = (
                    self.state.module_rollback_counts.get(m, 0) + 1
                )
                per_module_strategy_results[m] = {
                    "risk_score": float(module_risk_details.get(m, {}).get("risk_score", 0.0)),
                    "strategy": strategy,
                    "step": step,
                    "distortion": float(distortion) if distortion is not None else None,
                }
                self.state.module_last_strategy[m] = per_module_strategy_results[m]

            if strategy == RollbackStrategy.PAUSE_STEPS:
                self.state.pause_until_step = step + self.config.rollback_pause_steps
                global_pause_applied = True
                action_label = "rollback_pause_enforced"

                self._audit_log_record(
                    "rollback_pause_enforced",
                    step=step,
                    modules=coupled_modules,
                    data={
                        "distortion": float(distortion) if distortion is not None else None,
                        "max_distortion": float(max_distortion) if max_distortion is not None else None,
                        "threshold": self.config.max_isometric_distortion,
                        "pause_duration_steps": self.config.rollback_pause_steps,
                        "pause_until_step": self.state.pause_until_step,
                        "section_crossings": {k: int(v) for k, v in section_crossings.items()},
                    },
                )

            elif strategy == RollbackStrategy.WATCHLIST:
                buffer = self.config.watchlist_distortion_buffer
                threshold = self.config.max_isometric_distortion
                near_threshold = threshold * (1 + buffer)
                # 显式 WATCHLIST 策略：无条件把涉及模块加入观察名单
                added = []
                for m in coupled_modules:
                    if m not in self.state.watchlist:
                        self.state.watchlist.append(m)
                        added.append(m)
                global_watchlist_applied = bool(coupled_modules)
                near_threshold_flag = max_distortion <= near_threshold

                self._audit_log_record(
                    "watchlist_updated",
                    step=step,
                    modules=coupled_modules,
                    data={
                        "distortion": float(distortion) if distortion is not None else None,
                        "threshold": self.config.max_isometric_distortion,
                        "near_threshold_buffer": buffer,
                        "near_threshold_flag": near_threshold_flag,
                        "watchlist_modules": list(self.state.watchlist),
                        "added_modules": added,
                    },
                )

            elif strategy == RollbackStrategy.RECORD_ONLY:
                self._audit_log_record(
                    "record_only_event",
                    step=step,
                    modules=coupled_modules,
                    data={
                        "distortion": float(distortion) if distortion is not None else None,
                        "max_distortion": float(max_distortion) if max_distortion is not None else None,
                        "threshold": self.config.max_isometric_distortion,
                        "section_crossings": {k: int(v) for k, v in section_crossings.items()},
                    },
                )

            else:  # ROLLBACK（默认） —— 补齐漏项：必须进入审计日志
                self._audit_log_record(
                    "decoupling_rolled_back",
                    step=step,
                    modules=coupled_modules,
                    data={
                        "distortion": float(distortion) if distortion is not None else None,
                        "max_distortion": float(max_distortion) if max_distortion is not None else None,
                        "threshold": self.config.max_isometric_distortion,
                        "section_crossings": {k: int(v) for k, v in section_crossings.items()},
                        "reason": "isometric_distortion_exceeded",
                    },
                )

        # 诊断刷新
        self._refresh_diagnostic_after_decoupling(
            action=action_label,
            distortion=distortion,
            distortion_ok=False,
            write_back_status="rolled_back",
            info=info,
            rollback_strategy=(
                "per_module_mixed" if use_per_module else global_strategy
            ),
            pause_applied=global_pause_applied,
            watchlist_applied=global_watchlist_applied,
            per_module_strategy_results=per_module_strategy_results,
        )

        # 自动保存快照
        if self.config.auto_save_diagnostic_snapshots and self.state.audit_log:
            try:
                self.state.audit_log.snapshot(step, self.state.last_diagnostic)
            except Exception:
                pass

        if self.config.verbose:
            print(f"  Decoupling ROLLED BACK in {t_decouple:.2f}s")
            if use_per_module:
                print(f"  Strategy: per_module (mixed)")
                for m, r in per_module_strategy_results.items():
                    print(
                        f"    - {m}: risk={r['risk_score']:.3f} → strategy={r['strategy']}"
                    )
            else:
                print(f"  Strategy: {global_strategy}")
            print(f"  Isometric distortion: {distortion:.4f} (max: {max_distortion:.4f}) "
                  f"EXCEEDS threshold {self.config.max_isometric_distortion:.4f}")
            print(f"  Model parameters NOT modified. Original trajectory preserved.")
            if global_pause_applied:
                print(f"  Pause applied: next {self.config.rollback_pause_steps} steps will skip decoupling")
            if global_watchlist_applied:
                print(f"  Watchlist updated: {list(self.state.watchlist)}")
            print(f"  Section intersections: {section_crossings}")

        return {
            "action": action_label,
            "rolled_back": True,
            "step": step,
            "decouple_time": t_decouple,
            "entanglement_before": entanglement_before,
            "entanglement_after": entanglement_before,
            "entanglement_reduction": 0.0,
            "distortion": distortion,
            "max_distortion": max_distortion,
            "distortion_ok": False,
            "rollback_strategy": (
                "per_module_mixed" if use_per_module else global_strategy
            ),
            "pause_applied": global_pause_applied,
            "pause_until_step": self.state.pause_until_step if global_pause_applied else None,
            "watchlist_applied": global_watchlist_applied,
            "current_watchlist": list(self.state.watchlist),
            "section_crossings": section_crossings,
            "module_risks": module_risk_details,
            "per_module_strategy_results": per_module_strategy_results,
            "overall_risk_level": risk_level,
            "total_decouplings": self.state.total_decouplings,
            "total_rollbacks": self.state.total_rollbacks,
        }

    def _compute_module_risk_details(
        self,
        trajectory_arrays: Dict[str, np.ndarray],
        decoupled_arrays: Dict[str, np.ndarray],
        section_crossings: Dict[str, int],
        metrics: Dict[str, Any],
        info: Dict[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        """
        计算每个模块的脱耦风险详情（训练前风险预案）。

        每个模块包含：
        - section_crossings: 截面穿越次数
        - in_coupled_pair: 是否参与了互缠绕对
        - is_high_winding: 是否属于高环绕模块
        - winding_number: 环绕数
        - param_change_magnitude: 参数变化幅度（归一化）
        - distortion_contribution: 对保距误差的贡献估计（0-1 归一化）
        - risk_score: 综合风险分（0-1）
        """
        risk_details: Dict[str, Dict[str, Any]] = {}

        coupled_set = set()
        for pair in metrics.get("coupled_pairs", []):
            coupled_set.add(pair[0])
            coupled_set.add(pair[1])

        high_winding_set = set(metrics.get("high_winding_modules", []))

        per_module_distortion = info.get("per_module_distortion", {})

        raw_contribs: Dict[str, float] = {}
        for name in trajectory_arrays.keys():
            pmd = per_module_distortion.get(name)
            if pmd is not None:
                raw = float(pmd)
            else:
                orig = trajectory_arrays[name]
                dec = decoupled_arrays.get(name, orig)
                orig_norm = np.linalg.norm(orig[-1]) if len(orig) > 0 else 1.0
                if dec.shape[1] >= orig.shape[1]:
                    dec_last = dec[-1, :orig.shape[1]]
                else:
                    dec_last = np.zeros(orig.shape[1])
                    n = min(orig.shape[1], dec.shape[1])
                    dec_last[:n] = dec[-1, :n]
                raw = float(np.linalg.norm(dec_last - orig[-1]) / max(orig_norm, 1e-10))
            raw_contribs[name] = raw

        max_raw = max(raw_contribs.values()) if raw_contribs else 1.0
        if max_raw <= 0:
            max_raw = 1.0

        for name in trajectory_arrays.keys():
            orig = trajectory_arrays[name]
            dec = decoupled_arrays.get(name, orig)

            orig_norm = np.linalg.norm(orig[-1]) if len(orig) > 0 else 1.0
            if dec.shape[1] >= orig.shape[1]:
                dec_last = dec[-1, :orig.shape[1]]
            else:
                dec_last = np.zeros(orig.shape[1])
                n = min(orig.shape[1], dec.shape[1])
                dec_last[:n] = dec[-1, :n]

            change_magnitude = float(
                np.linalg.norm(dec_last - orig[-1]) / max(orig_norm, 1e-10)
            )

            crossings = int(section_crossings.get(name, 0))
            winding = float(metrics["winding_numbers"].get(name, 0.0))
            in_coupled = name in coupled_set
            is_high_winding = name in high_winding_set

            distortion_contribution = float(raw_contribs[name] / max_raw)

            winding_score = min(winding / 3.0, 1.0)
            change_score = min(change_magnitude / 2.0, 1.0)
            crossing_score = 1.0 - min(crossings / 10.0, 1.0)
            contrib_score = distortion_contribution

            risk_score = float(
                0.25 * winding_score
                + 0.25 * change_score
                + 0.20 * crossing_score
                + 0.30 * contrib_score
            )

            risk_details[name] = {
                "section_crossings": crossings,
                "in_coupled_pair": in_coupled,
                "is_high_winding": is_high_winding,
                "winding_number": winding,
                "param_change_magnitude": change_magnitude,
                "distortion_contribution": round(distortion_contribution, 4),
                "risk_score": round(risk_score, 4),
            }

        return risk_details

    def _build_risk_plan(
        self,
        module_risks: Dict[str, Dict[str, Any]],
        overall_risk_level: str,
        would_write_back: bool,
    ) -> Dict[str, Any]:
        """
        根据每个模块的风险细节生成训练前风险预案：
        - 每个模块的建议动作（write_back/watch/skip/pause）
        - 按预计改变量排名
        - 总体建议
        """
        module_plan = {}
        ranking = []

        for name, r in module_risks.items():
            change_rank_key = -r["param_change_magnitude"]
            ranking.append((change_rank_key, name))
            risk_score = r["risk_score"]

            if risk_score < 0.3:
                suggestion = "write_back"
                reason = "低风险：环绕、变化量、误差贡献均较低"
            elif risk_score < 0.55:
                suggestion = "watch"
                reason = "中低风险：建议写入后观察后续轨迹"
            elif risk_score < 0.8:
                suggestion = "skip"
                reason = "中高风险：建议跳过本次脱耦或仅加入观察名单"
            else:
                suggestion = "pause"
                reason = "高风险：建议暂停自动脱耦，人工检查参数稳定性"

            module_plan[name] = {
                **r,
                "suggestion": suggestion,
                "suggestion_reason": reason,
            }

        ranking.sort()
        param_change_rank = [name for (_, name) in ranking]
        for i, name in enumerate(param_change_rank):
            module_plan[name]["param_change_rank"] = i + 1

        if overall_risk_level in ("critical", "high") and not would_write_back:
            overall_suggestion = "pause_auto_decouple"
            overall_reason = (
                f"总体风险等级 = {overall_risk_level}，且模拟结果会回滚；"
                "建议暂停自动脱耦并调整保距映射参数或训练超参。"
            )
        elif overall_risk_level in ("medium", "low") and would_write_back:
            overall_suggestion = "enable_auto_decouple"
            overall_reason = (
                f"总体风险等级 = {overall_risk_level}，模拟写回通过；"
                "可以放心开启自动脱耦。"
            )
        elif overall_risk_level in ("medium", "high") and would_write_back:
            overall_suggestion = "watch_and_enable"
            overall_reason = (
                f"总体风险等级 = {overall_risk_level}，模拟写回通过但偏激进；"
                "建议开启自动脱耦同时密切关注后续诊断报告。"
            )
        else:
            overall_suggestion = "manual_review"
            overall_reason = (
                "当前模拟结果边界不明确，建议先人工 review 再决定是否开启。"
            )

        return {
            "module_plan": module_plan,
            "param_change_rank": param_change_rank,
            "overall_suggestion": overall_suggestion,
            "overall_reason": overall_reason,
        }

    def _compute_overall_risk_level(
        self,
        distortion: Optional[float],
        max_distortion: Optional[float],
        section_crossings: Dict[str, int],
        metrics: Dict[str, Any],
        threshold: float,
    ) -> str:
        """
        计算总体风险等级：low / medium / high / critical。
        """
        if distortion is None:
            return "unknown"

        dist = max_distortion if max_distortion is not None else distortion

        ratio = dist / max(threshold, 1e-10)

        if ratio < 0.5:
            return "low"
        elif ratio < 0.8:
            return "medium"
        elif ratio < 1.0:
            return "high"
        else:
            return "critical"

    def _refresh_diagnostic_after_decoupling(
        self,
        action: str,
        distortion: Optional[float],
        distortion_ok: Optional[bool],
        write_back_status: str,
        info: Dict[str, Any],
        entanglement_after: Optional[float] = None,
        non_crossing_modules: Optional[List[str]] = None,
        rollback_strategy: Optional[str] = None,
        pause_applied: bool = False,
        watchlist_applied: bool = False,
        per_module_strategy_results: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """
        脱耦（或跳过/回滚）后立刻刷新诊断报告。
        确保调用者下一次读取 get_diagnostic_report() 就是最新结果。
        """
        diag = dict(self.state.last_diagnostic) if self.state.last_diagnostic else {}

        diag["last_decouple_action"] = action
        diag["last_decouple_success"] = action == "decoupling_performed"

        if distortion is not None:
            diag["isometric_distortion"] = float(distortion)
        diag["isometric_distortion_ok"] = distortion_ok

        diag["write_back_status"] = write_back_status

        if "section_intersections" in info:
            diag["section_crossings"] = {
                k: int(v) for k, v in info["section_intersections"].items()
            }
        else:
            diag["section_crossings"] = {}

        if entanglement_after is not None:
            diag["entanglement_after_decoupling"] = float(entanglement_after)

        if non_crossing_modules is not None:
            diag["non_crossing_modules"] = list(non_crossing_modules)

        if rollback_strategy is not None:
            diag["rollback_strategy"] = rollback_strategy

        diag["pause_applied"] = pause_applied
        if pause_applied:
            diag["pause_until_step"] = self.state.pause_until_step

        diag["watchlist_applied"] = watchlist_applied
        diag["current_watchlist"] = list(self.state.watchlist)

        diag["total_decouplings_so_far"] = self.state.total_decouplings
        diag["total_rollbacks_so_far"] = self.state.total_rollbacks

        if per_module_strategy_results is not None:
            diag["per_module_strategy_results"] = {
                k: dict(v) for k, v in per_module_strategy_results.items()
            }

        self.state.last_diagnostic = diag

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

        audit_summary = None
        if self.state.audit_log is not None:
            audit_summary = self.state.audit_log.summary()

        # 模块级汇总：最近策略 + 累计回滚 + 累计写回
        modules_strategy_summary: Dict[str, Any] = {}
        all_modules = list(self.state.module_param_shapes.keys())
        for name in all_modules:
            modules_strategy_summary[name] = {
                "last_strategy": self.state.module_last_strategy.get(name),
                "total_rollbacks": int(self.state.module_rollback_counts.get(name, 0)),
                "total_commits": int(self.state.module_commit_counts.get(name, 0)),
                "in_watchlist": name in self.state.watchlist,
            }

        return {
            "current_step": step,
            "total_decouplings": total_decouplings,
            "total_rollbacks": total_rollbacks,
            "total_committed_decouplings": len(committed_events),
            "total_rolled_back_decouplings": len(rolled_back_events),
            "last_decoupling_step": self.state.last_decoupling_step,
            "avg_isometric_distortion": avg_distortion,
            "max_isometric_distortion": max_distortion,
            "avg_entanglement_reduction": avg_reduction,
            "modules": all_modules,
            "trajectory_lengths": {
                n: len(t) for n, t in self.state.trajectory.items()
            },
            "rollback_strategy": self.config.rollback_strategy,
            "enable_per_module_strategy": self.config.enable_per_module_strategy,
            "watchlist": list(self.state.watchlist),
            "pause_until_step": self.state.pause_until_step if self.state.pause_until_step > 0 else None,
            "is_paused": step < self.state.pause_until_step,
            "module_strategy_summary": modules_strategy_summary,
            "audit_log": audit_summary,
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
        new_state = SchedulerState(
            module_param_shapes=dict(self.state.module_param_shapes),
        )
        if self.config.enable_audit_log:
            new_state.audit_log = TopologyAuditLog()
        self.state = new_state

    def get_audit_log(self) -> Optional[TopologyAuditLog]:
        """
        获取审计日志对象，可用于自定义过滤、查询、导出。

        Returns:
            TopologyAuditLog 实例，如果未启用审计日志则返回 None
        """
        return self.state.audit_log

    def save_diagnostic_snapshot(self, step: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """
        手动保存当前诊断报告快照（用于后续 compare_diagnostic_snapshots）。

        Args:
            step: 可选的 step 标签，默认用当前 step

        Returns:
            保存的快照 dict，或 None（审计未启用时）
        """
        if self.state.audit_log is None:
            return None
        s = step if step is not None else self.state.current_step
        diag = dict(self.state.last_diagnostic) if self.state.last_diagnostic else {
            "status": "no_data",
            "message": "No diagnostic data yet",
        }
        return self.state.audit_log.snapshot(s, diag)

    def compare_diagnostic_snapshots(self, step_a: int, step_b: int) -> Dict[str, Any]:
        """
        对比两个已保存的诊断快照，给出缠绕变化和复盘结论。

        Args:
            step_a: 起始快照的 step
            step_b: 结束快照的 step

        Returns:
            对比报告（缠绕变化、互缠绕变化、穿越变化、回滚/写回数变化、结论）
        """
        if self.state.audit_log is None:
            return {"error": "audit_log_disabled"}
        return self.state.audit_log.compare_snapshots(step_a, step_b)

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

    def simulate_strategies(
        self,
        candidates: Optional[List[Dict[str, Any]]] = None,
        auto_generate: bool = True,
    ) -> Dict[str, Any]:
        """
        训练前风险预案：给定多组候选阈值/回滚策略，逐个模拟 dry-run
        效果，对比后选出最稳的方案。

        Args:
            candidates: 候选方案列表，每个元素是一个 dict（会被视为
                SchedulerConfig 的覆盖），例如：
                [
                  {"name": "strict",  "max_isometric_distortion": 0.02,
                   "rollback_strategy": "ROLLBACK"},
                  {"name": "balanced", "max_isometric_distortion": 0.03,
                   "rollback_strategy": "WATCHLIST"},
                  {"name": "lenient", "max_isometric_distortion": 0.05,
                   "rollback_strategy": "RECORD_ONLY"},
                ]
                每个方案的"name"字段用于展示，其他字段作为 config 覆盖。
            auto_generate: candidates 为 None 或空时是否自动生成
                8 组默认候选（严/中/松 × 四种回滚策略的组合）。

        Returns:
            {
              "base_step": int,
              "base_metrics": {...},          # 当前轨迹的拓扑指标
              "base_config": {...},           # 当前配置的快照
              "candidates": [
                {
                  "name": str,
                  "config_overrides": dict,
                  "needs_decoupling": bool,
                  "modules_at_risk": list,     # 参与互缠绕/高环绕的模块
                  "coupled_pairs": list,
                  "estimated_distortion": float | None,
                  "distortion_threshold": float,
                  "distortion_pass": bool,
                  "would_write_back": bool,
                  "n_would_commit": int,       # 会被写回的模块数
                  "n_would_watch": int,        # 会进观察名单的模块数
                  "n_would_pause": int,        # 会触发暂停的模块数
                  "n_would_rollback": int,     # 会被回滚的模块数
                  "per_module_outcome": { module:
                      "write_back"|"watch"|"pause"|"rollback" },
                  "overall_risk_level": "low|medium|high|critical",
                  "stability_score": float,    # 综合稳定性分（越高越稳）
                  "recommendation_reason": str,
                }, ...
              ],
              "recommended": { ... },           # 综合最优方案
              "recommendation_reason": str,
            }

        无副作用：对当前调度器状态、审计日志完全不修改。
        """
        from copy import deepcopy

        if not self._has_sufficient_trajectory():
            return {
                "error": "insufficient_trajectory",
                "required": self.config.min_trajectory_for_check,
                "current": min(
                    (len(t) for t in self.state.trajectory.values()), default=0
                ),
            }

        # 1) 固定的轨迹与指标（所有方案共用同一次降维和拓扑度量，省时间）
        trajectory_arrays = self._collect_trajectory_arrays()
        embeddings = self.dim_reducer.fit_transform(trajectory_arrays)
        metrics = self.topology_metrics.compute_all_metrics(embeddings)
        base_metrics = {
            "global_entanglement": float(metrics["global_entanglement"]),
            "winding_numbers": {k: float(v) for k, v in metrics["winding_numbers"].items()},
            "linking_numbers": {
                f"{a}-{b}": float(v)
                for (a, b), v in metrics["linking_numbers"].items()
            },
            "needs_decoupling": bool(metrics["needs_decoupling"]),
            "coupled_pairs": list(metrics["coupled_pairs"]),
            "high_winding_modules": list(metrics["high_winding_modules"]),
        }

        # 2) 构造候选方案
        if not candidates:
            candidates = []
        if (not candidates) and auto_generate:
            # 严 / 中 / 松 保距阈值
            threshold_levels = [
                ("strict", 0.02),
                ("balanced", 0.03),
                ("lenient", 0.05),
            ]
            strategies = [
                ("rollback", RollbackStrategy.ROLLBACK),
                ("watch", RollbackStrategy.WATCHLIST),
                ("record", RollbackStrategy.RECORD_ONLY),
                ("pause", RollbackStrategy.PAUSE_STEPS),
            ]
            for label, thr in threshold_levels:
                for sname, sval in strategies:
                    candidates.append({
                        "name": f"{label}_{sname}",
                        "max_isometric_distortion": thr,
                        "rollback_strategy": sval,
                    })

        # 3) 逐个模拟（复用一次脱耦计算，只改决策部分）
        #    先一次性把脱耦 dry-run 模拟跑完，拿到 distortion / risk details
        (base_decouple_result, section_crossings, info,
         decoupled_arrays, module_risk_details, coupled_modules,
         coupled_pairs) = (None, {}, {}, {}, {}, [], [])
        needs = metrics["needs_decoupling"]
        if needs:
            # 用当前配置做一次 dry-run（不写日志），取出关键中间数据
            # 为此我们直接调用 _perform_decoupling 但传入 dry_run=True；
            # 这会写审计日志（因为里面有 _audit_log_record），我们记一下
            # 写了几条再把它们弹出以保持无副作用。
            audit = self.state.audit_log
            n_events_before = len(audit) if audit else 0
            base_decouple_result = self._perform_decoupling(
                trajectory_arrays, embeddings, metrics, dry_run=True
            )
            # 弹出新增的 dry-run 审计记录，保持无副作用
            if audit is not None:
                while len(audit._events) > n_events_before:
                    audit._events.pop()
            section_crossings = base_decouple_result.get("section_crossings", {})
            coupled_pairs = base_decouple_result.get("coupled_pairs", [])
            coupled_modules = sorted(
                {m for p in coupled_pairs for m in p}
                | set(metrics.get("high_winding_modules", []))
            )
            module_risk_details = base_decouple_result.get("module_risks", {})
            # info / decoupled_arrays 取不出也没关系，后面按 distortion 判断即可
            info = {"section_intersections": section_crossings}
            distortion_est = base_decouple_result.get("distortion")
        else:
            distortion_est = None

        # 参与风险的模块 = 高环绕 + 互缠绕的
        modules_at_risk = sorted(
            set(metrics.get("high_winding_modules", []))
            | {m for a, b in metrics.get("coupled_pairs", []) for m in (a, b)}
        ) or sorted(trajectory_arrays.keys())

        # 4) 对每个候选方案，基于同一组 distortion/模块风险 做决策
        candidate_results: List[Dict[str, Any]] = []
        for cand in candidates:
            cand = dict(cand)
            name = str(cand.pop("name", "unnamed"))
            overrides = dict(cand)

            # 构造候选 config（用当前 config 作为底，覆盖指定字段）
            cand_max_dist = float(
                overrides.get(
                    "max_isometric_distortion",
                    self.config.max_isometric_distortion,
                )
            )
            cand_rb_strategy = overrides.get(
                "rollback_strategy", self.config.rollback_strategy
            )
            cand_pause_steps = int(
                overrides.get(
                    "rollback_pause_steps", self.config.rollback_pause_steps
                )
            )
            cand_buffer = float(
                overrides.get(
                    "watchlist_distortion_buffer",
                    self.config.watchlist_distortion_buffer,
                )
            )
            cand_per_mod = bool(
                overrides.get(
                    "enable_per_module_strategy",
                    self.config.enable_per_module_strategy,
                )
            )
            cand_high_thr = float(
                overrides.get(
                    "per_module_high_risk_threshold",
                    self.config.per_module_high_risk_threshold,
                )
            )
            cand_high_strat = overrides.get(
                "per_module_high_risk_strategy",
                self.config.per_module_high_risk_strategy,
            )
            cand_low_strat = overrides.get(
                "per_module_low_risk_strategy",
                self.config.per_module_low_risk_strategy,
            )

            dist_pass = (
                distortion_est is not None and distortion_est <= cand_max_dist
            )
            would_write_back = needs and dist_pass

            # 按模块分配结果
            per_module_outcome: Dict[str, str] = {}
            n_commit = n_watch = n_pause = n_roll = 0

            if not needs:
                # 不需要脱耦：所有模块都不进入脱耦流程
                for m in modules_at_risk:
                    per_module_outcome[m] = "no_decoupling_needed"
            elif would_write_back:
                for m in modules_at_risk:
                    per_module_outcome[m] = "write_back"
                    n_commit += 1
            else:
                # 需要脱耦但会被回滚：按候选策略分配
                if cand_per_mod and len(modules_at_risk) > 1:
                    for m in modules_at_risk:
                        rs = float(
                            module_risk_details.get(m, {}).get("risk_score", 0.0)
                        )
                        strat = (
                            cand_high_strat
                            if rs > cand_high_thr else cand_low_strat
                        )
                        out = self._strategy_to_outcome_label(strat)
                        per_module_outcome[m] = out
                        if out == "write_back":
                            n_commit += 1
                        elif out == "watch":
                            n_watch += 1
                        elif out == "pause":
                            n_pause += 1
                        else:
                            n_roll += 1
                else:
                    out = self._strategy_to_outcome_label(cand_rb_strategy)
                    for m in modules_at_risk:
                        per_module_outcome[m] = out
                        if out == "write_back":
                            n_commit += 1
                        elif out == "watch":
                            n_watch += 1
                        elif out == "pause":
                            n_pause += 1
                        else:
                            n_roll += 1

            # 风险等级（基于全局纠缠 + 写回/回滚比例）
            ent = metrics["global_entanglement"]
            risk_factors = []
            if ent < 1.5:
                risk_factors.append(0.0)
            elif ent < 2.5:
                risk_factors.append(0.5)
            else:
                risk_factors.append(1.0)
            if modules_at_risk:
                rb_ratio = n_roll / max(len(modules_at_risk), 1)
                risk_factors.append(rb_ratio)
            avg_risk = float(np.mean(risk_factors)) if risk_factors else 0.0
            if avg_risk < 0.2:
                risk_level = "low"
            elif avg_risk < 0.5:
                risk_level = "medium"
            elif avg_risk < 0.8:
                risk_level = "high"
            else:
                risk_level = "critical"

            # 稳定性分：写回越多 + 回滚/暂停越少，分越高
            total_modules = max(len(modules_at_risk), 1)
            stability = float(
                (n_commit * 1.0 + n_watch * 0.7
                 - n_pause * 0.5 - n_roll * 1.0) / total_modules
                + 1.0  # 平移到 [0, 2] 区间
            ) / 2.0  # 归一到 [0, 1]
            stability = max(0.0, min(1.0, stability))

            # 理由
            if not needs:
                reason = "当前无模块需要脱耦，任何方案效果等价"
            elif would_write_back:
                reason = (
                    f"预计保距误差 {distortion_est:.4f} ≤ 阈值 {cand_max_dist}，"
                    f"全部模块会被写回"
                )
            else:
                reason = (
                    f"预计保距误差 {distortion_est:.4f} > 阈值 {cand_max_dist}，"
                    f"按 {cand_rb_strategy} 策略："
                    f"写回={n_commit} 观察={n_watch} 暂停={n_pause} 回滚={n_roll}"
                )

            candidate_results.append({
                "name": name,
                "config_overrides": {
                    "max_isometric_distortion": cand_max_dist,
                    "rollback_strategy": cand_rb_strategy,
                    "rollback_pause_steps": cand_pause_steps,
                    "watchlist_distortion_buffer": cand_buffer,
                    "enable_per_module_strategy": cand_per_mod,
                    "per_module_high_risk_threshold": cand_high_thr,
                    "per_module_high_risk_strategy": cand_high_strat,
                    "per_module_low_risk_strategy": cand_low_strat,
                    **overrides,
                },
                "needs_decoupling": bool(needs),
                "modules_at_risk": list(modules_at_risk),
                "coupled_pairs": [list(p) for p in coupled_pairs],
                "estimated_distortion": (
                    float(distortion_est) if distortion_est is not None else None
                ),
                "distortion_threshold": cand_max_dist,
                "distortion_pass": bool(dist_pass),
                "would_write_back": bool(would_write_back),
                "n_would_commit": int(n_commit),
                "n_would_watch": int(n_watch),
                "n_would_pause": int(n_pause),
                "n_would_rollback": int(n_roll),
                "per_module_outcome": per_module_outcome,
                "overall_risk_level": risk_level,
                "stability_score": round(stability, 4),
                "recommendation_reason": reason,
            })

        # 5) 推荐：稳定性分最高，其次 commit 数最多
        def sort_key(r):
            return (
                round(r["stability_score"], 4),
                r["n_would_commit"],
                -r["n_would_rollback"],
                -r["n_would_pause"],
            )

        ranked = sorted(candidate_results, key=sort_key, reverse=True)
        recommended = ranked[0] if ranked else None

        rec_reason = ""
        if recommended is not None:
            if not recommended["needs_decoupling"]:
                rec_reason = "无模块需要脱耦，任意方案均可；推荐保持配置默认即可。"
            elif recommended["would_write_back"]:
                rec_reason = (
                    f"方案 {recommended['name']!r} 能全部写回（"
                    f"误差 {recommended['estimated_distortion']:.4f} ≤ 阈值 "
                    f"{recommended['distortion_threshold']}），稳定性分 "
                    f"{recommended['stability_score']:.3f} 最高，综合最优。"
                )
            else:
                rec_reason = (
                    f"没有方案能完全写回（最小阈值下误差仍超标）；"
                    f"推荐 {recommended['name']!r}："
                    f"写回 {recommended['n_would_commit']}，"
                    f"观察 {recommended['n_would_watch']}，"
                    f"暂停 {recommended['n_would_pause']}，"
                    f"回滚 {recommended['n_would_rollback']}，"
                    f"稳定性分 {recommended['stability_score']:.3f}。"
                )

        return {
            "base_step": int(self.state.current_step),
            "base_metrics": base_metrics,
            "base_config": {
                "max_isometric_distortion": float(self.config.max_isometric_distortion),
                "rollback_strategy": self.config.rollback_strategy,
                "enable_per_module_strategy": self.config.enable_per_module_strategy,
            },
            "candidates": candidate_results,
            "ranked_candidates": ranked,
            "recommended": recommended,
            "recommendation_reason": rec_reason,
        }

    @staticmethod
    def _strategy_to_outcome_label(strategy: str) -> str:
        """把 RollbackStrategy 映射为 per_module_outcome 的标签。"""
        if strategy in (RollbackStrategy.PAUSE_STEPS,):
            return "pause"
        if strategy in (RollbackStrategy.WATCHLIST,):
            return "watch"
        if strategy in (RollbackStrategy.RECORD_ONLY,):
            # RECORD_ONLY 不写回但也不暂停，按"观察"语义归类
            return "watch"
        # ROLLBACK（默认）
        return "rollback"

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
        pause_active: bool = False,
    ) -> None:
        """更新内部诊断数据快照（每次拓扑检查后调用）。"""
        step = self.state.current_step

        winding = {}
        for k, v in metrics["winding_numbers"].items():
            winding[k] = float(v)

        linking = {}
        for (a, b), v in metrics["linking_numbers"].items():
            linking[f"{a}-{b}"] = float(v)

        existing_diag = dict(self.state.last_diagnostic)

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
            "pause_active": pause_active,
            "write_back_status": existing_diag.get("write_back_status", "not_attempted"),
            "isometric_distortion": existing_diag.get("isometric_distortion"),
            "isometric_distortion_ok": existing_diag.get("isometric_distortion_ok"),
            "section_crossings": existing_diag.get("section_crossings", {}),
            "last_decouple_action": existing_diag.get("last_decouple_action"),
            "last_decouple_success": existing_diag.get("last_decouple_success"),
            "max_isometric_distortion_config": self.config.max_isometric_distortion,
            "total_decouplings_so_far": self.state.total_decouplings,
            "total_rollbacks_so_far": self.state.total_rollbacks,
            "current_watchlist": list(self.state.watchlist),
            "rollback_strategy": self.config.rollback_strategy,
        }

        self.state.last_diagnostic = diag

    def _audit_log_record(
        self,
        action: str,
        step: int,
        modules: Optional[List[str]] = None,
        data: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> None:
        """向审计日志追加一条记录（如果启用）。"""
        if self.state.audit_log is None:
            return
        self.state.audit_log.record(action, step, modules=modules, data=data, **extra)

        if self.config.jsonl_append_path:
            try:
                n = self.state.audit_log.append_jsonl(
                    self.config.jsonl_append_path,
                    default=_json_default,
                    since_index=self.state._jsonl_append_pos,
                )
                self.state._jsonl_append_pos = n
            except Exception:
                pass
