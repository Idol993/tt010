from __future__ import annotations

import time
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Any, Callable


VALID_ACTIONS = {
    "topology_check",
    "decoupling_performed",
    "decoupling_rolled_back",
    "decoupling_skipped",
    "decoupling_cooldown",
    "dry_run_analysis",
    "dry_run_decoupling",
    "dry_run_no_decoupling_needed",
    "rollback_pause_enforced",
    "watchlist_updated",
    "record_only_event",
}


ROLLBACK_ACTIONS = {"decoupling_rolled_back", "rollback_pause_enforced", "record_only_event", "watchlist_updated"}
SUCCESS_ACTIONS = {"decoupling_performed"}
CHECK_ACTIONS = {"topology_check"}
SKIP_ACTIONS = {"decoupling_skipped", "decoupling_cooldown"}
DRY_RUN_ACTIONS = {"dry_run_analysis", "dry_run_decoupling", "dry_run_no_decoupling_needed"}


class TopologyAuditLog:
    """
    会话级拓扑审计日志。

    记录每次拓扑检查、dry-run、成功写回、回滚、跳过脱耦等事件，
    支持按 step 范围、动作类型、模块名过滤，并可导出为 JSON 或 JSONL。
    新增：时间线、step 范围统计（最高纠缠/首次高风险/回滚前后变化）、
    导出时附带汇总字段。
    """

    def __init__(self) -> None:
        self._events: List[Dict[str, Any]] = []
        self._snapshots: Dict[int, Dict[str, Any]] = {}

    #  ── 基本记录 & 查询 ────────────────────────────────────────────
    def record(
        self,
        action: str,
        step: int,
        modules: Optional[List[str]] = None,
        data: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        """追加一条审计记录。"""
        event = {
            "timestamp": time.time(),
            "step": int(step),
            "action": action,
            "modules": list(modules) if modules else [],
            "data": dict(data) if data else {},
        }
        event.update(extra)
        self._events.append(event)
        return event

    def snapshot(self, step: int, diagnostic: Dict[str, Any]) -> Dict[str, Any]:
        """保存某个 step 的诊断快照（用于后续对比）。"""
        snap = {
            "step": int(step),
            "timestamp": time.time(),
            "diagnostic": dict(diagnostic),
        }
        self._snapshots[int(step)] = snap
        return snap

    def get_snapshots(self) -> Dict[int, Dict[str, Any]]:
        """返回所有保存的诊断快照。"""
        return {k: dict(v) for k, v in self._snapshots.items()}

    def all_events(self) -> List[Dict[str, Any]]:
        return [dict(e) for e in self._events]

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self):
        return iter(self._events)

    def filter(
        self,
        step_min: Optional[int] = None,
        step_max: Optional[int] = None,
        actions: Optional[List[str]] = None,
        modules: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """按条件过滤事件。"""
        results = []
        for event in self._events:
            if step_min is not None and event["step"] < step_min:
                continue
            if step_max is not None and event["step"] > step_max:
                continue
            if actions is not None and event["action"] not in actions:
                continue
            if modules is not None:
                if not any(m in event["modules"] for m in modules):
                    continue
            results.append(dict(event))
        return results

    #  ── 时间线 ─────────────────────────────────────────────────────
    def timeline(
        self,
        step_min: Optional[int] = None,
        step_max: Optional[int] = None,
        modules: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        生成按时间（step + timestamp）排序的复盘时间线。

        每条记录额外附加：
        - sequence_idx: 事件序号（从 0 开始）
        - prev_step: 上一事件的 step
        - action_category: 类别标签（check/success/rollback/skip/dry_run/other）
        """
        raw = self.filter(step_min=step_min, step_max=step_max, modules=modules)
        raw.sort(key=lambda e: (e["step"], e["timestamp"]))
        for i, e in enumerate(raw):
            e["sequence_idx"] = i
            e["prev_step"] = raw[i - 1]["step"] if i > 0 else None
            a = e["action"]
            if a in CHECK_ACTIONS:
                cat = "check"
            elif a in SUCCESS_ACTIONS:
                cat = "success"
            elif a in ROLLBACK_ACTIONS:
                cat = "rollback"
            elif a in SKIP_ACTIONS:
                cat = "skip"
            elif a in DRY_RUN_ACTIONS:
                cat = "dry_run"
            else:
                cat = "other"
            e["action_category"] = cat
        return raw

    #  ── 范围统计 ───────────────────────────────────────────────────
    def range_summary(
        self,
        step_min: Optional[int] = None,
        step_max: Optional[int] = None,
        high_risk_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        对指定 step 范围生成统计摘要：
        - 纠缠指数最高的时刻
        - 第一次进入高风险的时刻
        - 每次回滚前后的状态变化
        - 写回 / 回滚 / 跳过 的计数

        Args:
            step_min / step_max: 范围（包含两端）
            high_risk_threshold: 高风险纠缠阈值，默认用 1.5

        Returns:
            汇总字典，可直接附加到 JSON 导出
        """
        if high_risk_threshold is None:
            high_risk_threshold = 1.5

        events = self.filter(step_min=step_min, step_max=step_max)
        checks = [e for e in events if e["action"] in CHECK_ACTIONS]

        # 1) 纠缠指数最高时刻
        peak_entanglement = None
        peak_event = None
        for e in checks:
            val = e.get("data", {}).get("global_entanglement")
            if val is None:
                continue
            if peak_entanglement is None or val > peak_entanglement:
                peak_entanglement = val
                peak_event = {
                    "step": e["step"],
                    "timestamp": e["timestamp"],
                    "global_entanglement": float(val),
                    "coupled_pairs": e.get("data", {}).get("coupled_pairs", []),
                }

        # 2) 第一次进入高风险时刻
        first_high_risk = None
        for e in checks:
            val = e.get("data", {}).get("global_entanglement")
            if val is not None and val >= high_risk_threshold:
                first_high_risk = {
                    "step": e["step"],
                    "timestamp": e["timestamp"],
                    "global_entanglement": float(val),
                    "threshold": float(high_risk_threshold),
                }
                break

        # 3) 回滚前后的状态变化
        rollback_transitions: List[Dict[str, Any]] = []
        for i, e in enumerate(events):
            if e["action"] in ROLLBACK_ACTIONS:
                # 找之前最近的一次 topology_check 作为 "before"
                before_check = None
                for j in range(i - 1, -1, -1):
                    if events[j]["action"] in CHECK_ACTIONS:
                        before_check = events[j]
                        break
                # 找之后最近的一次 topology_check 作为 "after"
                after_check = None
                for j in range(i + 1, len(events)):
                    if events[j]["action"] in CHECK_ACTIONS:
                        after_check = events[j]
                        break

                before_val = (
                    before_check.get("data", {}).get("global_entanglement")
                    if before_check else None
                )
                after_val = (
                    after_check.get("data", {}).get("global_entanglement")
                    if after_check else None
                )

                rollback_transitions.append({
                    "step": e["step"],
                    "action": e["action"],
                    "distortion": float(e.get("data", {}).get("distortion"))
                    if e.get("data", {}).get("distortion") is not None else None,
                    "threshold": float(e.get("data", {}).get("threshold"))
                    if e.get("data", {}).get("threshold") is not None else None,
                    "entanglement_before": float(before_val) if before_val is not None else None,
                    "entanglement_after": float(after_val) if after_val is not None else None,
                    "entanglement_delta": float(after_val - before_val)
                    if (before_val is not None and after_val is not None) else None,
                    "modules": list(e["modules"]),
                })

        # 4) 总体计数
        n_success = sum(1 for e in events if e["action"] in SUCCESS_ACTIONS)
        n_rollback = sum(1 for e in events if e["action"] in ROLLBACK_ACTIONS)
        n_skip = sum(1 for e in events if e["action"] in SKIP_ACTIONS)
        n_checks = len(checks)

        # 5) 纠缠持续升高且无成功写回 → 复盘结论
        analysis = None
        if checks:
            sorted_checks = sorted(checks, key=lambda e: (e["step"], e["timestamp"]))
            ent_list = [
                c.get("data", {}).get("global_entanglement")
                for c in sorted_checks
                if c.get("data", {}).get("global_entanglement") is not None
            ]
            if len(ent_list) >= 2:
                is_increasing = all(
                    ent_list[i + 1] >= ent_list[i] for i in range(len(ent_list) - 1)
                )
                if is_increasing and n_success == 0:
                    analysis = {
                        "flag": "entanglement_rising_no_commit",
                        "conclusion": (
                            f"纠缠指数在 step {sorted_checks[0]['step']} 到 "
                            f"{sorted_checks[-1]['step']} 持续单调上升 "
                            f"({ent_list[0]:.4f} → {ent_list[-1]:.4f})，"
                            f"期间 {n_rollback} 次回滚/暂停，没有任何成功写回。"
                            f"可能是调度器阈值过于保守或保距映射不够好。"
                        ),
                        "n_rollback_in_range": n_rollback,
                        "n_success_in_range": n_success,
                        "entanglement_start": float(ent_list[0]),
                        "entanglement_end": float(ent_list[-1]),
                    }

        return {
            "step_range": [
                min((e["step"] for e in events), default=0),
                max((e["step"] for e in events), default=0),
            ] if events else [0, 0],
            "event_count": len(events),
            "check_count": n_checks,
            "success_count": n_success,
            "rollback_count": n_rollback,
            "skip_count": n_skip,
            "peak_entanglement_event": peak_event,
            "first_high_risk_event": first_high_risk,
            "rollback_transitions": rollback_transitions,
            "analysis": analysis,
            "high_risk_threshold": float(high_risk_threshold),
        }

    #  ── 计数 & 辅助 ────────────────────────────────────────────────
    def count_by_action(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for e in self._events:
            counts[e["action"]] = counts.get(e["action"], 0) + 1
        return counts

    def count_by_module(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for e in self._events:
            for m in e["modules"]:
                counts[m] = counts.get(m, 0) + 1
        return counts

    def last_event(self, action: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if action is None:
            return dict(self._events[-1]) if self._events else None
        for event in reversed(self._events):
            if event["action"] == action:
                return dict(event)
        return None

    #  ── 导出（带可选汇总） ─────────────────────────────────────────
    def export_json(
        self,
        path: str,
        pretty: bool = True,
        default: Optional[Callable[[Any], Any]] = None,
        include_summary: bool = False,
        step_min: Optional[int] = None,
        step_max: Optional[int] = None,
    ) -> str:
        """
        导出为 JSON 文件。

        Args:
            include_summary: False（默认）= 事件数组（向后兼容）；
                             True = dict，带 events/summary/timeline/snapshots
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

        events = self.filter(step_min=step_min, step_max=step_max)

        if include_summary:
            payload: Any = {
                "events": events,
                "event_count": len(events),
                "summary": self.range_summary(step_min=step_min, step_max=step_max),
                "timeline": self.timeline(step_min=step_min, step_max=step_max),
                "snapshots": {
                    str(k): v for k, v in self._snapshots.items()
                    if (step_min is None or k >= step_min)
                    and (step_max is None or k <= step_max)
                },
            }
        else:
            payload = events

        with open(path, "w", encoding="utf-8") as f:
            if pretty:
                json.dump(payload, f, indent=2, ensure_ascii=False, default=default)
            else:
                json.dump(payload, f, ensure_ascii=False, default=default)
        return path

    def export_jsonl(
        self,
        path: str,
        default: Optional[Callable[[Any], Any]] = None,
        step_min: Optional[int] = None,
        step_max: Optional[int] = None,
        include_summary: bool = False,
        high_risk_threshold: Optional[float] = None,
        summary_position: str = "header",  # "header" / "footer" / "both"
    ) -> str:
        """
        导出为 JSONL 文件（每行一条 JSON）。

        Args:
            path: 输出文件路径
            default: JSON 序列化 fallback 函数
            step_min / step_max: 仅导出该 step 范围（含两端）；汇总也只基于该范围
            include_summary: 是否附加范围汇总行（metadata/summary 行，可被流式工具直接识别）
            high_risk_threshold: 汇总用的高风险纠缠阈值
            summary_position: 汇总行位置
                - "header"（默认）：开头两行 __metadata__ + __range_summary__
                - "footer"：结尾两行 __range_summary__ + __metadata__
                - "both"：头尾都有
            汇总行用 `{"_kind": "__metadata__"}` / `{"_kind": "__range_summary__"}` 标记，
            便于下游工具跳过/识别。
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        events = self.filter(step_min=step_min, step_max=step_max)

        # 范围汇总（仅基于该范围内事件）
        range_summary_data: Optional[Dict[str, Any]] = None
        metadata_row: Optional[Dict[str, Any]] = None
        if include_summary:
            range_summary_data = self.range_summary(
                step_min=step_min, step_max=step_max,
                high_risk_threshold=high_risk_threshold,
            )
            # 基于该范围的快照
            filtered_snapshots = {
                str(k): v for k, v in self._snapshots.items()
                if (step_min is None or k >= step_min)
                and (step_max is None or k <= step_max)
            }
            metadata_row = {
                "_kind": "__metadata__",
                "generated_at": time.time(),
                "step_min": step_min,
                "step_max": step_max,
                "event_count": len(events),
                "snapshot_steps": sorted(
                    int(k) for k in filtered_snapshots.keys()
                ),
                "snapshot_count": len(filtered_snapshots),
            }
            summary_row = {
                "_kind": "__range_summary__",
                **range_summary_data,
            }
            header_rows = []
            footer_rows = []
            if summary_position in ("header", "both"):
                header_rows.append(metadata_row)
                header_rows.append(summary_row)
            if summary_position in ("footer", "both"):
                footer_rows.append(summary_row)
                footer_rows.append(metadata_row)
        else:
            header_rows = []
            footer_rows = []

        with open(path, "w", encoding="utf-8") as f:
            for row in header_rows:
                f.write(json.dumps(row, ensure_ascii=False, default=default) + "\n")
            for event in events:
                f.write(
                    json.dumps(event, ensure_ascii=False, default=default) + "\n"
                )
            for row in footer_rows:
                f.write(json.dumps(row, ensure_ascii=False, default=default) + "\n")
        return path

    def append_jsonl(
        self,
        path: str,
        default: Optional[Callable[[Any], Any]] = None,
        since_index: int = 0,
    ) -> int:
        """增量追加到 JSONL 文件。"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for i in range(since_index, len(self._events)):
                line = json.dumps(self._events[i], ensure_ascii=False, default=default)
                f.write(line + "\n")
        return len(self._events)

    #  ── 快照对比 ───────────────────────────────────────────────────
    def compare_snapshots(
        self,
        step_a: int,
        step_b: int,
    ) -> Dict[str, Any]:
        """
        对比两个已保存的诊断快照。

        修复：total_decouplings_so_far 本身就计的是成功写回数（不含回滚），
        因此 commits_delta 直接用 total_decouplings_so_far 的差即可，
        不再做 (decouplings - rollbacks) 这种会产生负数的错误运算。

        增强：
        - 按模块列出 环绕数变化 / 互缠绕变化 / 观察名单变化 / 参与暂停次数 / 写回成功次数
        - 主要卡住模块排名（回滚多但写回少的模块）
        - 明确给出"调度器是否偏保守"的结论
        """
        snap_a = self._snapshots.get(step_a)
        snap_b = self._snapshots.get(step_b)

        if snap_a is None or snap_b is None:
            return {
                "error": "snapshot_not_found",
                "available_steps": sorted(self._snapshots.keys()),
                "requested": [step_a, step_b],
            }

        d_a = snap_a["diagnostic"]
        d_b = snap_b["diagnostic"]

        def _sub(a_val, b_val):
            if a_val is None or b_val is None:
                return None
            try:
                return float(b_val - a_val)
            except (TypeError, ValueError):
                return None

        # ── 全局纠缠 ──
        ent_delta = _sub(d_a.get("global_entanglement"), d_b.get("global_entanglement"))

        # ── 模块级：环绕数变化 ──
        wind_a = d_a.get("winding_numbers") or {}
        wind_b = d_b.get("winding_numbers") or {}
        all_module_keys = set(wind_a.keys()) | set(wind_b.keys())
        winding_deltas = {
            k: _sub(wind_a.get(k), wind_b.get(k)) for k in all_module_keys
        }

        # ── 模块级：互缠绕变化（把 pair 级的拆到每个模块上累加）──
        link_a = d_a.get("linking_numbers") or {}
        link_b = d_b.get("linking_numbers") or {}
        all_link_keys = set(link_a.keys()) | set(link_b.keys())
        linking_pair_deltas = {
            k: _sub(link_a.get(k), link_b.get(k)) for k in all_link_keys
        }
        per_module_linking_delta: Dict[str, float] = defaultdict(float)
        for pair_key, d_val in linking_pair_deltas.items():
            if d_val is None:
                continue
            parts = pair_key.replace(" ", "").split("-")
            for part in parts:
                if part:
                    per_module_linking_delta[part] += float(d_val)

        # ── 模块级：截面穿越变化 ──
        cross_a = d_a.get("section_crossings") or {}
        cross_b = d_b.get("section_crossings") or {}
        all_cross_keys = set(cross_a.keys()) | set(cross_b.keys())
        crossing_deltas = {
            k: (int(cross_b.get(k, 0)) - int(cross_a.get(k, 0)))
            for k in all_cross_keys
        }

        # ── 全局：回滚 & 写回（修复写回计数 bug）──
        roll_a = int(d_a.get("total_rollbacks_so_far") or 0)
        roll_b = int(d_b.get("total_rollbacks_so_far") or 0)
        roll_delta = roll_b - roll_a
        # total_decouplings_so_far = 成功写回数（不含回滚）
        commit_a = int(d_a.get("total_decouplings_so_far") or 0)
        commit_b = int(d_b.get("total_decouplings_so_far") or 0)
        commit_delta = commit_b - commit_a
        # 防负数（用户配置重置等极端情况）
        roll_delta = max(roll_delta, 0)
        commit_delta = max(commit_delta, 0)
        attempts_delta = roll_delta + commit_delta

        # ── 观察名单变化 ──
        wl_a = set(d_a.get("current_watchlist") or [])
        wl_b = set(d_b.get("current_watchlist") or [])
        watchlist_added = sorted(wl_b - wl_a)
        watchlist_removed = sorted(wl_a - wl_b)
        watchlist_still = sorted(wl_a & wl_b)

        # ── 利用审计日志：模块级回滚 / 写回 / 暂停次数（step_a < step <= step_b）──
        events_in_range = self.filter(step_min=step_a, step_max=step_b)
        per_module_rollbacks: Dict[str, int] = defaultdict(int)
        per_module_commits: Dict[str, int] = defaultdict(int)
        per_module_pauses: Dict[str, int] = defaultdict(int)

        for e in events_in_range:
            mods = e.get("modules") or []
            act = e["action"]
            if act == "decoupling_rolled_back":
                for m in mods:
                    per_module_rollbacks[m] += 1
            elif act == "decoupling_performed":
                for m in mods:
                    per_module_commits[m] += 1
            elif act in ("rollback_pause_enforced", "decoupling_paused"):
                for m in mods:
                    per_module_pauses[m] += 1

        # ── 模块级汇总表 ──
        all_modules_sorted = sorted(all_module_keys)
        per_module_breakdown: Dict[str, Dict[str, Any]] = {}
        for m in all_modules_sorted:
            per_module_breakdown[m] = {
                "winding_delta": winding_deltas.get(m),
                "linking_delta_sum": float(per_module_linking_delta.get(m, 0.0)),
                "crossing_delta": int(crossing_deltas.get(m, 0)),
                "rollbacks_in_range": int(per_module_rollbacks.get(m, 0)),
                "commits_in_range": int(per_module_commits.get(m, 0)),
                "pauses_in_range": int(per_module_pauses.get(m, 0)),
                "watchlist_status": (
                    "still_watched" if m in watchlist_still
                    else "added" if m in watchlist_added
                    else "removed" if m in watchlist_removed
                    else "never_watched"
                ),
                "commit_rate": (
                    round(
                        per_module_commits.get(m, 0)
                        / max(
                            per_module_commits.get(m, 0)
                            + per_module_rollbacks.get(m, 0),
                            1,
                        ),
                        3,
                    )
                ),
            }

        # ── 卡住模块排名：回滚多且写回少的模块 ──
        stuck_score = [
            (m, per_module_rollbacks.get(m, 0) - per_module_commits.get(m, 0))
            for m in all_modules_sorted
        ]
        stuck_score.sort(key=lambda x: -x[1])
        top_stuck_modules = [
            {"module": m, "stuck_score": s,
             "rollbacks": int(per_module_rollbacks.get(m, 0)),
             "commits": int(per_module_commits.get(m, 0))}
            for m, s in stuck_score if s > 0
        ]

        # ── 复盘结论 ──
        conclusion_lines: List[str] = []
        conservative_flag = False

        if ent_delta is not None:
            if ent_delta > 0 and commit_delta == 0 and roll_delta > 0:
                conservative_flag = True
                conclusion_lines.append(
                    f"[ALERT/CONSERVATIVE] step {step_a} → {step_b} 纠缠指数上升 "
                    f"{ent_delta:.4f}，期间 {roll_delta} 次回滚但 0 次成功写回。"
                    f" 调度器明显偏保守——阈值可能过严或保距映射失败率过高。"
                )
            elif ent_delta < 0 and commit_delta > 0:
                conclusion_lines.append(
                    f"[OK] step {step_a} → {step_b} 纠缠指数下降 {abs(ent_delta):.4f}，"
                    f"伴随 {commit_delta} 次成功写回，调度器有效。"
                )
            elif ent_delta > 0 and commit_delta > 0:
                conclusion_lines.append(
                    f"[WARN] 纠缠上升 {ent_delta:.4f} 但仍有 {commit_delta} 次写回。"
                    f" 可能训练本身正在进入高缠阶段，可考虑降低阈值或增加频率。"
                )
            elif ent_delta <= 0 and commit_delta == 0 and roll_delta == 0:
                conclusion_lines.append(
                    f"[INFO] 纠缠变化 {ent_delta:+.4f}，期间既无回滚也无写回，"
                    f"调度器处于空闲或 cooldown 状态。"
                )

        if roll_delta >= 3 and commit_delta == 0:
            conservative_flag = True
            top3 = [f"{x['module']}(rb={x['rollbacks']})" for x in top_stuck_modules[:3]]
            top3_str = ", ".join(top3) if top3 else "(无)"
            conclusion_lines.append(
                f"[ALERT] 期间触发 {roll_delta} 次回滚但 0 次写回，"
                f"主要卡住模块：{top3_str}。建议人工介入。"
            )

        if commit_delta > 0 and roll_delta > commit_delta * 2:
            conservative_flag = True
            fail_rate = roll_delta / max(attempts_delta, 1)
            conclusion_lines.append(
                f"[WARN/CONSERVATIVE] 失败率 = {fail_rate:.0%} "
                f"（{roll_delta} 回滚 / {attempts_delta} 总尝试），"
                f"写回数偏低。建议适当放宽保距阈值或改进保距映射。"
            )

        if watchlist_added and not top_stuck_modules:
            conclusion_lines.append(
                f"[INFO] 观察名单新增 {len(watchlist_added)} 个模块：{watchlist_added}。"
            )

        verdict = None
        if conservative_flag:
            verdict = "conservative"
        elif commit_delta > 0 and (ent_delta is not None and ent_delta < 0):
            verdict = "effective"
        else:
            verdict = "neutral"

        return {
            "step_a": step_a,
            "step_b": step_b,
            "verdict": verdict,  # conservative / effective / neutral
            "conservative_flag": conservative_flag,
            "global_entanglement": {
                "before": d_a.get("global_entanglement"),
                "after": d_b.get("global_entanglement"),
                "delta": ent_delta,
            },
            "global_counts": {
                "rollbacks_before": roll_a,
                "rollbacks_after": roll_b,
                "rollbacks_delta": roll_delta,
                # total_decouplings_so_far = 成功写回数（已修复负数 bug）
                "commits_before": commit_a,
                "commits_after": commit_b,
                "commits_delta": commit_delta,
                "attempts_delta": attempts_delta,
            },
            "winding_deltas": winding_deltas,
            "linking_pair_deltas": linking_pair_deltas,
            "per_module_linking_delta_sum": dict(per_module_linking_delta),
            "crossing_deltas": crossing_deltas,
            "watchlist": {
                "before": sorted(wl_a),
                "after": sorted(wl_b),
                "added": watchlist_added,
                "removed": watchlist_removed,
                "still_watched": watchlist_still,
            },
            "per_module_breakdown": per_module_breakdown,
            "top_stuck_modules": top_stuck_modules,
            "conclusions": conclusion_lines,
        }

    def clear(self) -> None:
        self._events.clear()
        self._snapshots.clear()

    def summary(self) -> Dict[str, Any]:
        """快速摘要（含时间线和快照数）。"""
        counts = self.count_by_action()
        total = len(self._events)
        first_step = self._events[0]["step"] if self._events else 0
        last_step = self._events[-1]["step"] if self._events else 0

        rollback_events = self.filter(actions=list(ROLLBACK_ACTIONS))
        commit_events = self.filter(actions=list(SUCCESS_ACTIONS))
        skip_events = self.filter(actions=list(SKIP_ACTIONS))

        return {
            "total_events": total,
            "step_range": [first_step, last_step],
            "action_counts": counts,
            "n_decoupling_committed": len(commit_events),
            "n_decoupling_rolled_back": len(rollback_events),
            "n_decoupling_skipped": len(skip_events),
            "n_snapshots": len(self._snapshots),
            "snapshot_steps": sorted(self._snapshots.keys()),
            "module_participation": self.count_by_module(),
        }
