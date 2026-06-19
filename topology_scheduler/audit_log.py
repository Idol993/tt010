from __future__ import annotations

import time
import json
import os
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


class TopologyAuditLog:
    """
    会话级拓扑审计日志。

    记录每次拓扑检查、dry-run、成功写回、回滚、跳过脱耦等事件，
    支持按 step 范围、动作类型、模块名过滤，并可导出为 JSON 或 JSONL。

    典型使用：
        log = TopologyAuditLog()
        log.record("topology_check", step=100, modules=["a", "b"], data={...})
        log.filter(step_min=50, step_max=200, actions=["decoupling_rolled_back"])
        log.export_json("audit.json")
    """

    def __init__(self) -> None:
        self._events: List[Dict[str, Any]] = []

    def record(
        self,
        action: str,
        step: int,
        modules: Optional[List[str]] = None,
        data: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        """
        追加一条审计记录。

        Args:
            action: 动作类型（参见 VALID_ACTIONS）
            step: 当前训练步数
            modules: 涉及的模块列表
            data: 动作相关的详细数据
            **extra: 额外字段

        Returns:
            被记录的事件字典
        """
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

    def all_events(self) -> List[Dict[str, Any]]:
        """返回所有事件的副本。"""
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
        """
        按条件过滤事件。

        Args:
            step_min: 最小 step（包含）
            step_max: 最大 step（包含）
            actions: 动作类型白名单
            modules: 涉及模块中至少匹配一个

        Returns:
            满足条件的事件列表（深拷贝）
        """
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

    def count_by_action(self) -> Dict[str, int]:
        """按动作类型统计事件数量。"""
        counts: Dict[str, int] = {}
        for e in self._events:
            counts[e["action"]] = counts.get(e["action"], 0) + 1
        return counts

    def count_by_module(self) -> Dict[str, int]:
        """按模块统计事件参与次数。"""
        counts: Dict[str, int] = {}
        for e in self._events:
            for m in e["modules"]:
                counts[m] = counts.get(m, 0) + 1
        return counts

    def last_event(self, action: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """获取最后一条事件（可限定动作类型）。"""
        if action is None:
            return dict(self._events[-1]) if self._events else None
        for event in reversed(self._events):
            if event["action"] == action:
                return dict(event)
        return None

    def export_json(
        self,
        path: str,
        pretty: bool = True,
        default: Optional[Callable[[Any], Any]] = None,
    ) -> str:
        """
        导出为单个 JSON 文件（数组形式）。

        Args:
            path: 输出文件路径
            pretty: 是否格式化缩进
            default: JSON 序列化 fallback 函数

        Returns:
            输出文件路径
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            if pretty:
                json.dump(
                    self._events, f, indent=2, ensure_ascii=False, default=default
                )
            else:
                json.dump(self._events, f, ensure_ascii=False, default=default)
        return path

    def export_jsonl(
        self,
        path: str,
        default: Optional[Callable[[Any], Any]] = None,
    ) -> str:
        """
        导出为 JSONL 文件（每行一条 JSON）。

        适合长训练任务的日志追加和流式处理。

        Args:
            path: 输出文件路径
            default: JSON 序列化 fallback 函数

        Returns:
            输出文件路径
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for event in self._events:
                line = json.dumps(event, ensure_ascii=False, default=default)
                f.write(line + "\n")
        return path

    def append_jsonl(
        self,
        path: str,
        default: Optional[Callable[[Any], Any]] = None,
        since_index: int = 0,
    ) -> int:
        """
        增量追加到 JSONL 文件。

        仅追加 from_index 之后新增的事件，适合边训练边写日志。

        Args:
            path: JSONL 文件路径
            default: JSON 序列化 fallback
            since_index: 从该下标开始追加（一般用上次返回的计数）

        Returns:
            当前事件总数（下次可作 since_index 用）
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for i in range(since_index, len(self._events)):
                line = json.dumps(self._events[i], ensure_ascii=False, default=default)
                f.write(line + "\n")
        return len(self._events)

    def clear(self) -> None:
        """清空所有事件。"""
        self._events.clear()

    def summary(self) -> Dict[str, Any]:
        """快速摘要。"""
        counts = self.count_by_action()
        total = len(self._events)
        first_step = self._events[0]["step"] if self._events else 0
        last_step = self._events[-1]["step"] if self._events else 0

        rollback_events = self.filter(actions=["decoupling_rolled_back", "rollback_pause_enforced"])
        commit_events = self.filter(actions=["decoupling_performed"])
        skip_events = self.filter(actions=["decoupling_skipped"])

        return {
            "total_events": total,
            "step_range": [first_step, last_step],
            "action_counts": counts,
            "n_decoupling_committed": len(commit_events),
            "n_decoupling_rolled_back": len(rollback_events),
            "n_decoupling_skipped": len(skip_events),
            "module_participation": self.count_by_module(),
        }
