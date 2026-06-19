from __future__ import annotations

from typing import Dict, Tuple, Optional, List
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from .isometry import IsometricMapper


class PoincareDecoupler:
    """
    庞加莱截面脱耦模块。

    核心思想：
    在动力系统理论中，庞加莱截面是一个与系统轨迹横截（transverse）相交的超平面。
    通过将缠绕的高维轨迹投影到合适选择的庞加莱截面上，
    可以将复杂的纽结/环扣结构"切开"并展开为独立的低维流形。

    算法流程：
    1. 分析缠绕模块的参数流形结构
    2. 选择最优分离超平面（最大化流形在截面两侧的分布差异）
    3. 将轨迹穿越该截面，得到新的截面坐标系参数化
    4. 应用保距映射确保距离结构保持
    """

    def __init__(
        self,
        isometry: Optional[IsometricMapper] = None,
        n_candidate_planes: int = 20,
        section_epsilon: float = 1e-4,
    ) -> None:
        self.isometry = isometry or IsometricMapper(max_distortion=0.03)
        self.n_candidate_planes = n_candidate_planes
        self.section_epsilon = section_epsilon

        self._section_normal: Optional[np.ndarray] = None
        self._section_offset: float = 0.0
        self._module_params_map: Dict[str, Dict] = {}
        self._last_non_crossing_modules: List[str] = []

    def decouple_modules(
        self,
        module_params: Dict[str, np.ndarray],
        embeddings: Dict[str, np.ndarray],
        coupled_pairs: Optional[List[Tuple[str, str]]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict]:
        """
        执行庞加莱截面脱耦操作。

        支持不同模块具有不同参数维度：
        - 在低维嵌入空间中计算庞加莱截面（维度统一）
        - 对每个模块独立进行保距映射

        Args:
            module_params: 各模块的原始参数轨迹 {name: (T, D)}
            embeddings: 各模块的低维嵌入 {name: (T, n_components)}
            coupled_pairs: 需要特别处理的缠绕模块对，如为None则处理所有模块

        Returns:
            decoupled_params: 脱耦后的新参数轨迹 {name: (T, D_new)}
            info: 脱耦过程的详细信息（截面参数、失真度等）
        """
        if coupled_pairs is None:
            names = list(module_params.keys())
            coupled_pairs = []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    coupled_pairs.append((names[i], names[j]))

        all_names = set()
        for pair in coupled_pairs:
            all_names.update(pair)
        all_names = list(all_names)

        if len(all_names) < 2:
            return module_params, {"skipped": True, "reason": "insufficient modules"}

        module_dims = {n: module_params[n].shape[1] for n in all_names}
        module_lengths = {n: module_params[n].shape[0] for n in all_names}
        all_same_dim = len(set(module_dims.values())) == 1

        self._section_normal, self._section_offset = self._find_optimal_section(
            embeddings, all_names, require_all_cross=True
        )

        if self._section_normal is None:
            non_crossing = list(self._last_non_crossing_modules)
            return dict(module_params), {
                "skipped": True,
                "reason": "no_valid_section_all_modules_must_cross",
                "non_crossing_modules": non_crossing,
                "message": (
                    f"Cannot find a Poincaré section where all modules cross. "
                    f"Modules that never cross the best candidate section: {non_crossing}. "
                    f"Skipping decoupling to avoid invalid reparametrization."
                ),
            }

        section_coords = self._project_to_section_coordinates(
            embeddings, all_names, self._section_normal, self._section_offset
        )

        decoupled_params: Dict[str, np.ndarray] = {}
        distortion_values: List[float] = []

        if all_same_dim:
            concat_params = np.vstack([module_params[n] for n in all_names])
            concat_section = np.vstack([section_coords[n] for n in all_names])
            original_geodesic = self._compute_geodesic_from_params(concat_params)

            mapped_concat, distortion = self.isometry.fit_preserving_map(
                original_params=concat_params,
                target_coords=concat_section,
                original_geodesic=original_geodesic,
            )

            idx = 0
            for name in all_names:
                T = module_lengths[name]
                decoupled_params[name] = mapped_concat[idx:idx + T]
                idx += T
            distortion_values.append(distortion)
        else:
            for name in all_names:
                orig = module_params[name]
                sec = section_coords[name]
                geo = self._compute_geodesic_from_params(orig)

                mapped, dist = self.isometry.fit_preserving_map(
                    original_params=orig,
                    target_coords=sec,
                    original_geodesic=geo,
                )
                decoupled_params[name] = mapped
                distortion_values.append(dist)

        avg_distortion = float(np.mean(distortion_values))
        max_distortion = float(np.max(distortion_values)) if distortion_values else -1

        for name in module_params.keys():
            if name not in decoupled_params:
                decoupled_params[name] = module_params[name]

        info = {
            "skipped": False,
            "section_normal": self._section_normal.copy(),
            "section_offset": self._section_offset,
            "distortion": avg_distortion,
            "max_distortion": max_distortion,
            "distortion_ok": max_distortion <= self.isometry.max_distortion,
            "n_modules_decoupled": len(all_names),
            "coupled_pairs": coupled_pairs,
            "heterogeneous_dims": not all_same_dim,
            "module_dims": dict(module_dims),
            "section_intersections": self._count_section_intersections(
                embeddings, all_names
            ),
        }

        self._module_params_map = {
            name: {
                "original_mean": module_params[name].mean(axis=0),
                "decoupled_mean": decoupled_params[name].mean(axis=0),
                "length": module_lengths[name],
                "dim": module_dims[name],
            }
            for name in all_names
        }

        return decoupled_params, info

    def _find_optimal_section(
        self,
        embeddings: Dict[str, np.ndarray],
        module_names: List[str],
        require_all_cross: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """
        寻找最优的庞加莱截面超平面。

        优化目标：找到法向量n和偏移量b，使得超平面 f(x) = n·x + b = 0
        能够最大化不同模块轨迹的截面穿越时间差异，
        从而在截面坐标系中将它们分离开。

        当 require_all_cross=True 时，只返回每个参与模块都真实穿过
        的截面；如果不存在这样的截面，返回 None 表示无有效截面。

        候选截面生成策略：
        1. PCA主成分方向（捕捉最大方差方向）
        2. 模块质心连线方向（捕捉模块间分离方向）
        3. 随机子空间采样（增强鲁棒性）
        """
        all_points = np.vstack([embeddings[n] for n in module_names])
        D = all_points.shape[1]

        candidates: List[Tuple[np.ndarray, float]] = []
        scores: List[float] = []

        pca = PCA(n_components=min(D, len(module_names) + 2))
        pca.fit(all_points)
        for i in range(pca.components_.shape[0]):
            normal = pca.components_[i]
            offsets = self._generate_offsets(all_points, normal)
            for offset in offsets:
                candidates.append((normal, offset))
                scores.append(self._evaluate_section(
                    embeddings, module_names, normal, offset
                ))

        centroids = {n: embeddings[n].mean(axis=0) for n in module_names}
        names_list = module_names
        for i in range(len(names_list)):
            for j in range(i + 1, len(names_list)):
                diff = centroids[names_list[j]] - centroids[names_list[i]]
                if np.linalg.norm(diff) > 1e-10:
                    normal = diff / np.linalg.norm(diff)
                    offsets = self._generate_offsets(all_points, normal)
                    for offset in offsets:
                        candidates.append((normal, offset))
                        scores.append(self._evaluate_section(
                            embeddings, module_names, normal, offset
                        ))

        rng = np.random.RandomState(42)
        for _ in range(self.n_candidate_planes):
            random_vec = rng.randn(D)
            norm = np.linalg.norm(random_vec)
            if norm > 1e-10:
                normal = random_vec / norm
                offsets = self._generate_offsets(all_points, normal)
                for offset in offsets[:3]:
                    candidates.append((normal, offset))
                    scores.append(self._evaluate_section(
                        embeddings, module_names, normal, offset
                    ))

        if not candidates:
            normal = np.zeros(D)
            normal[0] = 1.0
            offset = -np.median(all_points[:, 0])
            return normal, offset

        if require_all_cross:
            valid_indices = []
            for idx, (normal, offset) in enumerate(candidates):
                crossings = self._count_crossings_for_section(
                    embeddings, module_names, normal, offset
                )
                if all(crossings[n] > 0 for n in module_names):
                    valid_indices.append(idx)

            if not valid_indices:
                best_overall_idx = int(np.argmax(scores))
                best_normal, best_offset = candidates[best_overall_idx]
                crossings = self._count_crossings_for_section(
                    embeddings, module_names, best_normal, best_offset
                )
                non_crossing = [n for n in module_names if crossings[n] == 0]
                self._last_non_crossing_modules = non_crossing
                return None, 0.0

            best_valid_idx = max(valid_indices, key=lambda i: scores[i])
            return candidates[best_valid_idx]

        best_idx = int(np.argmax(scores))
        return candidates[best_idx]

    def _count_crossings_for_section(
        self,
        embeddings: Dict[str, np.ndarray],
        module_names: List[str],
        normal: np.ndarray,
        offset: float,
    ) -> Dict[str, int]:
        """统计各模块对给定截面的穿越次数。"""
        counts = {}
        for name in module_names:
            emb = embeddings[name]
            f_vals = emb @ normal + offset
            crossings = self._find_crossing_times(f_vals)
            counts[name] = len(crossings)
        return counts

    def _generate_offsets(
        self,
        points: np.ndarray,
        normal: np.ndarray,
        n_offsets: int = 5,
    ) -> List[float]:
        """为给定法向量生成一组候选偏移量。"""
        projections = points @ normal
        min_p, max_p = projections.min(), projections.max()
        range_p = max_p - min_p

        if range_p < 1e-10:
            return [-(min_p + max_p) / 2.0]

        offsets = []
        for i in range(n_offsets):
            t = (i + 1) / (n_offsets + 1)
            p_val = min_p + t * range_p
            offsets.append(-p_val)
        return offsets

    def _evaluate_section(
        self,
        embeddings: Dict[str, np.ndarray],
        module_names: List[str],
        normal: np.ndarray,
        offset: float,
    ) -> float:
        """
        评估一个庞加莱截面的质量。

        评分函数 = 模块间穿越时间差异 + 轨迹分离度 - 穿越不均匀惩罚
        """
        if len(module_names) < 2:
            return 0.0

        f_values = {}
        crossings = {}

        for name in module_names:
            emb = embeddings[name]
            f = emb @ normal + offset
            f_values[name] = f
            cross_times = self._find_crossing_times(f)
            crossings[name] = cross_times

        time_separation_score = self._crossing_time_separation(crossings)

        centroid_projections = []
        for name in module_names:
            centroid_projections.append(np.mean(f_values[name]))
        centroid_projections = np.array(centroid_projections)
        if len(centroid_projections) >= 2:
            dispersion = np.std(centroid_projections) / (
                np.max(np.abs(centroid_projections)) + 1e-10
            )
        else:
            dispersion = 0.0

        uniformity_penalty = 0.0
        for name in module_names:
            T = len(f_values[name])
            if T > 0:
                pos_ratio = np.mean(f_values[name] > 0)
                uniformity_penalty += abs(pos_ratio - 0.5)
        uniformity_penalty /= max(len(module_names), 1)

        total_score = (
            2.0 * time_separation_score
            + 1.5 * dispersion
            - 0.5 * uniformity_penalty
        )
        return total_score

    def _find_crossing_times(self, f_values: np.ndarray) -> np.ndarray:
        """找到轨迹穿越截面（f(x)=0）的时刻。"""
        T = len(f_values)
        if T < 2:
            return np.array([], dtype=int)

        signs = np.sign(f_values)
        sign_changes = signs[:-1] != signs[1:]
        zero_crossings = np.where(sign_changes)[0]

        exact_zeros = np.where(np.abs(f_values) < self.section_epsilon)[0]

        all_crossings = np.unique(np.concatenate([zero_crossings, zero_crossings + 1, exact_zeros]))
        all_crossings = np.clip(all_crossings, 0, T - 1)
        return all_crossings

    def _crossing_time_separation(
        self,
        crossings: Dict[str, np.ndarray],
    ) -> float:
        """计算不同模块穿越时间的分离程度。"""
        names = list(crossings.keys())
        if len(names) < 2:
            return 0.0

        separation_scores = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ci = crossings[names[i]]
                cj = crossings[names[j]]

                if len(ci) == 0 or len(cj) == 0:
                    separation_scores.append(1.0)
                    continue

                ci_normalized = ci / max(len(ci), 1)
                cj_normalized = cj / max(len(cj), 1)

                ci_mean = float(np.mean(ci_normalized)) if len(ci_normalized) > 0 else 0.0
                cj_mean = float(np.mean(cj_normalized)) if len(cj_normalized) > 0 else 0.0

                dist = abs(ci_mean - cj_mean)
                separation_scores.append(min(dist, 1.0))

        return float(np.mean(separation_scores)) if separation_scores else 0.0

    def _project_to_section_coordinates(
        self,
        embeddings: Dict[str, np.ndarray],
        module_names: List[str],
        normal: np.ndarray,
        offset: float,
    ) -> Dict[str, np.ndarray]:
        """
        将参数点投影到庞加莱截面坐标系中。

        新坐标系 = [平行于截面的分量, 截面穿越相位坐标, 模块分离坐标]
        """
        result: Dict[str, np.ndarray] = {}
        D = normal.shape[0]

        tangent_basis = self._compute_tangent_basis(normal)

        for name in module_names:
            emb = embeddings[name]
            T = emb.shape[0]

            f_vals = emb @ normal + offset

            parallel_coords = emb @ tangent_basis

            phase_coord = self._compute_phase_coordinate(f_vals, T)

            separation_coord = np.sign(f_vals) * np.abs(f_vals) / (np.max(np.abs(f_vals)) + 1e-10)

            combined = np.hstack([
                parallel_coords,
                phase_coord.reshape(-1, 1),
                separation_coord.reshape(-1, 1),
            ])
            result[name] = combined

        return result

    def _compute_tangent_basis(self, normal: np.ndarray) -> np.ndarray:
        """计算超平面法向量的正交补空间基（切空间基）。"""
        D = normal.shape[0]
        normal = normal.reshape(-1, 1)
        normal = normal / (np.linalg.norm(normal) + 1e-10)

        A = np.eye(D) - normal @ normal.T

        eigvals, eigvecs = np.linalg.eigh(A)
        eigvals = np.real(eigvals)
        eigvecs = np.real(eigvecs)

        tol = 1e-8
        tangent_mask = eigvals > tol
        tangent_basis = eigvecs[:, tangent_mask]

        if tangent_basis.shape[1] == 0:
            random_basis = np.random.randn(D, max(1, D - 1))
            random_basis = random_basis - normal @ (normal.T @ random_basis)
            tangent_basis, _ = np.linalg.qr(random_basis)
            tangent_basis = tangent_basis[:, :max(1, D - 1)]

        return tangent_basis

    def _compute_phase_coordinate(self, f_vals: np.ndarray, T: int) -> np.ndarray:
        """
        计算截面穿越的相位坐标。

        该坐标编码了距离最近一次穿越的"时间距离"，
        用于区分缠绕轨迹在截面两侧的不同位置。
        """
        if T < 2:
            return np.zeros(T)

        crossing_times = self._find_crossing_times(f_vals)

        phase = np.zeros(T)
        if len(crossing_times) == 0:
            cumulative = np.cumsum(np.abs(f_vals))
            phase = cumulative / (cumulative[-1] + 1e-10)
            return phase

        all_times = np.arange(T)

        for t in range(T):
            dists = np.abs(t - crossing_times)
            min_dist = np.min(dists)
            min_idx = np.argmin(dists)
            nearest_cross = crossing_times[min_idx]

            if t >= nearest_cross:
                if min_idx + 1 < len(crossing_times):
                    next_cross = crossing_times[min_idx + 1]
                    interval = next_cross - nearest_cross
                    if interval > 0:
                        phase[t] = (t - nearest_cross) / interval
                    else:
                        phase[t] = 0.0
                else:
                    phase[t] = 1.0
            else:
                if min_idx > 0:
                    prev_cross = crossing_times[min_idx - 1]
                    interval = nearest_cross - prev_cross
                    if interval > 0:
                        phase[t] = (t - prev_cross) / interval
                    else:
                        phase[t] = 0.5
                else:
                    phase[t] = t / max(nearest_cross, 1) * 0.5

        return phase

    def _compute_geodesic_from_params(self, params: np.ndarray) -> np.ndarray:
        """从参数矩阵计算成对测地线距离（k-NN最短路径近似）。"""
        from scipy.sparse.csgraph import shortest_path
        from sklearn.neighbors import NearestNeighbors

        N = params.shape[0]
        if N < 2:
            return np.zeros((N, N))

        n_neighbors = min(15, N - 1)
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
        nn.fit(params)
        distances, indices = nn.kneighbors(params)

        graph = np.full((N, N), np.inf)
        np.fill_diagonal(graph, 0.0)
        for i in range(N):
            for j_idx, j in enumerate(indices[i]):
                graph[i, j] = distances[i, j_idx]
                graph[j, i] = distances[i, j_idx]

        geodesic = shortest_path(graph, method="auto", directed=False)
        finite_mask = np.isfinite(geodesic)
        if finite_mask.any():
            max_f = geodesic[finite_mask].max()
            geodesic[~finite_mask] = max_f * 2.0
        else:
            geodesic = cdist(params, params)

        return geodesic

    def _count_section_intersections(
        self,
        embeddings: Dict[str, np.ndarray],
        module_names: List[str],
    ) -> Dict[str, int]:
        """统计各模块轨迹与截面的相交次数。"""
        counts = {}
        if self._section_normal is None:
            return {n: 0 for n in module_names}

        for name in module_names:
            emb = embeddings[name]
            f_vals = emb @ self._section_normal + self._section_offset
            crossings = self._find_crossing_times(f_vals)
            counts[name] = len(crossings)
        return counts

    def get_section_info(self) -> Dict:
        """返回当前庞加莱截面的参数信息。"""
        return {
            "normal": self._section_normal.copy() if self._section_normal is not None else None,
            "offset": self._section_offset,
            "module_mapping": self._module_params_map,
        }

    def remap_single_module(
        self,
        module_name: str,
        param_trajectory: np.ndarray,
        embedding: np.ndarray,
    ) -> Tuple[np.ndarray, Dict]:
        """
        对单个模块应用已学习的庞加莱截面映射（增量更新用）。
        """
        if self._section_normal is None:
            return param_trajectory, {"skipped": True}

        section_coords = self._project_to_section_coordinates(
            {module_name: embedding}, [module_name],
            self._section_normal, self._section_offset
        )[module_name]

        original_geodesic = self._compute_geodesic_from_params(param_trajectory)

        mapped, distortion = self.isometry.fit_preserving_map(
            original_params=param_trajectory,
            target_coords=section_coords,
            original_geodesic=original_geodesic,
        )

        info = {
            "distortion": distortion,
            "distortion_ok": distortion <= self.isometry.max_distortion,
        }
        return mapped, info
