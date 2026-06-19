from __future__ import annotations

from typing import Dict, Tuple, Optional, List
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist


class TopologyMetrics:
    """
    拓扑缠绕度量计算模块。

    核心功能：
    1. 环绕数 (Winding Number): 衡量单个模块参数流形围绕质心的环绕程度
    2. 互缠绕度 (Mutual Linking): 衡量两个模块参数流形之间的拓扑缠绕程度
    3. 全局缠绕指数 (Global Entanglement Index): 多模块整体缠绕程度的综合指标
    """

    def __init__(
        self,
        winding_threshold: float = 1.5,
        linking_threshold: float = 0.3,
        n_reference_points: int = 50,
    ) -> None:
        self.winding_threshold = winding_threshold
        self.linking_threshold = linking_threshold
        self.n_reference_points = n_reference_points
        self._last_metrics: Dict = {}

    def compute_all_metrics(
        self,
        embeddings: Dict[str, np.ndarray],
    ) -> Dict:
        """
        计算所有拓扑度量指标。

        Args:
            embeddings: 字典，键为模块名称，值为形状 (T, n_components) 的低维嵌入

        Returns:
            包含所有度量指标的字典：
            - winding_numbers: {module_name: winding_number}
            - linking_numbers: {(name_i, name_j): linking_number}
            - global_entanglement: float
            - coupled_pairs: List of pairs exceeding threshold
            - needs_decoupling: bool
        """
        winding_numbers = self._compute_winding_numbers(embeddings)
        linking_numbers = self._compute_pairwise_linking(embeddings)
        global_entanglement = self._compute_global_entanglement(
            winding_numbers, linking_numbers
        )

        coupled_pairs = [
            pair for pair, val in linking_numbers.items()
            if val > self.linking_threshold
        ]
        high_winding_modules = [
            name for name, val in winding_numbers.items()
            if val > self.winding_threshold
        ]

        needs_decoupling = (
            len(coupled_pairs) > 0 or len(high_winding_modules) >= 2
        )

        self._last_metrics = {
            "winding_numbers": winding_numbers,
            "linking_numbers": linking_numbers,
            "global_entanglement": global_entanglement,
            "coupled_pairs": coupled_pairs,
            "high_winding_modules": high_winding_modules,
            "needs_decoupling": needs_decoupling,
        }
        return self._last_metrics

    def _compute_winding_numbers(
        self,
        embeddings: Dict[str, np.ndarray],
    ) -> Dict[str, float]:
        """
        计算每个模块参数流形的环绕数。

        环绕数衡量轨迹围绕质心的环绕次数。算法：
        1. 计算轨迹的质心
        2. 将轨迹投影到质心为原点的局部坐标系
        3. 计算每个点的极角，统计角度变化总量除以2π
        """
        winding = {}
        for name, emb in embeddings.items():
            T = emb.shape[0]
            if T < 3:
                winding[name] = 0.0
                continue

            centroid = emb.mean(axis=0)
            centered = emb - centroid

            if centered.shape[1] == 2:
                winding[name] = self._winding_number_2d(centered)
            else:
                winding[name] = self._winding_number_nd(centered)

        return winding

    def _winding_number_2d(self, points: np.ndarray) -> float:
        """2D环绕数精确计算。"""
        T = points.shape[0]
        angles = np.arctan2(points[:, 1], points[:, 0])

        angle_diffs = np.diff(angles)
        angle_diffs = np.mod(angle_diffs + np.pi, 2 * np.pi) - np.pi

        total_winding = np.sum(angle_diffs) / (2 * np.pi)
        return abs(total_winding)

    def _winding_number_nd(self, points: np.ndarray) -> float:
        """
        高维环绕数近似计算。

        方法：投影到前两个主成分平面，然后计算2D环绕数。
        同时使用多个随机2D子空间取平均以获得更鲁棒的估计。
        """
        from sklearn.decomposition import PCA

        T, D = points.shape
        if D < 2:
            return 0.0

        windings = []

        pca = PCA(n_components=min(2, D))
        proj = pca.fit_transform(points)
        windings.append(self._winding_number_2d(proj))

        rng = np.random.RandomState(42)
        for _ in range(min(5, D)):
            random_vectors = rng.randn(D, 2)
            random_vectors, _ = np.linalg.qr(random_vectors)
            proj_rand = points @ random_vectors
            windings.append(self._winding_number_2d(proj_rand))

        return float(np.mean(windings))

    def _compute_pairwise_linking(
        self,
        embeddings: Dict[str, np.ndarray],
    ) -> Dict[Tuple[str, str], float]:
        """
        计算两两模块之间的互缠绕度（Linking Number近似）。

        使用高斯环绕积分的离散近似：
        L(C1, C2) = (1/(4π)) ∫∫ (r1 - r2) · (dr1 × dr2) / |r1 - r2|^3
        """
        names = list(embeddings.keys())
        linking = {}

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                name_i, name_j = names[i], names[j]
                emb_i = embeddings[name_i]
                emb_j = embeddings[name_j]

                if emb_i.shape[1] == 2 and emb_j.shape[1] == 2:
                    linking_val = self._linking_number_2d(emb_i, emb_j)
                else:
                    linking_val = self._linking_number_nd(emb_i, emb_j)

                linking[(name_i, name_j)] = linking_val

        return linking

    def _linking_number_2d(
        self, curve_a: np.ndarray, curve_b: np.ndarray
    ) -> float:
        """
        2D平面中两条曲线的缠绕度。

        方法：将一条曲线的每个点相对于另一条曲线计算环绕数，然后取平均。
        这近似了二维平面中两条闭合曲线的环绕程度。
        """
        T_a, T_b = curve_a.shape[0], curve_b.shape[0]
        if T_a < 3 or T_b < 3:
            return 0.0

        centroid_b = curve_b.mean(axis=0)
        centered_a = curve_a - centroid_b
        w_a_around_b = self._winding_number_2d(centered_a)

        centroid_a = curve_a.mean(axis=0)
        centered_b = curve_b - centroid_a
        w_b_around_a = self._winding_number_2d(centered_b)

        raw = (w_a_around_b + w_b_around_a) / 2.0

        separation = self._normalized_separation(curve_a, curve_b)
        adjusted = raw * (1.0 - min(separation, 0.99))

        return float(adjusted)

    def _linking_number_nd(
        self, curve_a: np.ndarray, curve_b: np.ndarray
    ) -> float:
        """
        高维互缠绕度近似。

        使用基于体积的方法：
        1. 计算两条曲线的凸包
        2. 计算一个曲线的点落在另一个曲线凸包内的比例
        3. 结合PCA投影后的环绕数取综合
        """
        from sklearn.decomposition import PCA

        T_a, D_a = curve_a.shape
        T_b, D_b = curve_b.shape
        D = min(D_a, D_b)

        if D < 2 or T_a < 4 or T_b < 4:
            return 0.0

        combined = np.vstack([curve_a, curve_b])
        pca = PCA(n_components=min(3, D))
        proj_combined = pca.fit_transform(combined)
        proj_a = proj_combined[:T_a]
        proj_b = proj_combined[T_a:]

        values = []
        if proj_a.shape[1] >= 2:
            values.append(self._linking_number_2d(proj_a[:, :2], proj_b[:, :2]))

        try:
            hull_a = ConvexHull(proj_a)
            hull_b = ConvexHull(proj_b)

            in_hull_b = self._points_in_hull(proj_a, hull_b)
            in_hull_a = self._points_in_hull(proj_b, hull_a)

            overlap_ratio = (
                np.sum(in_hull_b) / T_a + np.sum(in_hull_a) / T_b
            ) / 2.0
            values.append(float(overlap_ratio))
        except Exception:
            pass

        values.append(1.0 - self._normalized_separation(curve_a, curve_b))

        return float(np.mean(values)) if values else 0.0

    def _points_in_hull(
        self, points: np.ndarray, hull: ConvexHull
    ) -> np.ndarray:
        """判断点是否在凸包内。"""
        equations = hull.equations
        A = equations[:, :-1]
        b = equations[:, -1]
        return np.all(A @ points.T + b[:, None] <= 1e-9, axis=0)

    def _normalized_separation(
        self, curve_a: np.ndarray, curve_b: np.ndarray
    ) -> float:
        """
        计算两条曲线的归一化分离度。

        返回值在[0, 1]之间，0表示完全重叠，1表示完全分离。
        """
        centroid_a = curve_a.mean(axis=0)
        centroid_b = curve_b.mean(axis=0)
        inter_centroid = np.linalg.norm(centroid_a - centroid_b)

        radius_a = np.mean(np.linalg.norm(curve_a - centroid_a, axis=1))
        radius_b = np.mean(np.linalg.norm(curve_b - centroid_b, axis=1))

        denom = radius_a + radius_b + 1e-10
        separation = inter_centroid / denom
        return float(np.clip(separation, 0.0, 1.0))

    def _compute_global_entanglement(
        self,
        winding_numbers: Dict[str, float],
        linking_numbers: Dict[Tuple[str, str], float],
    ) -> float:
        """
        计算全局缠绕指数。

        综合环绕数和互缠绕度的加权平均：
        GE = α * mean(winding) + β * mean(linking)
        """
        alpha = 0.4
        beta = 0.6

        mean_w = float(np.mean(list(winding_numbers.values()))) if winding_numbers else 0.0
        mean_l = float(np.mean(list(linking_numbers.values()))) if linking_numbers else 0.0

        return alpha * mean_w + beta * mean_l

    def get_last_metrics(self) -> Dict:
        """返回上一次计算的度量结果。"""
        return self._last_metrics

    def plot_topology(
        self,
        embeddings: Dict[str, np.ndarray],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 8),
    ) -> None:
        """
        可视化拓扑结构（需要matplotlib）。
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed, cannot plot")
            return

        fig, ax = plt.subplots(figsize=figsize)
        colors = plt.cm.tab10(np.linspace(0, 1, len(embeddings)))

        for idx, (name, emb) in enumerate(embeddings.items()):
            if emb.shape[1] >= 2:
                ax.plot(
                    emb[:, 0], emb[:, 1],
                    '-o', markersize=3, linewidth=1,
                    label=name, color=colors[idx], alpha=0.7
                )
                ax.scatter(emb[0, 0], emb[0, 1], marker='s', s=100,
                           color=colors[idx], edgecolors='black',
                           label=f'{name}_start', zorder=5)
                ax.scatter(emb[-1, 0], emb[-1, 1], marker='*', s=150,
                           color=colors[idx], edgecolors='black',
                           label=f'{name}_end', zorder=5)

        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.set_title('Parameter Manifold Trajectories (Low-D Projection)')
        ax.legend(loc='best', fontsize='small')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            plt.close()
        else:
            plt.show()
