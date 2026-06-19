from __future__ import annotations

from typing import Tuple, Optional, Dict, List
import numpy as np
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.linalg import orthogonal_procrustes


class IsometricMapper:
    """
    保距映射模块。

    确保脱耦操作后参数空间的局部和全局距离结构被保持，
    避免损失景观（loss landscape）被过度扭曲。

    核心方法：
    1. 经典MDS (Classical Multidimensional Scaling)
    2. Procrustes对齐
    3. 距离保持验证（目标误差 < 3%）
    """

    def __init__(
        self,
        max_distortion: float = 0.03,
        n_iterations: int = 100,
        regularization: float = 1e-6,
    ) -> None:
        self.max_distortion = max_distortion
        self.n_iterations = n_iterations
        self.regularization = regularization
        self._transform_matrix: Optional[np.ndarray] = None
        self._translation: Optional[np.ndarray] = None
        self._last_distortion: float = -1.0

    def fit_preserving_map(
        self,
        original_params: np.ndarray,
        target_coords: np.ndarray,
        original_geodesic: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        学习从目标坐标到新参数空间的保距映射。

        该映射确保：
        - 新参数空间的欧氏距离与原空间测地线距离近似
        - 最大相对距离误差 < self.max_distortion (默认3%)

        Args:
            original_params: 原始参数矩阵 (N, D_original)
            target_coords: 目标坐标（庞加莱截面坐标）(N, D_target)
            original_geodesic: 原始空间的测地线距离矩阵 (N, N)，如为None则用欧氏距离

        Returns:
            mapped_params: 映射后的新参数 (N, D_new)
            distortion: 距离保持误差（平均相对误差）
        """
        N_orig, D_orig = original_params.shape
        N_tgt, D_tgt = target_coords.shape

        if N_orig != N_tgt:
            raise ValueError(
                f"Sample count mismatch: {N_orig} vs {N_tgt}"
            )

        N = N_orig

        if original_geodesic is None:
            original_geodesic = squareform(pdist(original_params, metric="euclidean"))
        else:
            if original_geodesic.shape != (N, N):
                raise ValueError(
                    f"Geodesic matrix shape {original_geodesic.shape} != ({N}, {N})"
                )

        original_geodesic = self._safe_distance_matrix(original_geodesic)

        D_new = max(D_orig, D_tgt)
        mapped = self._stress_minimization_mds(
            target_coords, original_geodesic, D_new
        )

        mapped_aligned, R, t = self._procrustes_align(mapped, original_params)

        self._transform_matrix = R
        self._translation = t

        distortion = self._compute_distortion(
            original_geodesic, mapped_aligned
        )
        self._last_distortion = distortion

        if distortion > self.max_distortion:
            mapped_aligned = self._iterative_refinement(
                mapped_aligned, original_geodesic, original_params
            )
            distortion = self._compute_distortion(
                original_geodesic, mapped_aligned
            )
            self._last_distortion = distortion

        return mapped_aligned, distortion

    def transform(
        self,
        params: np.ndarray,
    ) -> np.ndarray:
        """
        对新参数点应用已学习的保距映射。
        """
        if self._transform_matrix is None:
            raise RuntimeError("Must call fit_preserving_map first")

        if params.ndim == 1:
            params = params.reshape(1, -1)

        return params @ self._transform_matrix.T + self._translation

    def inverse_transform(
        self,
        mapped_params: np.ndarray,
    ) -> np.ndarray:
        """
        保距映射的逆变换（近似，使用正交矩阵的转置）。
        """
        if self._transform_matrix is None:
            raise RuntimeError("Must call fit_preserving_map first")

        if mapped_params.ndim == 1:
            mapped_params = mapped_params.reshape(1, -1)

        R_inv = self._transform_matrix.T
        return (mapped_params - self._translation) @ R_inv.T

    def _stress_minimization_mds(
        self,
        init_coords: np.ndarray,
        target_distances: np.ndarray,
        n_components: int,
    ) -> np.ndarray:
        """
        使用应力最小化的MDS方法，从目标距离矩阵反求坐标。

        这是SMACOF (Scaling by MAjorizing a COmplicated Function) 算法的简化版。
        """
        N = target_distances.shape[0]

        D2 = target_distances ** 2
        J = np.eye(N) - np.ones((N, N)) / N
        B = -0.5 * J @ D2 @ J

        eigvals, eigvecs = np.linalg.eigh(B)
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]
        eigvals_clipped = np.maximum(eigvals, 0)

        n_components = min(n_components, N - 1)
        L = np.diag(np.sqrt(eigvals_clipped[:n_components]))
        V = eigvecs[:, :n_components]
        X_mds = V @ L

        if init_coords.shape[1] <= n_components:
            X_init = np.zeros((N, n_components))
            X_init[:, :init_coords.shape[1]] = init_coords
            X_init_aligned, _, _ = self._procrustes_align(X_init, X_mds)
            X = 0.5 * X_mds + 0.5 * X_init_aligned
        else:
            X = X_mds

        X = self._smacof_iterations(X, target_distances)
        return X

    def _smacof_iterations(
        self,
        X: np.ndarray,
        target_distances: np.ndarray,
    ) -> np.ndarray:
        """SMACOF迭代优化应力函数。"""
        N = target_distances.shape[0]
        eps = 1e-12

        for _ in range(self.n_iterations):
            current_dist = squareform(pdist(X, metric="euclidean"))
            current_dist = np.maximum(current_dist, eps)

            ratio = target_distances / current_dist
            np.fill_diagonal(ratio, 0)

            B = -ratio
            B_sum = B.sum(axis=1)
            np.fill_diagonal(B, -B_sum)

            X_new = (B @ X) / N

            if np.allclose(X, X_new, atol=1e-8):
                break
            X = X_new

        return X

    def _procrustes_align(
        self,
        source: np.ndarray,
        target: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Procrustes分析：寻找最优正交变换R和平移t，使||source @ R + t - target||最小。

        Returns:
            aligned: 对齐后的source
            R: 正交变换矩阵
            t: 平移向量
        """
        N, D_s = source.shape
        _, D_t = target.shape

        D = min(D_s, D_t)
        source_sub = source[:, :D]
        target_sub = target[:, :D]

        source_mean = source_sub.mean(axis=0)
        target_mean = target_sub.mean(axis=0)

        source_centered = source_sub - source_mean
        target_centered = target_sub - target_mean

        R, _ = orthogonal_procrustes(source_centered, target_centered)

        t = target_mean - source_mean @ R

        aligned = source_centered @ R + target_mean

        if D_s > D:
            result = np.zeros((N, D_s))
            result[:, :D] = aligned
            result[:, D:] = source[:, D:]
        elif D_t > D:
            result = np.zeros((N, D_t))
            result[:, :D] = aligned
        else:
            result = aligned

        return result, R, t

    def _iterative_refinement(
        self,
        mapped: np.ndarray,
        target_geodesic: np.ndarray,
        original_params: np.ndarray,
    ) -> np.ndarray:
        """
        当距离失真超过阈值时的迭代微调。

        使用结合原始参数信息的梯度下降式微调。
        """
        N = mapped.shape[0]
        learning_rate = 0.01
        best_mapped = mapped.copy()
        best_distortion = self._compute_distortion(target_geodesic, mapped)

        current = mapped.copy()

        for iteration in range(200):
            current_dist = squareform(pdist(current, metric="euclidean"))
            current_dist_safe = np.maximum(current_dist, 1e-10)

            grad = np.zeros_like(current)
            for i in range(N):
                diffs = current[i] - current
                dists = current_dist_safe[i]
                stress_grad = (current_dist[i] - target_geodesic[i]) / dists
                grad[i] = 4.0 * np.sum(
                    stress_grad[:, None] * diffs, axis=0
                ) / max(N * N, 1)

            orig_grad = current - original_params[:, :current.shape[1]]

            total_grad = 0.7 * grad + 0.3 * orig_grad
            current = current - learning_rate * total_grad

            distortion = self._compute_distortion(target_geodesic, current)
            if distortion < best_distortion:
                best_distortion = distortion
                best_mapped = current.copy()

            if best_distortion <= self.max_distortion:
                break

            learning_rate *= 0.995

        return best_mapped

    def _compute_distortion(
        self,
        reference_distances: np.ndarray,
        coordinates: np.ndarray,
    ) -> float:
        """
        计算距离保持失真度（平均相对误差）。

        Distortion = mean(|d_new(i,j) - d_ref(i,j)| / d_ref(i,j))
        对于d_ref为0的对，使用绝对误差。
        """
        N = reference_distances.shape[0]
        if N < 2:
            return 0.0

        current_dist = squareform(pdist(coordinates, metric="euclidean"))

        iu = np.triu_indices(N, k=1)
        ref_flat = reference_distances[iu]
        cur_flat = current_dist[iu]

        non_zero = ref_flat > 1e-10
        if non_zero.sum() > 0:
            rel_error = np.abs(cur_flat[non_zero] - ref_flat[non_zero]) / ref_flat[non_zero]
            mean_rel = float(np.mean(rel_error))
        else:
            mean_rel = 0.0

        zero_mask = ~non_zero
        if zero_mask.sum() > 0:
            abs_error = np.abs(cur_flat[zero_mask] - ref_flat[zero_mask])
            mean_abs = float(np.mean(abs_error))
            total_mean = (mean_rel * non_zero.sum() + mean_abs * zero_mask.sum()) / len(ref_flat)
        else:
            total_mean = mean_rel

        return total_mean

    def _safe_distance_matrix(self, D: np.ndarray) -> np.ndarray:
        """确保距离矩阵对称且对角线为零。"""
        D = (D + D.T) / 2.0
        np.fill_diagonal(D, 0)
        D = np.maximum(D, 0)
        return D

    def get_last_distortion(self) -> float:
        """返回上一次映射的距离失真度。"""
        return self._last_distortion

    def verify_distortion(self) -> bool:
        """验证失真度是否在允许范围内。"""
        return self._last_distortion >= 0 and self._last_distortion <= self.max_distortion
