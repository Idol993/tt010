from __future__ import annotations

from typing import Optional, Tuple, List, Dict, Any
import numpy as np
from sklearn.manifold import TSNE
from scipy.sparse.csgraph import shortest_path


class DimensionalityReducer:
    """
    高维参数空间降维投影器，支持t-SNE和UMAP算法。

    该模块负责将神经网络各模块的参数轨迹（高维向量序列）
    投影到2D/3D低维空间，以支持后续拓扑分析。
    """

    VALID_METHODS = {"tsne", "umap"}

    def __init__(
        self,
        method: str = "umap",
        n_components: int = 2,
        random_state: int = 42,
        perplexity: float = 30.0,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
    ) -> None:
        if method not in self.VALID_METHODS:
            raise ValueError(f"method must be one of {self.VALID_METHODS}, got {method}")
        if n_components < 2:
            raise ValueError(f"n_components must be >= 2, got {n_components}")

        self.method = method
        self.n_components = n_components
        self.random_state = random_state
        self.perplexity = perplexity
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self._fitted = False
        self._embeddings: Dict[str, np.ndarray] = {}
        self._last_geodesic_distances: Optional[np.ndarray] = None

    def fit_transform(
        self,
        module_params: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        对多个模块的参数轨迹进行联合降维投影。

        支持不同模块具有不同的参数维度：
        - 如果所有模块维度相同，直接联合投影
        - 如果维度不同，先通过随机傅里叶特征/模块身份嵌入映射到统一空间

        Args:
            module_params: 字典，键为模块名称，值为形状 (T, D) 的参数轨迹数组，
                          其中T为时间步数，D为参数维度。

        Returns:
            字典，键为模块名称，值为形状 (T, n_components) 的低维嵌入。
        """
        names: List[str] = []
        all_points: List[np.ndarray] = []
        module_lengths: Dict[str, int] = {}
        module_dims: Dict[str, int] = {}

        for name, params in module_params.items():
            if params.ndim == 1:
                params = params.reshape(1, -1)
            T = params.shape[0]
            names.extend([name] * T)
            all_points.append(params)
            module_lengths[name] = T
            module_dims[name] = params.shape[1]

        if not all_points:
            raise ValueError("No module parameters provided")

        unique_dims = set(module_dims.values())

        if len(unique_dims) == 1:
            combined = np.vstack(all_points)
        else:
            combined = self._heterogeneous_to_unified(
                module_params, module_lengths, module_dims
            )

        self._last_geodesic_distances = self._compute_pairwise_geodesic(combined)
        low_dim = self._project(combined)

        embeddings: Dict[str, np.ndarray] = {}
        idx = 0
        for name in module_params.keys():
            T = module_lengths[name]
            embeddings[name] = low_dim[idx:idx + T]
            idx += T

        self._embeddings = embeddings
        self._fitted = True
        return embeddings

    def _heterogeneous_to_unified(
        self,
        module_params: Dict[str, np.ndarray],
        module_lengths: Dict[str, int],
        module_dims: Dict[str, int],
    ) -> np.ndarray:
        """
        将不同维度的模块参数映射到统一的特征空间。

        方法：
        1. 对每个模块的参数轨迹进行z-score归一化
        2. 用随机投影将每个模块映射到统一的中间维度D_unified
        3. 添加模块身份的独热编码嵌入，使不同模块在空间中可区分
        4. 添加每个点在轨迹内的相对位置特征（t/T），保留时序信息
        """
        from sklearn.decomposition import PCA

        n_modules = len(module_dims)
        max_dim = max(module_dims.values())
        D_unified = min(max(64, max_dim), 256)

        module_id_emb_dim = max(4, n_modules)
        rng = np.random.RandomState(self.random_state)
        module_embeddings = rng.randn(n_modules, module_id_emb_dim) * 0.5

        name_to_idx = {name: i for i, name in enumerate(module_params.keys())}

        unified_points: List[np.ndarray] = []

        for name, params in module_params.items():
            T = params.shape[0]
            D_mod = params.shape[1]

            mu = params.mean(axis=0)
            sigma = params.std(axis=0) + 1e-8
            normed = (params - mu) / sigma

            proj_matrix = rng.randn(D_mod, D_unified) / np.sqrt(D_mod)
            projected = normed @ proj_matrix

            mod_idx = name_to_idx[name]
            mod_emb = np.tile(module_embeddings[mod_idx], (T, 1))

            t_pos = np.linspace(-1.0, 1.0, T).reshape(-1, 1)

            unified = np.hstack([projected, mod_emb, t_pos])
            unified_points.append(unified)

        return np.vstack(unified_points)

    def transform_new(
        self,
        module_params: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        对新参数点进行投影（基于之前的拟合）。
        注意：t-SNE不支持真正的out-of-sample扩展，这里使用最近邻插值近似。
        """
        if not self._fitted:
            raise RuntimeError("Must call fit_transform first")

        from sklearn.neighbors import KNeighborsRegressor

        ref_points = []
        ref_embeddings = []
        for name, emb in self._embeddings.items():
            ref_embeddings.append(emb)
        ref_embeddings = np.vstack(ref_embeddings)

        combined_old = []
        for name, params in module_params.items():
            if name in self._embeddings:
                combined_old.append(params)

        if not combined_old:
            raise ValueError("No reference data available for transform")

        ref_points = np.vstack(combined_old)

        result: Dict[str, np.ndarray] = {}
        for name, params in module_params.items():
            if params.ndim == 1:
                params = params.reshape(1, -1)
            knn = KNeighborsRegressor(n_neighbors=min(5, len(ref_points)))
            knn.fit(ref_points, ref_embeddings)
            result[name] = knn.predict(params)

        return result

    def get_last_geodesic_distances(self) -> Optional[np.ndarray]:
        """返回上一次投影时计算的成对测地线距离矩阵。"""
        return self._last_geodesic_distances

    def _project(self, X: np.ndarray) -> np.ndarray:
        """执行实际的降维投影。"""
        if self.method == "tsne":
            return self._tsne_project(X)
        elif self.method == "umap":
            return self._umap_project(X)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _tsne_project(self, X: np.ndarray) -> np.ndarray:
        """t-SNE投影。"""
        n_samples = X.shape[0]
        actual_perplexity = min(self.perplexity, max(1, (n_samples - 1) // 3))

        tsne = TSNE(
            n_components=self.n_components,
            perplexity=actual_perplexity,
            random_state=self.random_state,
            init="pca",
            learning_rate="auto",
            max_iter=1000,
            metric="euclidean",
        )
        return tsne.fit_transform(X)

    def _umap_project(self, X: np.ndarray) -> np.ndarray:
        """UMAP投影。"""
        try:
            import umap
        except ImportError:
            import warnings
            warnings.warn("UMAP not installed, falling back to t-SNE")
            return self._tsne_project(X)

        n_samples = X.shape[0]
        actual_n_neighbors = min(self.n_neighbors, max(2, n_samples - 1))

        reducer = umap.UMAP(
            n_components=self.n_components,
            n_neighbors=actual_n_neighbors,
            min_dist=self.min_dist,
            random_state=self.random_state,
            metric="euclidean",
        )
        return reducer.fit_transform(X)

    def _compute_pairwise_geodesic(self, X: np.ndarray) -> np.ndarray:
        """
        计算高维空间中点与点之间的成对测地线距离近似。

        使用k-NN图构建邻接图，然后计算最短路径距离作为测地线距离近似。
        """
        from sklearn.neighbors import NearestNeighbors

        n_samples = X.shape[0]
        n_neighbors = min(10, n_samples - 1)

        if n_samples < 2:
            return np.zeros((n_samples, n_samples))

        nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean")
        nn.fit(X)
        distances, indices = nn.kneighbors(X)

        graph = np.full((n_samples, n_samples), np.inf)
        np.fill_diagonal(graph, 0.0)
        for i in range(n_samples):
            for j_idx, j in enumerate(indices[i]):
                graph[i, j] = distances[i, j_idx]
                graph[j, i] = distances[i, j_idx]

        geodesic = shortest_path(
            graph, method="auto", directed=False, return_predecessors=False
        )

        finite_mask = np.isfinite(geodesic)
        if not finite_mask.all():
            max_finite = geodesic[finite_mask].max() if finite_mask.any() else 1.0
            geodesic[~finite_mask] = max_finite * 2.0

        return geodesic
