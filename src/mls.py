import numpy as np


def _prepare_mls(p, q, v, alpha):
    """返回精确命中的目标点，或供局部拟合使用的中心化数据。"""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    alpha = float(alpha)

    if p.ndim != 2 or p.shape[1] != 2 or len(p) == 0 or q.shape != p.shape:
        raise ValueError('p and q must have the same nonempty shape (N, 2).')
    if v.shape != (2,):
        raise ValueError('v must have shape (2,).')
    if not (np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(v).all()):
        raise ValueError('All coordinates must be finite.')
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('alpha must be finite and positive.')

    # 第 2 节的插值条件 f(p_i) = q_i。命中控制点时直接取对应的 q_i。
    matched_targets = q[np.all(p == v, axis=1)]
    if len(matched_targets):
        if not np.all(matched_targets == matched_targets[0]):
            raise ValueError('The queried control point has conflicting targets.')
        return matched_targets[0], None

    # 式 (1) 使用距离权重 w_i = 1 / ||p_i - v||^(2*alpha)。
    offset = p - v
    distances = np.hypot(offset[:, 0], offset[:, 1])
    weights = _distance_weights(distances, alpha)

    # 式 (3) 中的 p* 和 q*，用同一组权重分别求源点和目标点的质心。
    p_star = weights @ p
    q_star = weights @ q

    # 式 (4) 的中心化坐标 p_hat_i = p_i - p*、q_hat_i = q_i - q*。
    p_hat = p - p_star
    q_hat = q - q_star

    return None, (weights, p_hat, q_hat, v - p_star, q_star)


def _distance_weights(distances, alpha):
    # 先用最近距离缩放，再归一化。最后一维为控制点，支持批量顶点。
    weights = (distances.min(axis=-1, keepdims=True) / distances) ** (2 * alpha)
    return weights / weights.sum(axis=-1, keepdims=True)


def MLS(p, q, v, alpha):
    """返回查询点 v 的仿射 MLS 正向坐标，形状为 (2,)。

    p 和 q 的形状为 (N, 2)，v 的形状为 (2,)。
    坐标按 [x, y] 排列，alpha 是正的距离权重指数。
    """
    matched_target, terms = _prepare_mls(p, q, v, alpha)
    if matched_target is not None:
        return matched_target
    weights, p_hat, q_hat, v_hat, q_star = terms

    # 第 2.1 节的 S = sum(w_i p_hat_i^T p_hat_i)、C = sum(w_i p_hat_i^T q_hat_i)。
    # weights[:, None] 给每行乘对应权重，左乘 p_hat.T 后累加每组外积。
    S = p_hat.T @ (weights[:, None] * p_hat)
    C = p_hat.T @ (weights[:, None] * q_hat)
    if np.linalg.matrix_rank(S) < 2:
        raise ValueError('Affine MLS requires at least three non-collinear source points.')

    # 第 2.1 节的 M = S⁻¹ C，通过解 S @ M = C 得到 M。
    M = np.linalg.solve(S, C)

    # 式 (5) 把 x = v 代入式 (3)，得到 f_a(v) = (v - p*) M + q*。
    return v_hat @ M + q_star


def _similarity_coefficients(weights, p_hat, v_hat):
    # 式 (7) 的负垂直向量。若 u = (x, y)，则 -u_perp = (y, -x)。
    negative_p_perp = np.stack((p_hat[..., 1], -p_hat[..., 0]), axis=-1)
    negative_v_perp = np.stack((v_hat[..., 1], -v_hat[..., 0]), axis=-1)
    p_basis = np.stack((p_hat, negative_p_perp), axis=-2)
    v_basis = np.stack((v_hat, negative_v_perp), axis=-1)[..., None, :, :]
    return weights[..., None, None] * (p_basis @ v_basis)


def _weighted_similarity_offset(weights, p_hat, q_hat, v_hat):
    """计算相似和刚性 MLS 共用的向量 sum(q_hat_i @ A_i)。"""
    A_i = _similarity_coefficients(weights, p_hat, v_hat)
    # 每个 q_hat_i 是行向量，右乘对应的 2×2 矩阵 A_i。
    contributions = q_hat[:, None, :] @ A_i
    return contributions.sum(axis=0)[0]


def MLS_SIMI(p, q, v, alpha):
    """返回查询点 v 的相似 MLS 正向坐标，形状为 (2,)。

    p、q、v 和 alpha 的含义及形状与 MLS 一致。
    """
    matched_target, terms = _prepare_mls(p, q, v, alpha)
    if matched_target is not None:
        return matched_target
    weights, p_hat, q_hat, v_hat, q_star = terms

    # 第 2.2 节式 (6) 的分母 μ_s = sum(w_i ||p_hat_i||²)。
    mu_s = weights @ np.sum(p_hat**2, axis=1)
    effective_points = p_hat[weights > 0]
    if (
        not np.isfinite(mu_s)
        or mu_s <= 0
        or np.all(effective_points == effective_points[0])
    ):
        raise ValueError('Similarity MLS requires at least two distinct source points.')

    offset = _weighted_similarity_offset(weights, p_hat, q_hat, v_hat)
    return offset / mu_s + q_star


def MLS_RIG(p, q, v, alpha):
    """返回查询点 v 的刚性 MLS 正向坐标，形状为 (2,)。"""
    matched_target, terms = _prepare_mls(p, q, v, alpha)
    if matched_target is not None:
        return matched_target
    weights, p_hat, q_hat, v_hat, q_star = terms

    # v = p* 时，质心相对位移为零，式 (8) 直接取 q*。
    if not np.any(v_hat):
        return q_star

    # 第 2.3 节的两个加权内积，p_hat_perp = (-p_hat_y, p_hat_x)。
    weighted_p = weights[:, None] * p_hat
    weighted_p_perp = np.column_stack((-weighted_p[:, 1], weighted_p[:, 0]))
    dot_terms = weighted_p * q_hat
    perp_terms = weighted_p_perp * q_hat
    mu_r = np.hypot(dot_terms.sum(), perp_terms.sum())

    # 共点或内积相消至舍入误差的量级时，控制点无法确定旋转方向。
    active = weights > 0
    source = p_hat[active]
    target = q_hat[active]
    term_scale = np.abs(dot_terms).sum() + np.abs(perp_terms).sum()
    roundoff = np.finfo(np.float64).eps * len(weights) * term_scale
    if (
        not np.isfinite(mu_r)
        or mu_r <= roundoff
        or np.all(source == source[0])
        or np.all(target == target[0])
    ):
        raise ValueError('Rigid MLS requires control points that determine a rotation.')

    # 式 (8) 中 ||v - p*|| / ||f_tilde_r(v)|| = 1 / mu_r。
    f_tilde_r = _weighted_similarity_offset(weights, p_hat, q_hat, v_hat)
    return f_tilde_r / mu_r + q_star


class _PreparedRigidDrag:
    """刚性 MLS 的专用缓存，源控制点的最后一项可移动，其余均固定。"""

    def __init__(self, grid, source, alpha):
        self._grid = grid
        self._source = np.asarray(source, dtype=np.float64)
        self._alpha = alpha
        vertices = grid.reshape(-1, 2)
        self._moving = np.all(vertices == self._source[-1], axis=-1)
        fixed = set(map(tuple, self._source[:-1]))
        self._free = np.array([
            i for i, vertex in enumerate(vertices)
            if not self._moving[i] and tuple(vertex) not in fixed
        ], dtype=np.intp)
        count = len(self._free)
        self._centroid = np.empty((count, 2))
        self._moving_weight = np.empty(count)
        self._covariance = np.empty((count, 2))
        self._energy = np.empty(count)

        # 顶点与控制点的成对数组仅在块内使用，不进入缓存。
        block_size = max(1, 65_536 // len(source))
        for start in range(0, count, block_size):
            block = slice(start, start + block_size)
            queries = vertices[self._free[block]]
            offset = self._source - queries[:, None, :]
            weights = _distance_weights(np.hypot(offset[..., 0], offset[..., 1]), alpha)
            centroid = weights @ self._source
            centered = self._source - centroid[:, None, :]
            self._centroid[block] = centroid
            self._moving_weight[block] = weights[:, -1]
            self._covariance[block] = weights[:, -1, None] * centered[:, -1, :]
            self._energy[block] = np.einsum('vn,vni,vni->v', weights, centered, centered)

    def deform(self, point):
        point = np.asarray(point, dtype=np.float64)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError('The moving control must have two finite coordinates.')
        displacement = point - self._source[-1]
        vertices = self._grid.reshape(-1, 2)
        result = vertices.astype(np.float64, copy=True)
        result[self._moving] = point

        # 只有一个目标点移动。q* 随 w_m Δq 平移，旋转的两个内积
        # 则是源方差 E 加上移动点贡献的点积，以及该点贡献的叉积。
        dot = self._energy + self._covariance @ displacement
        cross = self._covariance[:, 0] * displacement[1] - self._covariance[:, 1] * displacement[0]
        norm = np.hypot(dot, cross)
        # 用 Cauchy-Schwarz 估计原公式绝对项和的上界。接近相消时，
        # 对该顶点沿用原求解，保留其退化判定。
        bound = 2 * self._energy + np.sqrt(self._energy) * np.hypot(*displacement)
        roundoff = np.finfo(np.float64).eps * len(self._source) * bound
        stable = np.isfinite(norm) & (norm > roundoff)
        indices = self._free[stable]
        angle_cos = dot[stable] / norm[stable]
        angle_sin = cross[stable] / norm[stable]
        centroid = self._centroid[stable]
        x, y = (vertices[indices] - centroid).T
        rotated = np.column_stack((angle_cos * x - angle_sin * y, angle_sin * x + angle_cos * y))
        result[indices] = rotated + (centroid + self._moving_weight[stable, None] * displacement)
        if not np.all(stable):
            target = self._source.copy()
            target[-1] = point
            indices = self._free[~stable]
            result[indices] = [MLS_RIG(self._source, target, vertices[i], self._alpha) for i in indices]
        return result.reshape(self._grid.shape)


class _PreparedMLS:
    """固定源控制点、查询网格和距离权重指数时可复用的系数。"""

    def __init__(self, grid, p, alpha):
        if p.ndim != 2 or p.shape[1] != 2 or len(p) == 0:
            raise ValueError('p and q must have the same nonempty shape (N, 2).')
        if not (np.isfinite(p).all() and np.isfinite(grid).all()):
            raise ValueError('All coordinates must be finite.')
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('alpha must be finite and positive.')
        self.grid, self.p, self.alpha = grid.copy(), p.copy(), alpha
        vertices = self.grid.reshape(-1, 2)
        offsets = p - vertices[:, None, :]
        hits = np.all(offsets == 0, axis=-1)
        self._hit_vertices = np.flatnonzero(hits.any(axis=1))
        first_hit = hits.argmax(axis=1)
        self._hit_controls = first_hit[self._hit_vertices]
        hit_vertices, hit_controls = np.nonzero(hits)
        additional = hit_controls != first_hit[hit_vertices]
        self._coincident = (first_hit[hit_vertices[additional]], hit_controls[additional])
        self._other_vertices = np.flatnonzero(~hits.any(axis=1))
        offsets = offsets[self._other_vertices]
        distances = np.hypot(offsets[..., 0], offsets[..., 1])
        self._weights = _distance_weights(distances, alpha)
        p_star = self._weights @ p
        self._p_hat = p - p_star[:, None, :]
        self._v_hat = vertices[self._other_vertices] - p_star
        self._weighted_p = self._weights[..., None] * self._p_hat
        self._weighted_perp = np.stack((-self._weighted_p[..., 1], self._weighted_p[..., 0]), axis=-1)
        self._active = self._weights > 0
        self._rows = np.arange(len(self._other_vertices))
        self._first_active = self._active.argmax(axis=1)
        self._distinct_source = self._has_distinct_points(self._p_hat)
        self._affine = None
        self._similarity = None
        self._mu_s = None

    def matches(self, grid, p, alpha):
        return self.alpha == alpha and np.array_equal(self.p, p) and np.array_equal(self.grid, grid)

    def _has_distinct_points(self, points):
        first = points[self._rows, self._first_active]
        return np.any(self._active & np.any(points != first[:, None, :], axis=-1), axis=-1)

    def _affine_offset(self, q_hat):
        if self._affine is None:
            # 式 (5) 先求 (v-p*) S⁻¹，再吸收每个控制点的 w_i p̂_i。
            cov = self._p_hat.swapaxes(-1, -2) @ self._weighted_p
            if np.any(np.linalg.matrix_rank(cov) < 2):
                raise ValueError('Affine MLS requires at least three non-collinear source points.')
            directions = np.linalg.solve(cov.swapaxes(-1, -2), self._v_hat[..., None])
            self._affine = (self._weighted_p @ directions)[..., 0]
        return (self._affine[:, None, :] @ q_hat)[:, 0, :]

    def _similarity_offset(self, q_hat, method):
        if self._similarity is None:
            self._similarity = _similarity_coefficients(self._weights, self._p_hat, self._v_hat)
        offset = np.einsum('vni,vnij->vj', q_hat, self._similarity)
        if method == 'similarity':
            if self._mu_s is None:
                mu_s = np.sum(self._p_hat * self._weighted_p, axis=(1, 2))
                if np.any(~np.isfinite(mu_s) | (mu_s <= 0) | ~self._distinct_source):
                    raise ValueError('Similarity MLS requires at least two distinct source points.')
                self._mu_s = mu_s
            return offset / self._mu_s[:, None]

        # 式 (8) 的旋转归一化依赖目标控制点。质心处的位移恒为零。
        at_centroid = ~np.any(self._v_hat, axis=-1)
        dot = self._weighted_p * q_hat
        cross = self._weighted_perp * q_hat
        mu_r = np.hypot(dot.sum(axis=(1, 2)), cross.sum(axis=(1, 2)))
        term_scale = np.abs(dot).sum(axis=(1, 2)) + np.abs(cross).sum(axis=(1, 2))
        roundoff = np.finfo(np.float64).eps * len(self.p) * term_scale
        invalid = (
            ~np.isfinite(mu_r) | (mu_r <= roundoff)
            | ~self._distinct_source | ~self._has_distinct_points(q_hat)
        )
        if np.any(invalid & ~at_centroid):
            raise ValueError('Rigid MLS requires control points that determine a rotation.')
        return np.divide(offset, mu_r[:, None], out=np.zeros_like(offset), where=~at_centroid[:, None])

    def deform(self, q, method):
        if q.shape != self.p.shape:
            raise ValueError('p and q must have the same nonempty shape (N, 2).')
        if not np.isfinite(q).all():
            raise ValueError('All coordinates must be finite.')
        first, additional = self._coincident
        if not np.array_equal(q[first], q[additional]):
            raise ValueError('The queried control point has conflicting targets.')
        result = np.empty((self.grid.size // 2, 2), dtype=float)
        result[self._hit_vertices] = q[self._hit_controls]
        if len(self._other_vertices):
            q_star = self._weights @ q
            q_hat = q - q_star[:, None, :]
            offset = (
                self._affine_offset(q_hat) if method == 'affine'
                else self._similarity_offset(q_hat, method)
            )
            result[self._other_vertices] = q_star + offset
        return result.reshape(self.grid.shape)
