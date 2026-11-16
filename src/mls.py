import numpy as np


def MLS(p, q, v, alpha):
    """返回查询点 v 的仿射 MLS 正向坐标，形状为 (2,)。

    p 和 q 的形状为 (N, 2)，v 的形状为 (2,)。
    坐标按 [x, y] 排列，alpha 是正的距离权重指数。
    """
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

    # 第 2 节的插值条件 f_a(p_i) = q_i。命中控制点时直接取对应的 q_i。
    matched_targets = q[np.all(p == v, axis=1)]
    if len(matched_targets):
        if not np.all(matched_targets == matched_targets[0]):
            raise ValueError('The queried control point has conflicting targets.')
        return matched_targets[0]

    # 式 (1) 使用距离权重 w_i = 1 / ||p_i - v||^(2*alpha)。
    offset = p - v
    distances = np.hypot(offset[:, 0], offset[:, 1])
    # 先用最近距离缩放，再归一化。所有权重乘同一个正数，拟合结果相同。
    weights = (distances.min() / distances) ** (2 * alpha)
    weights /= weights.sum()

    # 式 (3) 中的 p* 和 q*，用同一组权重分别求源点和目标点的质心。
    p_star = weights @ p
    q_star = weights @ q

    # 式 (4) 的中心化坐标 p_hat_i = p_i - p*、q_hat_i = q_i - q*。
    p_hat = p - p_star
    q_hat = q - q_star

    # 第 2.1 节的 S = sum(w_i p_hat_i^T p_hat_i)、C = sum(w_i p_hat_i^T q_hat_i)。
    # weights[:, None] 给每行乘对应权重，左乘 p_hat.T 后累加每组外积。
    S = p_hat.T @ (weights[:, None] * p_hat)
    C = p_hat.T @ (weights[:, None] * q_hat)
    if np.linalg.matrix_rank(S) < 2:
        raise ValueError('Affine MLS requires at least three non-collinear source points.')

    # 第 2.1 节的 M = S⁻¹ C，通过解 S @ M = C 得到 M。
    M = np.linalg.solve(S, C)

    # 式 (5) 把 x = v 代入式 (3)，得到 f_a(v) = (v - p*) M + q*。
    return (v - p_star) @ M + q_star
