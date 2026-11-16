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
    # 先用最近距离缩放，再归一化。所有权重乘同一个正数，拟合结果相同。
    weights = (distances.min() / distances) ** (2 * alpha)
    weights /= weights.sum()

    # 式 (3) 中的 p* 和 q*，用同一组权重分别求源点和目标点的质心。
    p_star = weights @ p
    q_star = weights @ q

    # 式 (4) 的中心化坐标 p_hat_i = p_i - p*、q_hat_i = q_i - q*。
    p_hat = p - p_star
    q_hat = q - q_star

    return None, (weights, p_hat, q_hat, v - p_star, q_star)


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


def _weighted_similarity_offset(weights, p_hat, q_hat, v_hat):
    """计算相似和刚性 MLS 共用的向量 sum(q_hat_i @ A_i)。"""
    # 式 (7) 的负垂直向量。若 u = (x, y)，则 -u_perp = (y, -x)。
    negative_p_perp = np.column_stack((p_hat[:, 1], -p_hat[:, 0]))
    negative_v_perp = np.array([v_hat[1], -v_hat[0]])
    p_basis = np.stack((p_hat, negative_p_perp), axis=1)
    v_basis = np.stack((v_hat, negative_v_perp))
    A_i = weights[:, None, None] * (p_basis @ v_basis.T)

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


def SIMI_RIG(p, q, v, alpha):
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
