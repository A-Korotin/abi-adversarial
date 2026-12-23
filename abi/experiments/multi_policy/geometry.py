"""Noise-aware local sensitivity Jacobians and their singular spectra."""
import numpy as np

from abi.simformer.data import X_NAMES
from .design import OLD_NAMES, PHI_NAMES, POLICY_NAMES, P

OLD_COLUMNS = [0, 1, 2, 3, 4, len(X_NAMES)]
NEW_COLUMNS = list(range(len(X_NAMES)))


def whitened_jacobian(data, columns, fraction, ridge=0.1):
    """Estimate dE[x]/d(phi/RADIUS), whitened by regularized baseline noise.

    Per-coordinate SD floor is 5% of the OAT range (and numerical floor).
    A block's standardized covariance gets 10% identity shrinkage by default;
    blocks for different policy observations are assumed independent.
    """
    raw = data[:, :, columns]
    base = raw[0]
    deltas = (raw[2::2] - raw[1::2]) / (2 * fraction)
    mean = deltas.mean(1).T
    se = deltas.std(1, ddof=1).T / np.sqrt(deltas.shape[1])
    spread = np.ptp(raw.reshape(-1, len(columns)), axis=0)
    scale = np.maximum.reduce([base.std(0, ddof=1), 0.05 * spread, np.full(len(columns), 1e-10)])
    standardized = (base - base.mean(0)) / scale
    covariance = standardized.T @ standardized / (len(base) - 1)
    cov = (1 - ridge) * covariance + ridge * np.eye(len(columns))
    eigen, vec = np.linalg.eigh(cov)
    whitening = (vec * (1 / np.sqrt(eigen))) @ vec.T
    normal = whitening @ (mean / scale[:, None])
    return {"raw_jacobian": mean, "derivative_se": se, "whitened": normal,
            "noise_scale": scale, "regularized_covariance": cov}


def spectrum(matrix):
    """SNR-scaled singular spectrum, rank indicators, least-sensitive directions."""
    _, s, vh = np.linalg.svd(matrix, full_matrices=True)
    threshold = 0.05 * s[0] if s.size else 0
    effective = int((s > threshold).sum())
    snr_rank = int((s >= 1).sum())
    stable_rank = float((s**2).sum() / s[0]**2) if s.size and s[0] else 0.
    # A full-column condition number is infinite if any coordinate lies in the null space.
    tol = max(matrix.shape) * np.finfo(float).eps * (s[0] if s.size else 0)
    condition = float(s[0] / s[-1]) if len(s) == matrix.shape[1] and s[-1] > tol else None
    directions = []
    for vector in vh[-3:]:
        largest = np.argsort(abs(vector))[::-1][:4]
        directions.append({PHI_NAMES[i]: float(vector[i]) for i in largest})
    return {"singular_values": s.tolist(), "effective_rank_5pct": effective,
            "snr_rank_ge_1": snr_rank, "stable_rank": stable_rank,
            "condition_number": condition, "least_sensitive_directions": directions}


def angle(matrix, first, second):
    a, b = matrix[:, first], matrix[:, second]
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b / den, -1., 1.)))) if den else None


def analyze(data, fraction):
    if data.shape[0] != len(POLICY_NAMES) or data.shape[1] != 2 * P + 1:
        raise ValueError("Unexpected sensitivity design")
    out = {}
    for label, cols, names in (("old", OLD_COLUMNS, OLD_NAMES), ("new", NEW_COLUMNS, X_NAMES)):
        blocks = [whitened_jacobian(x, cols, fraction) for x in data]
        matrices = [x["whitened"] for x in blocks]
        combined = np.vstack(matrices)
        def describe(m):
            return {**spectrum(m), "arrival_budget_angle": angle(m, 0, 1),
                    "arrival_wait_angle": angle(m, 0, 4)}
        out[label] = {"observations": list(names),
                      "policies": {p: {**describe(b["whitened"]), **{k: v.tolist() for k, v in b.items()}}
                                   for p, b in zip(POLICY_NAMES, blocks)},
                      "combined": {**describe(combined), "whitened": combined.tolist()}}
    return out
