"""
Standard NIST Diarization Error Rate (DER) with 0.0 s collar and skip_overlap=False
matching Section 4.2 and Eqs. (33)-(37) of MASDS.
"""
import itertools
import numpy as np


def _optimal_assignment(y_ref: np.ndarray, y_sys: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """
    Find optimal one-to-one mapping between reference tracks (K_ref) and predicted tracks (K_sys)
    maximizing total correctly matched active frames. Uses exact permutation search for small K
    or scipy.optimize.linear_sum_assignment when available.
    """
    k_ref = y_ref.shape[1]
    k_sys = y_sys.shape[1]
    if k_ref == 0 or k_sys == 0:
        return [], 0

    # Overlap matrix: O[i, j] = number of frames where ref i and sys j are both active
    ovl = (y_ref.T @ y_sys).astype(np.int64)  # (k_ref, k_sys)

    if max(k_ref, k_sys) <= 6:
        best_score = -1
        best_pairs: list[tuple[int, int]] = []
        if k_ref <= k_sys:
            for perm in itertools.permutations(range(k_sys), k_ref):
                score = sum(int(ovl[i, perm[i]]) for i in range(k_ref))
                if score > best_score:
                    best_score = score
                    best_pairs = [(i, perm[i]) for i in range(k_ref)]
        else:
            for perm in itertools.permutations(range(k_ref), k_sys):
                score = sum(int(ovl[perm[j], j]) for j in range(k_sys))
                if score > best_score:
                    best_score = score
                    best_pairs = [(perm[j], j) for j in range(k_sys)]
        return best_pairs, best_score

    from scipy.optimize import linear_sum_assignment
    r_ind, c_ind = linear_sum_assignment(-ovl)
    pairs = list(zip(r_ind.tolist(), c_ind.tolist()))
    score = sum(int(ovl[r, c]) for r, c in pairs)
    return pairs, score


def compute_der_components(
    y_ref: np.ndarray,
    y_sys: np.ndarray,
    frame_step_s: float = 0.1,
) -> dict[str, float]:
    """
    Compute FA, MS, SC, T_ref (in seconds), and DER (%) per Eqs. (33)-(37).
    Args:
        y_ref: (T, K_ref) binary array {0, 1}.
        y_sys: (T, K_sys) binary array {0, 1}.
    """
    y_ref = (y_ref > 0.5).astype(np.int32)
    y_sys = (y_sys > 0.5).astype(np.int32)
    assert y_ref.shape[0] == y_sys.shape[0]

    n_ref = y_ref.sum(axis=1)
    n_sys = y_sys.sum(axis=1)

    pairs, _ = _optimal_assignment(y_ref, y_sys)
    n_correct = np.zeros(y_ref.shape[0], dtype=np.int32)
    for r_idx, s_idx in pairs:
        n_correct += (y_ref[:, r_idx] & y_sys[:, s_idx])

    fa_frames = int(np.maximum(0, n_sys - n_ref).sum())
    ms_frames = int(np.maximum(0, n_ref - n_sys).sum())
    sc_frames = int((np.minimum(n_ref, n_sys) - n_correct).sum())
    t_ref_frames = int(n_ref.sum())

    fa = fa_frames * frame_step_s
    ms = ms_frames * frame_step_s
    sc = sc_frames * frame_step_s
    t_ref = t_ref_frames * frame_step_s
    der = ((fa + ms + sc) / t_ref * 100.0) if t_ref > 0 else 0.0

    return {
        "FA_s": fa,
        "MS_s": ms,
        "SC_s": sc,
        "T_ref_s": t_ref,
        "FA_pct": (fa / t_ref * 100.0) if t_ref > 0 else 0.0,
        "MS_pct": (ms / t_ref * 100.0) if t_ref > 0 else 0.0,
        "SC_pct": (sc / t_ref * 100.0) if t_ref > 0 else 0.0,
        "DER_pct": der,
    }
