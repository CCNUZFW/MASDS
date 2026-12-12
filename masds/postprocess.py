"""
Deterministic inference post-processing (Section 3.6), turn construction & interaction
indicators (Section 3.1, Definitions 1-4), and event-level matching (Section 4.5.3).
"""
from collections import Counter
from dataclasses import dataclass
import numpy as np


@dataclass
class Segment:
    speaker: str
    role: str
    t_start: float
    t_end: float

    @property
    def duration(self) -> float:
        return round(self.t_end - self.t_start, 3)


def postprocess_posteriors(
    y_spk: np.ndarray,
    frame_step_s: float = 0.1,
    theta_act: float = 0.5,
    tau_gap_s: float = 0.2,
    tau_min_s: float = 0.1,
    window_offset_s: float = 0.0,
) -> tuple[list[tuple[int, float, float]], int]:
    """
    Three-step deterministic post-processing (Section 3.6):
    1. Independent binarization at theta_act = 0.5 (auxiliary readouts discarded).
    2. Intra-speaker gap smoothing <= tau_gap_s = 0.2 s (2 frames).
    3. Minimum-duration eligibility >= tau_min_s = 0.1 s (1 frame).
    Returns (list of (slot_idx, t_start, t_end), estimated_K_hat).
    """
    T, K_max = y_spk.shape
    max_gap_frames = int(round(tau_gap_s / frame_step_s))
    min_frames = max(1, int(round(tau_min_s / frame_step_s)))
    segments: list[tuple[int, float, float]] = []
    active_slots = set()

    for k in range(K_max):
        act = (y_spk[:, k] >= theta_act).astype(np.int32).copy()
        # Step 2: bridge intra-speaker silence gaps <= 2 frames
        i = 0
        while i < T:
            if act[i] == 0:
                j = i
                while j < T and act[j] == 0:
                    j += 1
                if i > 0 and j < T and (j - i) <= max_gap_frames:
                    act[i:j] = 1
                i = j
            else:
                i += 1
        # Step 3: extract segments >= tau_min
        i = 0
        while i < T:
            if act[i] == 1:
                j = i
                while j < T and act[j] == 1:
                    j += 1
                if (j - i) >= min_frames:
                    t0 = round(window_offset_s + i * frame_step_s, 3)
                    t1 = round(window_offset_s + j * frame_step_s, 3)
                    segments.append((k, t0, t1))
                    active_slots.add(k)
                i = j
            else:
                i += 1
    return segments, len(active_slots)


def build_turn_sequence(raw_segments: list[Segment]) -> list[Segment]:
    """
    Deterministic turn construction (Section 3.1, Definition 1):
    (1) Overlapping S segments (t_start_b < t_end_a) merged by interval union into one
        collective S turn retaining the longest constituent student ID.
    (2) Cross-role overlaps (T/S) retained without splitting enclosing turns.
    (3) Sorted by (t_start, t_end) ascending, placing T before S on exact 100-ms ties.
    """
    t_segs = [s for s in raw_segments if s.role == "T"]
    s_segs = sorted([s for s in raw_segments if s.role == "S"], key=lambda x: (x.t_start, x.t_end))

    merged_s: list[Segment] = []
    for seg in s_segs:
        if not merged_s or seg.t_start >= merged_s[-1].t_end:
            merged_s.append(Segment(seg.speaker, "S", seg.t_start, seg.t_end))
        else:
            # Interval union; keep longest constituent student ID
            prev = merged_s[-1]
            best_id = prev.speaker if prev.duration >= seg.duration else seg.speaker
            merged_s[-1] = Segment(best_id, "S", prev.t_start, max(prev.t_end, seg.t_end))

    all_turns = t_segs + merged_s
    all_turns.sort(key=lambda x: (round(x.t_start, 3), round(x.t_end, 3), 0 if x.role == "T" else 1))
    return all_turns


def compute_interaction_metrics(turns: list[Segment], tau_adj: float = 5.0) -> dict:
    """
    Compute Definitions 2-4 and Eq. (3) using running end time t^run_{i,r-1}.
    """
    R = len(turns)
    if R == 0:
        return {"q": 0, "c": 0, "p": 0.0, "e": 0, "P": 0.0, "a": [], "c_stu": {}, "e_stu": {}}

    a = [0] * (R + 2)  # 1-indexed with boundary values a_1 = a_{R+1} = 0
    t_run = turns[0].t_end
    same_role = brief_pause = overlap = broken_long = 0
    for r in range(2, R + 1):
        prev_t, cur_t = turns[r - 2], turns[r - 1]
        gap = round(cur_t.t_start - t_run, 3)
        if prev_t.role == cur_t.role:
            same_role += 1
        else:
            if gap <= tau_adj:
                a[r] = 1
                if gap < 0:
                    overlap += 1
                else:
                    brief_pause += 1
            else:
                broken_long += 1
        t_run = max(t_run, cur_t.t_end)

    c = sum(a[2 : R + 1])
    e = sum(1 for r in range(1, R + 1) if turns[r - 1].role == "S" and (a[r] == 1 or a[r + 1] == 1))
    c_stu, e_stu = Counter(), Counter()
    for r in range(1, R + 1):
        if turns[r - 1].role == "S":
            sid = turns[r - 1].speaker
            c_stu[sid] += a[r] + a[r + 1]
            if a[r] == 1 or a[r + 1] == 1:
                e_stu[sid] += 1

    return {
        "q": R,
        "c": c,
        "p": c / R,
        "e": e,
        "P": e / R,
        "a": a,
        "same_role": same_role,
        "brief_pause": brief_pause,
        "overlap": overlap,
        "broken_long": broken_long,
        "c_stu": dict(c_stu),
        "e_stu": dict(e_stu),
    }


def match_events(ref_turns: list[Segment], pred_turns: list[Segment], tau_adj: float = 5.0) -> dict:
    """
    Event-level turn, transition, and episode matching (Section 4.5.3):
    - Turn match: same role and (IoU >= 0.5, or overlap >= 0.2 s for <= 1.0 s ref turns).
    - Transition match: both endpoints matched 1-to-1, same direction, Delta g <= 5.0 s.
    - Episode match: student turn matched with >= 1 matched teacher adjacency.
    """
    pairs = []
    for i, rt in enumerate(ref_turns):
        for j, pt in enumerate(pred_turns):
            if rt.role != pt.role:
                continue
            ovl = max(0.0, min(rt.t_end, pt.t_end) - max(rt.t_start, pt.t_start))
            if ovl <= 0.0:
                continue
            union = max(rt.t_end, pt.t_end) - min(rt.t_start, pt.t_start)
            iou = ovl / union if union > 0 else 0.0
            ok = (iou >= 0.5) or (rt.duration <= 1.0 and ovl >= 0.2)
            if ok:
                pairs.append((iou, ovl, i, j))
    pairs.sort(reverse=True)
    ref_to_pred, used_p = {}, set()
    for _, _, i, j in pairs:
        if i not in ref_to_pred and j not in used_p:
            ref_to_pred[i] = j
            used_p.add(j)

    ref_m = compute_interaction_metrics(ref_turns, tau_adj)
    pred_m = compute_interaction_metrics(pred_turns, tau_adj)

    pred_trans = {
        (r - 2, r - 1, pred_turns[r - 2].role, pred_turns[r - 1].role)
        for r in range(2, len(pred_turns) + 1)
        if pred_m["a"][r] == 1
    }
    matched_trans = 0
    matched_ref_adj = set()
    for r in range(2, len(ref_turns) + 1):
        if ref_m["a"][r] == 1:
            u, v = r - 2, r - 1
            if u in ref_to_pred and v in ref_to_pred:
                key = (ref_to_pred[u], ref_to_pred[v], ref_turns[u].role, ref_turns[v].role)
                if key in pred_trans:
                    matched_trans += 1
                    matched_ref_adj.add(r)

    matched_ep = 0
    for r in range(1, len(ref_turns) + 1):
        if ref_turns[r - 1].role == "S" and (ref_m["a"][r] == 1 or ref_m["a"][r + 1] == 1):
            if (r - 1) in ref_to_pred and (r in matched_ref_adj or (r + 1) in matched_ref_adj):
                matched_ep += 1

    return {
        "tp_turns": len(ref_to_pred),
        "ref_turns": len(ref_turns),
        "pred_turns": len(pred_turns),
        "tp_trans": matched_trans,
        "ref_trans": ref_m["c"],
        "pred_trans": pred_m["c"],
        "tp_episodes": matched_ep,
        "ref_episodes": ref_m["e"],
        "pred_episodes": pred_m["e"],
    }
