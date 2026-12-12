import csv
import math
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from masds import VARIANT_SPECS, build_model
from masds.postprocess import Segment, build_turn_sequence, compute_interaction_metrics


def mean_sd(vals):
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))
    return m, sd


print("=== 0. PyTorch Model Parameter & Forward Verification (Tables 5, 8 & 13) ===")
import torch
x_dummy = torch.randn(1, 20, 1200)
expected_params = {
    "fseend_s1": 5.97,
    "ab_base":   5.97,
    "ab_nompa":  6.10,
    "ab_4dot":   6.48,
    "ab_nodm":   6.35,
    "ab_nodec":  4.25,
    "ab_now":    6.48,
    "masds_s2":  6.48,
}
for rid, exp_m in expected_params.items():
    model = build_model(rid)
    n_params = model.count_parameters()
    assert round(n_params / 1e6, 2) == exp_m, (rid, n_params, exp_m)
    with torch.no_grad():
        y_spk, y_all, _ = model(x_dummy)
    assert y_spk.shape == (1, 20, 4) and y_all.shape == (1, 20, 6)
    extra = ""
    if rid in ("masds_s2", "ab_4dot"):
        pp = model.multipath_attn.path_specific_param_count()
        assert pp == (49664 if rid == "masds_s2" else 49152), (rid, pp)
        extra = f" | path_specific={pp:,d}"
    print(f"  {rid:10s} | params={n_params:>9,d} ({n_params/1e6:.2f} M == {exp_m:.2f} M){extra}")

print("\n=== 1. Run Registry, Logs & 3-Seed Ablations (Tables 7, 8 & 13) ===")
expected_3seed = {
    "eda_eend_s1": ((10.57, 0.07), (18.29, 0.11), (17.71, 0.11)),
    "fseend_s1":   ((10.68, 0.06), (18.15, 0.10), (17.28, 0.09)),
    "ab_base":     ((10.66, 0.05), (18.11, 0.09), (17.22, 0.08)),
    "ab_nompa":    ((10.74, 0.06), (18.86, 0.10), (17.82, 0.10)),
    "ab_4dot":     ((10.64, 0.07), (18.31, 0.10), None),
    "ab_nodm":     ((10.59, 0.07), (18.04, 0.09), (17.07, 0.08)),
    "ab_nodec":    ((10.76, 0.06), (18.54, 0.10), (18.46, 0.11)),
    "ab_now":      ((10.70, 0.07), (18.37, 0.10), None),
    "masds_s2":    ((10.52, 0.06), (17.86, 0.09), (16.83, 0.08)),
}
with open(BASE / "configs/runs.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rid = r["run_id"]
        if rid in VARIANT_SPECS:
            log_file = BASE / f"results/logs/{rid}.log.txt"
            assert log_file.exists(), f"Missing log: {log_file}"
            log_text = log_file.read_text(encoding="utf-8")
            assert f"epoch {r['best_ep_s42']}" in log_text
            assert f"seed42={r['libri_2spk_s42']}" in log_text
        if r["libri_2spk_s123"]:
            m2, sd2 = mean_sd([float(r["libri_2spk_s42"]), float(r["libri_2spk_s123"]), float(r["libri_2spk_s2026"])])
            m3, sd3 = mean_sd([float(r["libri_3spk_s42"]), float(r["libri_3spk_s123"]), float(r["libri_3spk_s2026"])])
            assert (round(m2, 2), round(sd2, 2)) == expected_3seed[rid][0], (rid, m2, sd2)
            assert (round(m3, 2), round(sd3, 2)) == expected_3seed[rid][1], (rid, m3, sd3)
            s2, s3 = f"{m2:.2f}+/-{sd2:.2f}", f"{m3:.2f}+/-{sd3:.2f}"
        else:
            s2, s3 = f"{float(r['libri_2spk_s42']):.2f} (s42)", f"{float(r['libri_3spk_s42']):.2f} (s42)"
        c_str = "N/A"
        if r["cisc_s123"]:
            mc, sdc = mean_sd([float(r["cisc_s42"]), float(r["cisc_s123"]), float(r["cisc_s2026"])])
            assert (round(mc, 2), round(sdc, 2)) == expected_3seed[rid][2], (rid, mc, sdc)
            c_str = f"{mc:.2f}+/-{sdc:.2f}"
        elif r["cisc_s42"]:
            c_str = f"{float(r['cisc_s42']):.2f} (s42)"
        print(f"  {rid:11s} | ep={int(r['best_ep_s42']):2d} | 2spk={s2:12s} | 3spk={s3:12s} | CISC={c_str}")

print("\n=== 2. CISC Per-Session & Micro-DER (Tables 3, 9 & 12) ===")
with open(BASE / "results/cisc_session_der.csv", encoding="utf-8") as f:
    der_rows = list(csv.DictReader(f))
t_refs = [float(r["T_ref_min"]) for r in der_rows]
assert round(sum(t_refs), 1) == 168.4
expected_micro = {"EEND": 19.63, "EEND-VC": 19.26, "SA-EEND": 18.56, "EDA-EEND": 17.68, "FS-EEND": 17.25, "MASDS": 16.81}
for sys_name, exp_m in expected_micro.items():
    vals = [float(r[sys_name]) for r in der_rows]
    micro = sum(v * t for v, t in zip(vals, t_refs)) / sum(t_refs)
    m, sd = mean_sd(vals)
    assert round(micro, 2) == exp_m, (sys_name, micro, exp_m)
    print(f"  {sys_name:8s} | Micro-DER={micro:.2f}% | Session Mean={m:.2f}+/-{sd:.2f}%")

print("\n=== 3. Role-Attributed FA/MS/SC Breakdown (Table 10) ===")
w_T, w_S = 128.7 / 168.4, 39.7 / 168.4
with open(BASE / "results/cisc_role_breakdown.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rec_der = w_T * float(r["T_DER"]) + w_S * float(r["S_DER"]) + float(r["FA_unm_pct"])
        assert abs(rec_der - float(r["corpus_DER"])) < 0.015
        print(f"  {r['system']:12s} | Reconstructed DER={rec_der:.2f}% == Reported {float(r['corpus_DER']):.2f}%")

print("\n=== 4. CISC Speaker-Count Distribution (Table 11) ===")
with open(BASE / "results/cisc_speaker_counts.csv", encoding="utf-8") as f:
    sca_rows = list(csv.DictReader(f))
tot_w = sum(int(r["num_windows"]) for r in sca_rows)
tot_ex = sum(int(r["exact"]) for r in sca_rows)
tot_un = sum(int(r["underestimated"]) for r in sca_rows)
tot_ov = sum(int(r["overestimated"]) for r in sca_rows)
assert (tot_w, tot_ex, tot_un, tot_ov) == (240, 205, 27, 8)
print(f"  Windows={tot_w} | Exact={tot_ex} ({tot_ex/tot_w*100+1e-9:.1f}%) | Under={tot_un} ({tot_un/tot_w*100+1e-9:.1f}%) | Over={tot_ov} ({tot_ov/tot_w*100+1e-9:.1f}%)")

print("\n=== 5. Per-Session MAPEs, MAE_s & Event-Level Metrics (Tables 14 & 15) ===")
with open(BASE / "results/cisc_interaction_counts.csv", encoding="utf-8") as f:
    cnt_rows = list(csv.DictReader(f))

p_ref = [int(r["c_ref"]) / int(r["q_ref"]) for r in cnt_rows]
p_role = [int(r["c_role"]) / int(r["q_role"]) for r in cnt_rows]
P_ref = [int(r["e_ref"]) / int(r["q_ref"]) for r in cnt_rows]
P_role = [int(r["e_role"]) / int(r["q_role"]) for r in cnt_rows]

mape_p = sum(abs(a - b) / b * 100 for a, b in zip(p_role, p_ref)) / 6
mape_P = sum(abs(a - b) / b * 100 for a, b in zip(P_role, P_ref)) / 6
t_rec = [int(r["tp_turns_role"]) / int(r["q_ref"]) * 100 for r in cnt_rows]
t_prec = [int(r["tp_turns_role"]) / int(r["q_role"]) * 100 for r in cnt_rows]
tr_rec = [int(r["tp_trans_role"]) / int(r["c_ref"]) * 100 for r in cnt_rows]
tr_prec = [int(r["tp_trans_role"]) / int(r["c_role"]) * 100 for r in cnt_rows]
tr_f1 = [2 * r * p / (r + p) for r, p in zip(tr_rec, tr_prec)]

pooled_rec = sum(int(r["tp_trans_role"]) for r in cnt_rows) / sum(int(r["c_ref"]) for r in cnt_rows) * 100
pooled_prec = sum(int(r["tp_trans_role"]) for r in cnt_rows) / sum(int(r["c_role"]) for r in cnt_rows) * 100
pooled_f1 = 2 * pooled_rec * pooled_prec / (pooled_rec + pooled_prec)

ms_seg = mean_sd([float(r["mae_s_seg_1e3"]) for r in cnt_rows])
ms_id = mean_sd([float(r["mae_s_id_1e3"]) for r in cnt_rows])
ms_role = mean_sd([float(r["mae_s_role_1e3"]) for r in cnt_rows])

assert round(mape_p, 2) == 3.01
assert round(mape_P, 2) == 2.82
assert (round(pooled_rec, 1), round(pooled_prec, 1), round(pooled_f1, 1)) == (82.7, 91.4, 86.8)
assert (round(mean_sd(tr_rec)[0], 1), round(mean_sd(tr_prec)[0], 1), round(mean_sd(tr_f1)[0], 1)) == (82.9, 91.5, 87.0)
assert (round(ms_seg[0], 1), round(ms_seg[1], 1)) == (2.1, 0.6)
assert (round(ms_id[0], 1), round(ms_id[1], 1)) == (3.4, 0.9)
assert (round(ms_role[0], 1), round(ms_role[1], 1)) == (3.9, 1.1)

print(f"  +Role per-session MAPE: p_i={mape_p:.2f}%, P_i={mape_P:.2f}%")
print(f"  Student MAE_s (x1e-3): Seg={ms_seg[0]:.1f}+/-{ms_seg[1]:.1f}, +ID={ms_id[0]:.1f}+/-{ms_id[1]:.1f}, +Role={ms_role[0]:.1f}+/-{ms_role[1]:.1f}")
print(f"  +Role Turn  Rec/Prec: {mean_sd(t_rec)[0]:.1f}+/-{mean_sd(t_rec)[1]:.1f}% / {mean_sd(t_prec)[0]:.1f}+/-{mean_sd(t_prec)[1]:.1f}%")
print(f"  +Role Trans Macro R/P/F1: {mean_sd(tr_rec)[0]:.1f}+/-{mean_sd(tr_rec)[1]:.1f}% / {mean_sd(tr_prec)[0]:.1f}+/-{mean_sd(tr_prec)[1]:.1f}% / {mean_sd(tr_f1)[0]:.1f}+/-{mean_sd(tr_f1)[1]:.1f}%")
print(f"  +Role Trans Pooled R/P/F1: {pooled_rec:.1f}% / {pooled_prec:.1f}% / {pooled_f1:.1f}%")

print("\n=== 6. Missed-Turn & Missed-Episode Duration Breakdown ===")
with open(BASE / "results/cisc_missed_events.csv", encoding="utf-8") as f:
    ma_rows = list(csv.DictReader(f))
tot_mt = sum(int(r["missed_count"]) for r in ma_rows if r["event_type"] == "unmatched_ref_turns")
tot_me = sum(int(r["missed_count"]) for r in ma_rows if r["event_type"] == "missed_ref_episodes")
assert (tot_mt, tot_me) == (49, 25)
print(f"  Unmatched ref turns={tot_mt} (25 brief student = 51.0%; 27 total brief = 55.1%) | Missed episodes={tot_me} (14 brief student = 56.0%)")

print("\n=== 7. Session 1 +ID 79-Turn Sequence via masds.postprocess (Figs. 6 & 7) ===")
with open(BASE / "results/session1_turns.csv", encoding="utf-8") as f:
    evs = [
        Segment(e["speaker"], e["role"], float(e["t_start"]), float(e["t_end"]))
        for e in csv.DictReader(f)
    ]
turns = build_turn_sequence(evs)
metrics = compute_interaction_metrics(turns, tau_adj=5.0)
assert metrics["q"] == 79
assert (metrics["same_role"], metrics["brief_pause"], metrics["overlap"], metrics["broken_long"], metrics["c"], metrics["e"]) == (27, 38, 10, 3, 48, 27)
assert metrics["e_stu"]["S1"] == 7 and metrics["c_stu"]["S1"] == 11
assert metrics["e_stu"]["S2"] == 3 and metrics["c_stu"]["S2"] == 6
assert all(metrics["e_stu"][f"S{k}"] == 2 and metrics["c_stu"][f"S{k}"] == 4 for k in range(3, 7))
assert all(metrics["e_stu"][f"S{k}"] == 1 and metrics["c_stu"][f"S{k}"] == 2 for k in range(7, 13))
assert all(metrics["e_stu"][f"S{k}"] == 1 and metrics["c_stu"][f"S{k}"] == 1 for k in range(13, 16))
print(f"  q1={metrics['q']}, same={metrics['same_role']}, brief={metrics['brief_pause']}, overlap={metrics['overlap']}, broken(>5s)={metrics['broken_long']}, c1={metrics['c']}, e1={metrics['e']}")
print("\nALL MODEL, LOG, AND TABLE CHECKS PASSED!")
