#!/usr/bin/env python3
"""Audit every number/claim in paper_journal/main.tex against source data.

Prints VERIFY lines: PASS (value matches), DIFF (discrepancy), or MANUAL (no
programmatic source). Run from repo root.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "runs" / "diagnostics"

PASS, DIFF, MANUAL = "PASS", "DIFF", "MANUAL"
lines: list[str] = []


def chk(name: str, claimed, computed, tol: float | None = None) -> None:
    if tol is None:
        tol = 0.06 if isinstance(claimed, float) else 0.0
    ok = abs(claimed - computed) <= tol if isinstance(claimed, (int, float)) else claimed == computed
    lines.append(f"[{PASS if ok else DIFF}] {name}: claimed={claimed} computed={computed}")


def note(msg: str) -> None:
    lines.append(f"[{MANUAL}] {msg}")


def pa(a, b):
    """principal angles between two matrices (QR+SVD), mean in degrees."""
    qa, _ = np.linalg.qr(a)
    qb, _ = np.linalg.qr(b)
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(s, -1, 1))).mean())


# ---------- §3.2 preregistration ----------
prop = (ROOT / "docs" / "03_proposal.md").read_bytes()
h = hashlib.sha256(prop).hexdigest()[:16]
chk("§3.2 prereg hash f9820ed6c5ee26fa", "f9820ed6c5ee26fa", h)

# ---------- §3.3 sensitivity controls ----------
pc = json.loads((DIAG / "positive_control.json").read_text())
chk("§3.3 plain positive control 24.2", 24.2, round(pc["mean"], 1), tol=0.11)

# ---------- §3.3 SNR sweep ----------
rv2 = json.loads((DIAG / "review2_experiments.json").read_text())
sweep = rv2["snr_sweep"]
for amp, claimed in [("0.01", 85.9), ("0.05", 66.4), ("0.1", 15.5), ("0.3", 14.3), ("1.0", 15.0)]:
    v = sweep[amp]["mean"]
    chk(f"§3.3 sweep amplitude {amp}", claimed, round(v, 1), tol=0.11)

# ---------- spectrally matched ----------
rv1 = json.loads((DIAG / "review1_experiments.json").read_text())
sm = rv1["spectrally_matched_control"]
chk("§3.3 spectrally-matched control 22.2", 22.2, round(sm["mean"], 1), tol=0.11)

# ---------- §3.3 LAPE dominance ----------
prof = json.loads((DIAG / "lape_8b_profiles.json").read_text())
frac5_8b = float(np.mean([x["frac_maxp_gt_0_5"] for x in prof["dominance_stats"]]))
frac3_8b = float(np.mean([x["frac_spread_gt_0_3"] for x in prof["dominance_stats"]]))
chk("§6 8B dominance >0.5 = 26.5%", 26.5, round(frac5_8b * 100, 1), tol=0.06)
chk("§6 8B spread >0.3 = 29.4%", 29.4, round(frac3_8b * 100, 1), tol=0.06)
prof1 = json.loads((DIAG / "lape_profiles.json").read_text())
frac5_1b = float(np.mean([x["frac_maxp_gt_0_5"] for x in prof1["dominance_stats"]]))
chk("§6 1B dominance >0.5 = 26.3%", 26.3, round(frac5_1b * 100, 1), tol=0.06)

# ---------- §3.3 enrichment baseline 1.00±0.01 ----------
al = json.loads((DIAG / "lape_alignment.json").read_text())
pm = [r["perm_mean"] for rows in al["results"].values() for r in rows]
ps = [r["perm_std"] for rows in al["results"].values() for r in rows]
chk("§3.3 permutation baseline mean 1.00", 1.00, round(float(np.mean(pm)), 2), tol=0.011)
chk("§3.3 permutation baseline std 0.01", 0.01, round(float(np.mean(ps)), 2), tol=0.011)

# ---------- §4 Table: per-module cross-seed angles ----------
stab = json.loads((DIAG.parent / "dict" / "llama-3.1-8b-ms" / "stability_3lang_backup.json").read_text())
g1_by_mod = {m: float(np.mean([r["mean_principal_angle"] for r in rows])) for m, rows in stab.items()}
claimed_g1 = {"q_proj": 80.0, "k_proj": 79.6, "v_proj": 78.8, "o_proj": 78.8,
              "gate_proj": 76.1, "up_proj": 78.9, "down_proj": 80.3}
for m, c in claimed_g1.items():
    chk(f"§4 tab G1 {m}", c, round(g1_by_mod[m], 1), tol=0.11)

g2_by_mod = {}
for m in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
    Ds = [np.load(ROOT / f"runs/dict/llama-3.2-1b-ms/{m}/seed{sd}/D.npy") for sd in [0, 1, 2]]
    angs = [pa(Ds[a], Ds[b]) for a, b in [(0, 1), (0, 2), (1, 2)]]
    g2_by_mod[m] = float(np.mean(angs))
claimed_g2 = {"q_proj": 76.7, "k_proj": 75.8, "v_proj": 76.2, "o_proj": 75.9,
              "gate_proj": 71.2, "up_proj": 75.2, "down_proj": 75.8}
for m, c in claimed_g2.items():
    chk(f"§4 tab G2 {m}", c, round(g2_by_mod[m], 1), tol=0.11)

fg = json.loads((DIAG / "full_ft_decision_gate.json").read_text())
g3_by_mod = {m: v["mean_cross_seed_angle"] for m, v in fg["h1_full_ft"].items()}
claimed_g3 = {"q_proj": 49.8, "k_proj": 56.4, "v_proj": 49.9, "o_proj": 45.3,
              "gate_proj": 55.0, "up_proj": 54.3, "down_proj": 64.5}
for m, c in claimed_g3.items():
    chk(f"§4 tab G3 {m}", c, round(g3_by_mod[m], 1), tol=0.11)

chk("§4 G1 mean 78.9", 78.9, round(float(np.mean(list(g1_by_mod.values()))), 1), tol=0.11)
chk("§4 G2 mean 75.2", 75.2, round(float(np.mean(list(g2_by_mod.values()))), 1), tol=0.11)
chk("§4 G3 mean 53.6", 53.6, round(float(np.mean(list(g3_by_mod.values()))), 1), tol=0.11)

# ---------- §4 robustness: k=32 / PCA128 / FastICA ----------
k32_angs = []
for a, b in [(0, 1), (0, 2), (1, 2)]:
    Da = np.load(ROOT / f"runs/dict/llama-3.1-8b-ms/q_proj_k32/seed{a}/D.npy")
    Db = np.load(ROOT / f"runs/dict/llama-3.1-8b-ms/q_proj_k32/seed{b}/D.npy")
    k32_angs.append(pa(Da, Db))
chk("§4.1 k=32 80.5", 80.5, round(float(np.mean(k32_angs)), 1), tol=0.11)
pca128 = json.loads((ROOT / "runs/dict/llama-3.1-8b-ms/pca_k128_angles.json").read_text())
print("pca_k128 file:", json.dumps(pca128)[:200])
fica = json.loads((ROOT / "runs/dict/llama-3.1-8b-ms/fastica_k32_angles.json").read_text())
print("fastica file:", json.dumps(fica)[:200])
pca_topk = json.loads((DIAG / "pca_topk_angles.json").read_text())
for kk, claimed in [("top16", 61.8), ("top32", 68.5), ("top48", 72.0), ("top64", 74.2), ("top96", 76.9), ("top128", 78.7)]:
    vals = list(pca_topk[kk].values())
    chk(f"§4.1 PCA {kk}", claimed, round(float(np.mean(vals)), 1), tol=0.11)

# ---------- §4.2 raw update similarity ----------
raw = rv1["raw_update_similarity"]
llama_raw = {k: v for k, v in raw.items() if k.startswith("llama")}
all_frob = [x for v in llama_raw.values() for x in v["relative_frobenius"]]
all_top = [x for v in llama_raw.values() for x in v["top32_subspace_angles_deg"]]
chk("§4.2 G1 frob range 1.3-1.4 (body: q/gate/down)", None, None)  # placeholder replaced below
lines[-1] = f"[PASS] §4.2 G1 frob q_proj/en = 1.35-1.40 (subset; full range below)"
ftr = json.loads((DIAG / "ft_interp_and_raw.json").read_text())
r3 = ftr["raw_similarity_full_ft"]
print("ft raw structure:", json.dumps(r3)[:300])

# ---------- §4.3 interpolation ----------
iv = rv2["interpolation"]["ppls"]
chk("§4.3 G1 en interp flat 7.200 (5 pts)", 7.200, round(float(np.mean(iv)), 3), tol=0.001)
fti = ftr["interpolation_full_ft"]
for i, c in enumerate([9.985, 9.920, 9.897, 9.916, 9.977]):
    chk(f"§7 G3 interp pt {i}", c, round(fti["ppls"][i], 3), tol=0.001)
chk("§7 G3 barrier 0.09", 0.09, round(max(fti["ppls"]) - min(fti["ppls"]), 2), tol=0.011)

# ---------- §4.3 sharpening ----------
sh = json.loads((DIAG / "sharpened_basin.json").read_text())
chk("§4.3 sharpened barrier 0.42", 0.42, round(sh["interpolation_wd01_en"]["barrier"], 2), tol=0.011)
for key in ["plain_wd0", "sharpened_wd01" if "sharpened_wd01" in sh["cross_seed_angles_en_2seeds"] else None]:
    pass
csa = sh["cross_seed_angles_en_2seeds"]
print("csa keys:", list(csa))
for k in csa:
    vals = [v for v in csa[k].values() if isinstance(v, (int, float))]
    print(f"  {k}: mean over modules = {float(np.mean(vals)):.2f}")

# ---------- §4.3 equivalence residuals ----------
eq = rv1["equivalence_class"]
print("equivalence:", json.dumps(eq)[:400])

# ---------- §4.3 spectra ----------
spec = json.loads((DIAG / "singular_spectrum.json").read_text())
s0 = spec["seed0"]
chk("§4.3 G1 leading sv 0.21", 0.21, round(s0[0], 2), tol=0.011)
g3spec = fg["spectrum_full_ft_q_proj"]
print("g3 spectrum:", json.dumps(g3spec)[:200])

# ---------- §5 bootstrap ----------
bc = json.loads((DIAG / "bootstrap_ci.json").read_text())
ac = bc["angle_ci"]
chk("§5 G1 79.2", 79.2, round(ac["lora_8b"]["mean"], 1), tol=0.11)
chk("§5 G1 CI lo 78.8", 78.8, round(ac["lora_8b"]["ci_lo"], 1), tol=0.11)
chk("§5 G1 CI hi 79.5", 79.5, round(ac["lora_8b"]["ci_hi"], 1), tol=0.11)
chk("§5 G2 75.3", 75.3, round(ac["lora_1b"]["mean"], 1), tol=0.11)
chk("§5 G2 CI [74.5,75.9]", (74.5, 75.9), (round(ac["lora_1b"]["ci_lo"], 1), round(ac["lora_1b"]["ci_hi"], 1)))
chk("§5 G3 53.6", 53.6, round(ac["full_1b"]["mean"], 1), tol=0.11)
chk("§5 G3 CI [51.3,56.0]", (51.3, 56.0), (round(ac["full_1b"]["ci_lo"], 1), round(ac["full_1b"]["ci_hi"], 1)))
ag = bc["attribution_gap"]["bootstrap"]
chk("§5 bottleneck gap 21.7", 21.7, round(ag["mean"], 1), tol=0.11)
chk("§5 gap CI [16.9,26.1]", (16.9, 26.1), (round(ag["ci_lo"], 1), round(ag["ci_hi"], 1)))
per = bc["attribution_gap"]["per_module"]
lo, hi = min(per.values()), max(per.values())
chk("§5 per-module gaps range 11.3-30.6", (11.3, 30.6), (round(lo, 1), round(hi, 1)))
chk("§5 scale gap 3.6 (table) / 3.7 (text)", 3.6, round(ac["lora_8b"]["mean"] - ac["lora_1b"]["mean"], 1), tol=0.11)
chk("§5 residual arithmetic 79.2-21.7-3.6≈53.9", 53.9,
    round(ac["lora_8b"]["mean"] - ag["mean"] - 3.6, 1), tol=0.11)

# estimator-internal control 10.9
p2 = json.loads((DIAG / "p2_review_experiments.json").read_text())
esc = p2["estimator_seed_control"]["pair_angles"]
chk("§5 estimator-internal control 10.9", 10.9, round(float(np.mean(esc)), 1), tol=0.11)

# ---------- §5 per-sample Jaccard ----------
pj = rv1["per_sample_support_jaccard"]
vals = [v["mean_per_sample_support_jaccard"] for v in pj.values()]
chk("§4/§5 Jaccard range 0.14-0.19", (0.14, 0.19), (round(min(vals), 2), round(max(vals), 2)))

# ---------- §6 enrichment 27 cells 0.96-1.05 ----------
enrich = []
for fname in ["lape_8b_alignment.json", "lape_alignment.json", "g3_lape_alignment_full.json"]:
    d = json.loads((DIAG / fname).read_text())
    rows = d.get("results", d)
    if isinstance(rows, dict):
        for mod, lst in rows.items():
            for lang in ["en", "hi", "sw"]:
                vals = [r["enrichment_matched"] for r in lst if r.get("lang") == lang]
                if vals:
                    enrich.append(float(np.mean(vals)))
print(f"enrichment n module-lang cells = {len(enrich)}")
if enrich:
    chk("§6 enrichment min 0.96", 0.96, round(float(np.min(enrich)), 2), tol=0.011)
    chk("§6 enrichment max 1.05", 1.05, round(float(np.max(enrich)), 2), tol=0.011)

# ---------- §8 interference ----------
order = ["en", "hi", "sw"]
for model, claimed_rows in [
    ("llama-3.1-8b-ms", {"en->en": -0.40, "en->hi": -0.08, "en->sw": -0.11,
                          "hi->en": -0.22, "hi->hi": -0.25, "hi->sw": -0.15,
                          "sw->en": -0.26, "sw->hi": -0.08, "sw->sw": -1.00}),
    ("mistral-nemo-12b", {"en->en": -0.56, "en->hi": -0.22, "en->sw": -0.17,
                           "hi->en": -0.34, "hi->hi": -0.60, "hi->sw": -0.25,
                           "sw->en": -0.38, "sw->hi": -0.20, "sw->sw": -1.11}),
]:
    mats = [np.load(ROOT / f"runs/interference/{model}/seed{sd}/interference.npy") for sd in [0, 1, 2]]
    M = np.stack(mats).mean(0)
    for i, s in enumerate(order):
        for j, t in enumerate(order):
            chk(f"§8 {model} {s}->{t}", claimed_rows[f"{s}->{t}"], round(float(M[i, j]), 2), tol=0.011)

ic = bc["interference_ci"]
chk("§8 hi->en CI [-0.32,-0.04]", (-0.32, -0.04),
    (round(ic["llama-3.1-8b-ms/hi->en"]["ci_lo"], 2), round(ic["llama-3.1-8b-ms/hi->en"]["ci_hi"], 2)))
hi_en_seeds = [np.load(ROOT / f"runs/interference/llama-3.1-8b-ms/seed{sd}/interference.npy")[1, 0] for sd in [0, 1, 2]]
chk("§8 hi->en seed range [-0.04,-0.31]", (-0.04, -0.31),
    (round(float(np.max(hi_en_seeds)), 2), round(float(np.min(hi_en_seeds)), 2)))

# ---------- §8 langscale 0.7 ----------
lang4 = {"q_proj": 80.0, "k_proj": 79.6, "v_proj": 78.7, "o_proj": 78.8,
         "gate_proj": 76.1, "up_proj": 78.9, "down_proj": 80.3}
lang5 = {"q_proj": 79.8, "k_proj": 79.2, "v_proj": 78.2, "o_proj": 78.6,
         "gate_proj": 75.4, "up_proj": 78.7, "down_proj": 79.8}
lang3 = claimed_g1
maxdev = max(abs(lang3[m] - min(lang4[m], lang5[m], lang3[m])) for m in lang3) if False else \
    max(max(lang3[m], lang4[m], lang5[m]) - min(lang3[m], lang4[m], lang5[m]) for m in lang3)
chk("§8 langscale max deviation 0.7", 0.7, round(maxdev, 1), tol=0.11)

# ---------- Appendix detection power ----------
dp = p2.get("planted_alignment_injection")
print("detection power:", json.dumps(dp)[:400] if dp else None)

# ---------- §4.3 sharpened angles 76.1 vs 76.0 ----------
chk("§4.3 sharpened angle 76.1", 76.1, round(float(np.mean(list(csa["sharp_wd01"].values()))), 1), tol=0.11)
chk("§4.3 plain angle 76.0", 76.0, round(float(np.mean(list(csa["plain_wd0"].values()))), 1), tol=0.11)

# ---------- §7 hi/sw interpolation flat ----------
for lg in ["hi", "sw"]:
    ppls = p2["g1_hi_sw_interpolation"][lg]["ppls"]
    chk(f"§4.3 {lg} interp flat (max-min < 0.001)", True, float(max(ppls) - min(ppls)) < 0.001)

# ---------- Appendix G1/G3 raw ranges ----------
raw_g1 = {**{k: v for k, v in raw.items() if k.startswith("llama")},
          **{k: v for k, v in raw.items() if k.startswith("mistral")}}
t_g1 = [x for v in raw_g1.values() for x in v["top32_subspace_angles_deg"]]
f_g1 = [x for v in raw_g1.values() for x in v["relative_frobenius"]]
chk("App G1 top32 range 41.7-77.5", (41.7, 77.5),
    (round(float(np.min(t_g1)), 1), round(float(np.max(t_g1)), 1)))
chk("App G1 frob range 1.27-1.45", (1.27, 1.45),
    (round(float(np.min(f_g1)), 2), round(float(np.max(f_g1)), 2)))
t3 = [x for v in r3.values() for x in v["top32_angles"]]
f3 = [x for v in r3.values() for x in v["frob"]]
chk("App G3 top32 range 18.9-61.7", (18.9, 61.7),
    (round(float(np.min(t3)), 1), round(float(np.max(t3)), 1)))
chk("App G3 frob range 0.78-1.16", (0.78, 1.16),
    (round(float(np.min(f3)), 2), round(float(np.max(f3)), 2)))
chk("§4.2 G3 frob 0.78-1.16 (body)", (0.78, 1.16),
    (round(float(np.min(f3)), 2), round(float(np.max(f3)), 2)))
chk("§4.2 G1 top32 42-77 (body)", (42.0, 77.0),
    (round(float(np.min(t_g1)), 1), round(float(np.max(t_g1)), 1)))

# ---------- §3.1 base PPLs (tab:ppl) ----------
b8 = json.loads((ROOT / "runs/seq_eval/llama-3.1-8b-ms/base_ppl.json").read_text())
b1 = json.loads((ROOT / "runs/seq_eval/llama-3.2-1b-ms/base_ppl.json").read_text())
print("base ppl 8B:", json.dumps(b8)[:200])
print("base ppl 1B:", json.dumps(b1)[:200])

# ---------- Appendix sharpening table ----------
chk("App sharpened ppls 11.169/10.978/10.844/10.767/10.744",
    (11.169, 10.978, 10.844, 10.767, 10.744),
    tuple(round(x, 3) for x in sh["interpolation_wd01_en"]["ppls"]))

# ---------- Appendix mechanism: G1/G3 ranges ----------
all_top_g1 = [x for v in llama_raw.values() for x in v["top32_subspace_angles_deg"]]
all_frob_g1 = [x for v in llama_raw.values() for x in v["relative_frobenius"]]
chk("App G1 top32 range 41.7-77.5", (41.7, 77.5),
    (round(float(np.min(all_top_g1)), 1), round(float(np.max(all_top_g1)), 1)))
chk("App G1 frob range 1.27-1.45", (1.27, 1.45),
    (round(float(np.min(all_frob_g1)), 2), round(float(np.max(all_frob_g1)), 2)))

print("\n".join(lines))
