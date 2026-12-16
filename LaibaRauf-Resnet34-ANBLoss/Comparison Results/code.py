# =============================================================================
# FYP: Cephalometric landmark detection - 3-model comparison (3 seeds each)
#   Model 1 : ResNet-34 + U-Net            (baseline)
#   Model 2 : ResNet-50 + U-Net
#   Model 3 : ResNet-34 + U-Net + ANB loss
# Input : the 9 files  test_predictions_*.csv   (found automatically)
# Output: Excel workbook, 8 figures (PNG), text report, one ZIP of everything
# Runs on CPU (no GPU needed). Works on Kaggle and on a normal PC.
# =============================================================================
import os, re, glob, itertools, shutil, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

# ------------------------------- SETTINGS ------------------------------------
SEARCH_ROOTS = ["/kaggle/input", "."]          # where to look for the CSV files
OUT_DIR = "/kaggle/working/comparison_results" if os.path.isdir("/kaggle/working") \
          else "comparison_results"
SDR_T = [2.0, 2.5, 3.0, 4.0]                   # mm thresholds
CLASSES = ["Class I", "Class II", "Class III"]
N_BOOT = 10000                                 # bootstrap resamples for CI
RNG = np.random.default_rng(0)

MODEL_INFO = {   # key -> (long name, short name, colour)
    "M1": ("Model 1: ResNet-34 U-Net (baseline)", "M1 ResNet-34",     "#4C72B0"),
    "M2": ("Model 2: ResNet-50 U-Net",            "M2 ResNet-50",     "#DD8452"),
    "M3": ("Model 3: ResNet-34 U-Net + ANB loss", "M3 R34 + ANB loss", "#55A868"),
}
KEYS = list(MODEL_INFO)
LONG = {k: v[0] for k, v in MODEL_INFO.items()}
SHORT = {k: v[1] for k, v in MODEL_INFO.items()}
COL = {k: v[2] for k, v in MODEL_INFO.items()}

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------- LOAD DATA -----------------------------------
def model_key(fn):
    f = fn.lower()
    if "anbloss" in f: return "M3"
    if "resnet50" in f: return "M2"
    if "resnet34" in f: return "M1"
    return None

files = []
for root in SEARCH_ROOTS:
    files += glob.glob(os.path.join(root, "**", "test_predictions_*.csv"), recursive=True)
files = sorted(set(f for f in files if "comparison_results" not in f))
assert files, "No test_predictions_*.csv found. Add the dataset (see instructions)."

data = {k: {} for k in KEYS}                   # data[model][seed] = DataFrame
for f in files:
    k = model_key(os.path.basename(f)); m = re.search(r"seed(\d+)", f)
    if k is None or m is None: continue
    data[k][int(m.group(1))] = pd.read_csv(f).sort_values("image_id").reset_index(drop=True)

print("Files found:")
for k in KEYS:
    print(f"  {LONG[k]:<42s} seeds={sorted(data[k])}")
    assert len(data[k]) >= 1, f"No files for {k}"
ids = data["M1"][min(data["M1"])].image_id.tolist()
for k in KEYS:
    for s, d in data[k].items():
        assert d.image_id.tolist() == ids, f"image ids differ ({k}, seed {s})"
N = len(ids)
LMS = [c[:-7] for c in data["M1"][min(data["M1"])].columns if c.endswith("_err_mm")]
ecols = [f"{l}_err_mm" for l in LMS]
print(f"\n{N} test images | {len(LMS)} landmarks\n")

# ------------------------------- METRICS -------------------------------------
def metrics(d):
    e = d[ecols].values
    m = {"MRE (mm)": e.mean(), "SD of error (mm)": e.std()}
    for t in SDR_T: m[f"SDR@{t:g}mm (%)"] = (e <= t).mean() * 100
    m["ANB MAE (deg)"] = d["anb_abs_err_deg"].mean()
    m["ANB bias (deg)"] = (d["anb_pred_deg"] - d["anb_gt_deg"]).mean()
    m["Class Acc (%)"] = accuracy_score(d.class_gt, d.class_pred) * 100
    m["Macro-F1"] = f1_score(d.class_gt, d.class_pred, average="macro", labels=CLASSES)
    for c, v in zip(CLASSES, f1_score(d.class_gt, d.class_pred, average=None, labels=CLASSES)):
        m[f"F1 {c}"] = v
    return m

rows = [{"Model": LONG[k], "key": k, "Seed": s, **metrics(d)}
        for k in KEYS for s, d in sorted(data[k].items())]
per_seed = pd.DataFrame(rows)
mcols = [c for c in per_seed.columns if c not in ("Model", "key", "Seed")]
mean = per_seed.groupby("key")[mcols].mean().loc[KEYS]
std = per_seed.groupby("key")[mcols].std(ddof=1).loc[KEYS]
summary = pd.DataFrame({c: [f"{mean.loc[k, c]:.3f} ± {std.loc[k, c]:.3f}" for k in KEYS]
                        for c in mcols}, index=[LONG[k] for k in KEYS])
LOWER_BETTER = {"MRE (mm)", "SD of error (mm)", "ANB MAE (deg)"}

# seed-averaged per-image quantities (n = N images) -> used for paired tests
def avg_over_seeds(k, fn): return np.mean([fn(d) for d in data[k].values()], axis=0)
img_mre = {k: avg_over_seeds(k, lambda d: d[ecols].values.mean(1)) for k in KEYS}
img_anb = {k: avg_over_seeds(k, lambda d: d["anb_abs_err_deg"].values) for k in KEYS}
img_cls = {k: avg_over_seeds(k, lambda d: (d.class_gt == d.class_pred).values.astype(float)) for k in KEYS}
lm_img = {k: {l: avg_over_seeds(k, lambda d, l=l: d[f"{l}_err_mm"].values) for l in LMS} for k in KEYS}

def holm(p):
    p = np.asarray(p); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0
    for i, idx in enumerate(o):
        run = max(run, (n - i) * p[idx]); adj[idx] = min(1, run)
    return adj

def boot_ci(diff):                           # CI of the mean paired difference
    b = RNG.choice(diff, (N_BOOT, len(diff)), replace=True).mean(1)
    return np.percentile(b, [2.5, 97.5])

def paired(x, y):                            # x, y = per-image values (A, B)
    d = x - y
    try: p = wilcoxon(x, y).pvalue
    except ValueError: p = 1.0
    lo, hi = boot_ci(d)
    return dict(mean_A=x.mean(), mean_B=y.mean(), mean_diff_A_minus_B=d.mean(),
                CI95_low=lo, CI95_high=hi, p_raw=p)

tests = []
for a, b in itertools.combinations(KEYS, 2):
    for nm, dct in (("MRE (mm)", img_mre), ("ANB abs error (deg)", img_anb), ("Class correctness", img_cls)):
        tests.append(dict(A=SHORT[a], B=SHORT[b], Metric=nm, **paired(dct[a], dct[b])))
tests = pd.DataFrame(tests)
tests["p_holm"] = holm(tests.p_raw.values)
tests["significant (Holm p<0.05)"] = tests.p_holm < 0.05

lm_tests = []                                # each model vs baseline, per landmark
for k in ("M2", "M3"):
    for l in LMS:
        lm_tests.append(dict(Landmark=l, Model=SHORT[k], vs="M1 baseline",
                             **paired(lm_img[k][l], lm_img["M1"][l])))
lm_tests = pd.DataFrame(lm_tests); lm_tests["p_holm"] = holm(lm_tests.p_raw.values)
lm_tests["significant (Holm p<0.05)"] = lm_tests.p_holm < 0.05

# per-landmark table (mean over seeds)
lm_mre = pd.DataFrame({SHORT[k]: [np.mean([d[f"{l}_err_mm"].mean() for d in data[k].values()]) for l in LMS]
                       for k in KEYS}, index=LMS)
lm_mre["M3 - M1 (mm)"] = lm_mre[SHORT["M3"]] - lm_mre[SHORT["M1"]]
lm_mre["M2 - M1 (mm)"] = lm_mre[SHORT["M2"]] - lm_mre[SHORT["M1"]]

# confusion matrices (summed over seeds) and per-class precision / recall
cms, pcls = {}, []
for k in KEYS:
    gt = np.concatenate([d.class_gt for d in data[k].values()])
    pr = np.concatenate([d.class_pred for d in data[k].values()])
    cms[k] = confusion_matrix(gt, pr, labels=CLASSES)
    P = precision_score(gt, pr, labels=CLASSES, average=None, zero_division=0)
    R = recall_score(gt, pr, labels=CLASSES, average=None, zero_division=0)
    for c, p_, r_ in zip(CLASSES, P, R):
        pcls.append({"Model": SHORT[k], "Class": c, "Precision": p_, "Recall": r_,
                     "N true (all seeds)": int((gt == c).sum())})
pcls = pd.DataFrame(pcls)

# class-boundary analysis: are mistakes caused by ANB values close to 0 or 4 deg?
bd = []
for k in KEYS:
    wrong = near_wrong = 0; err_rates = []
    for d in data[k].values():
        g = d.anb_gt_deg.values; w = (d.class_gt != d.class_pred).values
        nb = (np.abs(g) <= 1) | (np.abs(g - 4) <= 1)
        wrong += w.sum(); near_wrong += (w & nb).sum(); err_rates.append(w[nb].mean() * 100)
    bd.append({"Model": SHORT[k], "Misclassified (all seeds)": int(wrong),
               "of which GT ANB within 1 deg of a class boundary": int(near_wrong),
               "% of errors near boundary": 100 * near_wrong / max(wrong, 1),
               "Error rate on near-boundary cases (%)": float(np.mean(err_rates))})
bd = pd.DataFrame(bd)

# ------------------------------- FIGURES -------------------------------------
def savefig(name): plt.tight_layout(); plt.savefig(f"{OUT_DIR}/{name}.png", bbox_inches="tight"); plt.close()
x_pos = np.arange(len(KEYS))

# Fig 1 - main metrics with per-seed dots
panel = [("MRE (mm)", "MRE (mm)  lower = better"), ("SDR@2mm (%)", "SDR @ 2 mm (%)  higher = better"),
         ("SDR@4mm (%)", "SDR @ 4 mm (%)  higher = better"), ("ANB MAE (deg)", "ANB MAE (deg)  lower = better"),
         ("Class Acc (%)", "Skeletal class accuracy (%)  higher = better"), ("Macro-F1", "Macro-F1  higher = better")]
fig, axs = plt.subplots(2, 3, figsize=(14, 7.5))
for ax, (c, t) in zip(axs.ravel(), panel):
    ax.bar(x_pos, mean.loc[KEYS, c], yerr=std.loc[KEYS, c], capsize=5, color=[COL[k] for k in KEYS], alpha=.85, width=.6)
    for i, k in enumerate(KEYS):
        v = per_seed[per_seed.key == k][c].values
        ax.scatter(np.full(len(v), i) + RNG.uniform(-.12, .12, len(v)), v, color="k", s=14, zorder=3)
        ax.text(i + .33, mean.loc[k, c], f"{mean.loc[k, c]:.2f}", ha="left", va="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x_pos); ax.set_xticklabels([SHORT[k] for k in KEYS], fontsize=9); ax.set_title(t, fontsize=10); ax.set_xlim(-.5, len(KEYS) - .1)
    lo, hi = per_seed[c].min(), per_seed[c].max(); pad = (hi - lo) * .6 + 1e-6
    ax.set_ylim(max(0, lo - pad) if c not in LOWER_BETTER else 0, hi + pad * .9)
fig.suptitle("Test-set performance (mean ± std over seeds; dots = individual seeds)", fontweight="bold")
savefig("fig1_main_metrics")

# Fig 2 - cumulative error distribution (SDR curves)
th = np.linspace(0, 6, 241)
fig, ax = plt.subplots(figsize=(7.5, 5))
for k in KEYS:
    curves = np.array([[(d[ecols].values <= t).mean() * 100 for t in th] for d in data[k].values()])
    ax.plot(th, curves.mean(0), color=COL[k], lw=2.2, label=SHORT[k])
    ax.fill_between(th, curves.min(0), curves.max(0), color=COL[k], alpha=.18)
for t in SDR_T: ax.axvline(t, color="gray", ls=":", lw=.8)
ax.set_xlabel("Radial error threshold (mm)"); ax.set_ylabel("Landmarks detected within threshold (%)")
ax.set_title("Successful detection rate curve (band = min-max over seeds)", fontweight="bold"); ax.legend(loc="lower right")
savefig("fig2_sdr_curves")

# Fig 3 - per-landmark heatmap
order = lm_mre[SHORT["M1"]].sort_values().index.tolist()
H = lm_mre.loc[order, [SHORT[k] for k in KEYS]]
fig, ax = plt.subplots(figsize=(7.5, 8.5)); ax.grid(False)
im = ax.imshow(H.values, cmap="YlOrRd", aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels(H.columns, rotation=20, ha="right"); ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
for i in range(H.shape[0]):
    best = H.values[i].argmin()
    for j in range(3):
        ax.text(j, i, f"{H.values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                fontweight="bold" if j == best else "normal", color="k")
ax.set_title("Per-landmark MRE (mm), mean of seeds\n(bold = best model for that landmark)", fontweight="bold")
plt.colorbar(im, ax=ax, shrink=.7, label="mm"); savefig("fig3_per_landmark_heatmap")

# Fig 4 - improvement vs baseline per landmark
fig, ax = plt.subplots(figsize=(12, 4.8)); w = .38; xs = np.arange(len(LMS)); o2 = lm_mre.loc[order]
for j, k in enumerate(("M2", "M3")):
    ax.bar(xs + (j - .5) * w, o2[f"{SHORT[k]}"] - o2[SHORT["M1"]], w, color=COL[k], label=f"{SHORT[k]} - M1")
    sig = lm_tests[(lm_tests.Model == SHORT[k])].set_index("Landmark")["significant (Holm p<0.05)"]
    for i, l in enumerate(order):
        if sig[l]:
            v = o2.loc[l, SHORT[k]] - o2.loc[l, SHORT["M1"]]
            ax.text(i + (j - .5) * w, v + (.02 if v >= 0 else -.07), "*", ha="center", fontsize=14)
ax.axhline(0, color="k", lw=1); ax.set_xticks(xs); ax.set_xticklabels(order, rotation=65, ha="right")
ax.set_ylabel("Change in MRE vs baseline (mm)\nnegative = better")
ax.set_title("Per-landmark change vs baseline (* = significant, Holm-corrected Wilcoxon p<0.05)", fontweight="bold"); ax.legend()
savefig("fig4_landmark_change_vs_baseline")

# Fig 5 - per-image MRE distribution
fig, ax = plt.subplots(figsize=(7, 5))
bp = ax.boxplot([img_mre[k] for k in KEYS], patch_artist=True, showmeans=True, widths=.55,
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="k"))
for p_, k in zip(bp["boxes"], KEYS): p_.set_facecolor(COL[k]); p_.set_alpha(.75)
ax.set_xticks([1, 2, 3]); ax.set_xticklabels([SHORT[k] for k in KEYS])
ax.set_ylabel("Per-image MRE (mm), averaged over seeds"); ax.set_title("Distribution of per-image error (diamond = mean)", fontweight="bold")
savefig("fig5_per_image_mre_boxplot")

# Fig 6 - confusion matrices
fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
for ax, k in zip(axs, KEYS):
    cm = cms[k]; cmn = cm / cm.sum(1, keepdims=True); ax.grid(False)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]*100:.0f}%)", ha="center", va="center",
                    color="white" if cmn[i, j] > .55 else "k", fontsize=10)
    ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(CLASSES); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(SHORT[k], fontweight="bold")
fig.suptitle("Skeletal-class confusion matrices (summed over seeds; % of true class)", fontweight="bold")
savefig("fig6_confusion_matrices")

# Fig 7 - ANB agreement: scatter + Bland-Altman
fig, axs = plt.subplots(2, 3, figsize=(14, 8.5))
for j, k in enumerate(KEYS):
    g = np.concatenate([d.anb_gt_deg for d in data[k].values()]); p = np.concatenate([d.anb_pred_deg for d in data[k].values()])
    a = axs[0, j]; a.scatter(g, p, s=8, alpha=.35, color=COL[k]); lim = [min(g.min(), p.min()) - 1, max(g.max(), p.max()) + 1]
    a.plot(lim, lim, "k--", lw=1); [a.axhline(v, color="gray", ls=":") for v in (0, 4)]; [a.axvline(v, color="gray", ls=":") for v in (0, 4)]
    r = np.corrcoef(g, p)[0, 1]; a.set_title(f"{SHORT[k]}   (r = {r:.3f})", fontweight="bold")
    a.set_xlabel("Ground-truth ANB (deg)"); a.set_ylabel("Predicted ANB (deg)")
    b = axs[1, j]; diff = p - g; md, sd = diff.mean(), diff.std()
    b.scatter((g + p) / 2, diff, s=8, alpha=.35, color=COL[k])
    for v, ls in ((md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")): b.axhline(v, color="k", ls=ls, lw=1)
    b.set_title(f"Bland-Altman: bias {md:+.2f}°, limits [{md-1.96*sd:.2f}, {md+1.96*sd:.2f}]°", fontsize=9)
    b.set_xlabel("Mean of GT and predicted ANB (deg)"); b.set_ylabel("Pred - GT (deg)")
fig.suptitle("ANB angle agreement (all seeds pooled; dotted = class boundaries 0° and 4°)", fontweight="bold")
savefig("fig7_anb_agreement")

# Fig 8 - seed stability
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, c in zip(axs, ("MRE (mm)", "ANB MAE (deg)", "Class Acc (%)")):
    for k in KEYS:
        d = per_seed[per_seed.key == k].sort_values("Seed")
        ax.plot(d.Seed, d[c], "o-", color=COL[k], label=SHORT[k], lw=2, ms=7)
    ax.set_xticks(sorted(per_seed.Seed.unique())); ax.set_xlabel("Seed"); ax.set_title(c, fontweight="bold")
axs[0].legend(); fig.suptitle("Seed-to-seed stability", fontweight="bold"); savefig("fig8_seed_stability")

# ------------------------------- EXCEL + TEXT --------------------------------
xls = f"{OUT_DIR}/FYP_comparison_tables.xlsx"
with pd.ExcelWriter(xls, engine="openpyxl") as w:
    summary.to_excel(w, sheet_name="Summary mean-std")
    per_seed.drop(columns="key").to_excel(w, sheet_name="Per seed", index=False)
    lm_mre.to_excel(w, sheet_name="Per landmark MRE")
    tests.to_excel(w, sheet_name="Paired tests (models)", index=False)
    lm_tests.to_excel(w, sheet_name="Paired tests (landmarks)", index=False)
    pcls.to_excel(w, sheet_name="Per-class P-R", index=False)
    bd.to_excel(w, sheet_name="Class boundary analysis", index=False)
    for k in KEYS: pd.DataFrame(cms[k], CLASSES, CLASSES).to_excel(w, sheet_name=f"CM {k}")
    for ws in w.book.worksheets:
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(48, max(10, max(len(str(c.value or "")) for c in col) + 2))

def best(c):
    s = mean[c]; return s.idxmin() if c in LOWER_BETTER else s.idxmax()
L = []; A = L.append
A("FYP RESULTS SUMMARY (TEST SET, mean ± std over seeds)\n" + "=" * 62)
A(summary[["MRE (mm)", "SDR@2mm (%)", "SDR@4mm (%)", "ANB MAE (deg)", "Class Acc (%)", "Macro-F1"]].to_string())
A("\nBEST MODEL PER METRIC")
for c in ["MRE (mm)", "SDR@2mm (%)", "SDR@2.5mm (%)", "SDR@3mm (%)", "SDR@4mm (%)", "ANB MAE (deg)", "Class Acc (%)", "Macro-F1"]:
    A(f"  {c:<16s}: {LONG[best(c)]}  ({mean.loc[best(c), c]:.3f})")
A("\nPAIRED TESTS (per-image, seed-averaged, Wilcoxon, Holm-corrected)")
A(tests.round(4).to_string(index=False))
A("\nINTERPRETATION RULES: mean_diff = A - B; for errors, negative means A is better.")
A("A model is 'significantly better' only when p_holm < 0.05 AND the bootstrap 95% CI excludes 0.")
A("\nCLASS-BOUNDARY ANALYSIS\n" + bd.round(2).to_string(index=False))
A("\nWORST LANDMARKS (MRE, mean of models): " + ", ".join(lm_mre.iloc[:, :3].mean(1).sort_values(ascending=False).head(5).index))
A("BEST LANDMARKS: " + ", ".join(lm_mre.iloc[:, :3].mean(1).sort_values().head(5).index))
open(f"{OUT_DIR}/report_summary.txt", "w").write("\n".join(L))
print("\n".join(L))

shutil.make_archive(f"{os.path.dirname(OUT_DIR) or '.'}/comparison_results", "zip", OUT_DIR)
print("\nSaved everything in:", OUT_DIR, "\nAlso zipped as comparison_results.zip next to it.")
Files found:
  Model 1: ResNet-34 U-Net (baseline)        seeds=[1, 2, 3]
  Model 2: ResNet-50 U-Net                   seeds=[1, 2, 3]
  Model 3: ResNet-34 U-Net + ANB loss        seeds=[1, 2, 3]

150 test images | 19 landmarks

FYP RESULTS SUMMARY (TEST SET, mean ± std over seeds)
==============================================================
                                          MRE (mm)      SDR@2mm (%)     SDR@4mm (%)  ANB MAE (deg)    Class Acc (%)       Macro-F1
Model 1: ResNet-34 U-Net (baseline)  1.845 ± 0.190   67.018 ± 5.288  90.363 ± 1.390  1.430 ± 0.257   70.889 ± 6.475  0.660 ± 0.105
Model 2: ResNet-50 U-Net             1.843 ± 0.558  67.064 ± 13.211  89.673 ± 6.166  1.549 ± 0.482  65.556 ± 12.098  0.575 ± 0.167
Model 3: ResNet-34 U-Net + ANB loss  1.839 ± 0.052   67.263 ± 1.953  90.363 ± 0.286  0.908 ± 0.036   83.111 ± 2.524  0.811 ± 0.032

BEST MODEL PER METRIC
  MRE (mm)        : Model 3: ResNet-34 U-Net + ANB loss  (1.839)
  SDR@2mm (%)     : Model 3: ResNet-34 U-Net + ANB loss  (67.263)
  SDR@2.5mm (%)   : Model 3: ResNet-34 U-Net + ANB loss  (76.281)
  SDR@3mm (%)     : Model 3: ResNet-34 U-Net + ANB loss  (82.596)
  SDR@4mm (%)     : Model 1: ResNet-34 U-Net (baseline)  (90.363)
  ANB MAE (deg)   : Model 3: ResNet-34 U-Net + ANB loss  (0.908)
  Class Acc (%)   : Model 3: ResNet-34 U-Net + ANB loss  (83.111)
  Macro-F1        : Model 3: ResNet-34 U-Net + ANB loss  (0.811)

PAIRED TESTS (per-image, seed-averaged, Wilcoxon, Holm-corrected)
           A                 B              Metric  mean_A  mean_B  mean_diff_A_minus_B  CI95_low  CI95_high  p_raw  p_holm  significant (Holm p<0.05)
M1 ResNet-34      M2 ResNet-50            MRE (mm)  1.8453  1.8427               0.0027   -0.0259     0.0318 0.8460  1.0000                      False
M1 ResNet-34      M2 ResNet-50 ANB abs error (deg)  1.4299  1.5491              -0.1192   -0.2173    -0.0195 0.0222  0.0890                      False
M1 ResNet-34      M2 ResNet-50   Class correctness  0.7089  0.6556               0.0533    0.0111     0.0956 0.0012  0.0061                       True
M1 ResNet-34 M3 R34 + ANB loss            MRE (mm)  1.8453  1.8391               0.0063   -0.0143     0.0279 0.8168  1.0000                      False
M1 ResNet-34 M3 R34 + ANB loss ANB abs error (deg)  1.4299  0.9083               0.5216    0.3924     0.6566 0.0000  0.0000                       True
M1 ResNet-34 M3 R34 + ANB loss   Class correctness  0.7089  0.8311              -0.1222   -0.1733    -0.0711 0.0001  0.0004                       True
M2 ResNet-50 M3 R34 + ANB loss            MRE (mm)  1.8427  1.8391               0.0036   -0.0256     0.0329 0.4490  1.0000                      False
M2 ResNet-50 M3 R34 + ANB loss ANB abs error (deg)  1.5491  0.9083               0.6408    0.5338     0.7514 0.0000  0.0000                       True
M2 ResNet-50 M3 R34 + ANB loss   Class correctness  0.6556  0.8311              -0.1756   -0.2245    -0.1244 0.0000  0.0000                       True

INTERPRETATION RULES: mean_diff = A - B; for errors, negative means A is better.
A model is 'significantly better' only when p_holm < 0.05 AND the bootstrap 95% CI excludes 0.

CLASS-BOUNDARY ANALYSIS
            Model  Misclassified (all seeds)  of which GT ANB within 1 deg of a class boundary  % of errors near boundary  Error rate on near-boundary cases (%)
     M1 ResNet-34                        131                                                80                      61.07                                  49.38
     M2 ResNet-50                        155                                                84                      54.19                                  51.85
M3 R34 + ANB loss                         76                                                58                      76.32                                  35.80

WORST LANDMARKS (MRE, mean of models): Gonion, Articulare, Orbitale, Lower_incisor_tip, Porion
BEST LANDMARKS: Gnathion, Menton, Pogonion, Nasion, Supramentale_B

Saved everything in: /kaggle/working/comparison_results 
Also zipped as comparison_results.zip next to it.
