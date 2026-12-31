"""CephVision AI: offline ensemble + confidence + referral (no training, no GPU)."""
import os, re, glob
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

SEARCH = os.environ.get("CEPH_DIR", "/kaggle/input")
OUT = os.environ.get("CEPH_OUT", "/kaggle/working")

# 1. Find prediction files
runs = {}  # (split, model, seed) -> path
for p in sorted(glob.glob(os.path.join(SEARCH, "**", "*.csv"), recursive=True)):
    m = re.match(r"(val|valid|test)_predictions_(.+)_seed(\d+)\.csv$", os.path.basename(p))
    if not m:
        continue
    key = ("test" if m[1] == "test" else "val", m[2], int(m[3]))
    if key in runs:
        raise SystemExit(f"Same run found twice, remove one:\n{runs[key]}\n{p}")
    runs[key] = p

models = sorted({k[1] for k in runs})
print(f"Found {len(runs)} files (expected 18). Models: {models}")
for k, p in sorted(runs.items()):
    print("  ", k, p)
for mod in models:
    for split in ("val", "test"):
        seeds = sorted(k[2] for k in runs if k[:2] == (split, mod))
        if seeds != [1, 2, 3]:
            raise SystemExit(f"{mod} / {split}: need seeds 1,2,3 but found {seeds}")
if len(models) != 3:
    raise SystemExit("Need exactly 3 models. Check the file names above.")


def angle(v, p1, p2):
    a, b = p1 - v, p2 - v
    c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def anb_of(pts, names):
    S, N, A, B = (pts[:, names.index(n)] for n in ("Sella", "Nasion", "Subspinale_A", "Supramentale_B"))
    return angle(N, S, A) - angle(N, S, B)


def cls(anb):  # 0 = Class I, 1 = Class II, 2 = Class III
    return np.where(anb > 4, 1, np.where(anb < 0, 2, 0))


def load(path):
    df = pd.read_csv(path).sort_values("image_id").reset_index(drop=True)
    names = [c[:-7] for c in df.columns if c.endswith("_pred_x")]
    xy = lambda kind: np.stack([df[[f"{n}_{kind}_x", f"{n}_{kind}_y"]].to_numpy(float) for n in names], 1)
    return df["image_id"].tolist(), names, df["pixel_size_mm"].to_numpy(float), xy("pred"), xy("gt")


def ensemble(split, members):
    data = [load(runs[(split, m, s)]) for m, s in members]
    ids, names, pix, _, gt = data[0]
    for d in data[1:]:
        assert d[0] == ids and d[1] == names, "Files have different images or landmarks"
        assert np.allclose(d[4], gt, atol=0.01), "Files have different expert points"
    P = np.stack([d[3] for d in data])          # (members, images, landmarks, 2)
    for i in range(len(P)):
        for j in range(i):
            if np.allclose(P[i], P[j]):
                raise SystemExit(f"{members[i]} and {members[j]} are identical: same file copied?")
    mean = P.mean(0)
    anb, anb_gt = anb_of(mean, names), anb_of(gt, names)
    each = np.stack([anb_of(p, names) for p in P])
    margin = np.minimum(np.abs(anb), np.abs(anb - 4))
    spread = each.std(0)
    return pd.DataFrame({
        "image_id": ids, "anb_gt": anb_gt, "anb_pred": anb,
        "class_gt": cls(anb_gt), "class_pred": cls(anb),
        "mre_mm": (np.linalg.norm(mean - gt, axis=-1) * pix[:, None]).mean(1),
        "margin": margin, "spread": spread,
        "landmark_disagreement_mm": (np.linalg.norm(P - mean, axis=-1).mean((0, 2)) * pix),
        "votes": (cls(each) == cls(anb)).sum(0),
        "z": margin / (spread + 0.25),
    })


def scores(d):
    return dict(MRE_mm=d.mre_mm.mean(), ANB_MAE=(d.anb_pred - d.anb_gt).abs().mean(),
                accuracy=100 * accuracy_score(d.class_gt, d.class_pred),
                macro_F1=f1_score(d.class_gt, d.class_pred, average="macro", labels=[0, 1, 2]))


def choose_tau(v):
    """Coverage >= 50%. If accuracy >= 90% is possible take the largest coverage, else the best accuracy."""
    ok = (v.class_gt == v.class_pred).to_numpy()
    rows = [(t, (v.z >= t).mean(), ok[v.z >= t].mean()) for t in np.unique(v.z)]
    rows = [r for r in rows if r[1] >= 0.5]
    good = [r for r in rows if r[2] >= 0.9]
    return max(good, key=lambda r: r[1]) if good else max(rows, key=lambda r: (r[2], r[1]))


# 2. Single runs: mean +/- SD over seeds (test)
print("\n=== Single runs on TEST (mean +/- SD of 3 seeds) ===")
for mod in models:
    t = pd.DataFrame([scores(ensemble("test", [(mod, s)])) for s in (1, 2, 3)])
    print(mod, " | ".join(f"{c} {t[c].mean():.3f} +/- {t[c].std():.3f}" for c in t))

# 3. Ensembles + referral
groups = {mod: [(mod, s) for s in (1, 2, 3)] for mod in models}
groups["all_nine"] = [(mod, s) for mod in models for s in (1, 2, 3)]
summary = []
for name, members in groups.items():
    v, t = ensemble("val", members), ensemble("test", members)
    tau, val_cov, val_acc = choose_tau(v)      # validation only
    keep = t.z >= tau
    ok = t.class_gt == t.class_pred
    t["decision"] = np.where(keep, "AI decides", "Refer to human")
    t.to_csv(os.path.join(OUT, f"referral_test_{name}.csv"), index=False)

    wrong = (v.class_gt != v.class_pred).astype(int)
    if wrong.nunique() == 2:
        signals = {"margin": -v.margin, "spread": v.spread, "landmark": v.landmark_disagreement_mm,
                   "votes": -v.votes, "z": -v.z}
        print(f"\n[{name}] validation AUROC for spotting wrong cases: " +
              ", ".join(f"{k} {roc_auc_score(wrong, s):.3f}" for k, s in signals.items()))

    summary.append({
        "ensemble": name, **scores(t), "tau": tau,
        "val_coverage_%": 100 * val_cov, "val_accepted_acc_%": 100 * val_acc,
        "val_target_met": val_acc >= 0.9,
        "test_coverage_%": 100 * keep.mean(), "test_referred_%": 100 * (~keep).mean(),
        "test_accepted_acc_%": 100 * ok[keep].mean(), "test_referred_acc_%": 100 * ok[~keep].mean(),
        "wrong_caught": f"{int((~ok & ~keep).sum())} of {int((~ok).sum())}",
    })

res = pd.DataFrame(summary)
res.to_csv(os.path.join(OUT, "referral_summary.csv"), index=False)
print("\n=== ENSEMBLE + REFERRAL RESULTS ===")
print(res.round(3).T.to_string())
