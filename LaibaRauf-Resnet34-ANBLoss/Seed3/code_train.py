#!/usr/bin/env python
# =============================================================================
# Model 3 (ANB loss): ResNet-34 encoder + U-Net decoder + 2D Soft-Argmax head
# Loss = Wing + heatmap MSE + differentiable ANB-angle L1 loss
# Cephalometric landmark detection on Aariz (19 landmarks, Senior Orthodontist)
# Seed 1 | Kaggle T4 GPU | PyTorch + AMP
# =============================================================================
import os, re, glob, json, math, time, random, warnings
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
SEED = 3
IMG = 512
EPOCHS = 80
BATCH = 8
LR = 3e-4
WD = 1e-4
SIGMA = 3.0            # Gaussian heatmap sigma (px @ 512)
W_COORD = 1.0          # Wing loss weight (coords, px @ 512)
W_HEAT = 100.0         # MSE heatmap weight
W_ANB = 0.5            # ANB-angle L1 loss weight (degrees)
NUM_WORKERS = 2
INPUT_ROOT = "/kaggle/input"
OUT_DIR = "/kaggle/working"
BEST_PATH = os.path.join(OUT_DIR, "best_resnet34_unet_anbloss_seed3.pth")
SDR_THRESH = [2.0, 2.5, 3.0, 4.0]
DEFAULT_PIXEL_SIZE = 0.1  # fallback mm/px only if CSV lookup fails

# 19 ISBI-style landmarks -> aliases for Aariz titles (normalised lowercase)
TARGETS = [
    ("Sella", ["sella", "s"]),
    ("Nasion", ["nasion", "n"]),
    ("Orbitale", ["orbitale", "or"]),
    ("Porion", ["porion", "po"]),
    ("Subspinale (A)", ["a point", "point a", "a-point", "subspinale", "a"]),
    ("Supramentale (B)", ["b point", "point b", "b-point", "supramentale", "b"]),
    ("Pogonion", ["pogonion", "pog"]),
    ("Menton", ["menton", "me"]),
    ("Gnathion", ["gnathion", "gn"]),
    ("Gonion", ["gonion", "go"]),
    ("Lower incisor tip", ["lower incisor tip", "lower incisal tip", "lower incisor edge", "li tip", "l1 tip"]),
    ("Upper incisor tip", ["upper incisor tip", "upper incisal tip", "upper incisor edge", "ui tip", "u1 tip"]),
    ("Upper lip", ["upper lip", "labrale superius", "ls", "ul"]),
    ("Lower lip", ["lower lip", "labrale inferius", "li", "ll"]),
    ("Subnasale", ["subnasale", "sn"]),
    ("Soft tissue pogonion", ["soft tissue pogonion", "soft pogonion", "pogonion soft tissue", "pog'", "st pogonion"]),
    ("Posterior nasal spine", ["posterior nasal spine", "pns"]),
    ("Anterior nasal spine", ["anterior nasal spine", "ans"]),
    ("Articulare", ["articulare", "ar"]),
]
LM_NAMES = [t[0] for t in TARGETS]
K = len(TARGETS)
IDX_S, IDX_N, IDX_A, IDX_B = 0, 1, 4, 5

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

seed_everything(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | torch {torch.__version__}")
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ----------------------------------------------------------------------------
# 1. Locate data
# ----------------------------------------------------------------------------
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

def print_pku_readme():
    print("\n" + "=" * 78 + "\nPKU readme.txt\n" + "=" * 78)
    found = False
    for p in glob.glob(os.path.join(INPUT_ROOT, "**", "*"), recursive=True):
        base = os.path.basename(p).lower()
        if base.startswith("readme") and base.endswith(".txt"):
            try:
                txt = open(p, "r", errors="ignore").read()
            except Exception:
                continue
            if "pku" in p.lower() or "7.bmp" in txt.lower():
                print(f"--- {p} ---\n{txt}\n")
                for ln in txt.splitlines():
                    if "7.bmp" in ln.lower():
                        print(f">>> 7.bmp NOTE: {ln.strip()}")
                found = True
    if not found:
        print("No PKU readme.txt found under", INPUT_ROOT)
    print("=" * 78 + "\n")

def inspect_inputs():
    print("\n" + "=" * 78 + "\n/kaggle/input inventory (Aariz / ISBI 2015 / PKU)\n" + "=" * 78)
    keys = [("Aariz", "aariz"), ("ISBI 2015", "isbi"), ("PKU", "pku")]
    stats, roots = {}, {}
    for dp, dn, fn in os.walk(INPUT_ROOT):
        low = dp.lower()
        label, kw = "Other", None
        for lab, k in keys:
            if k in low:
                label, kw = lab, k; break
        s = stats.setdefault(label, [0, 0, 0, 0])
        for f in fn:
            fl = f.lower()
            s[0] += fl.endswith(IMG_EXT); s[1] += fl.endswith(".json")
            s[2] += fl.endswith(".csv"); s[3] += fl.endswith(".txt")
        if kw and label not in roots:
            parts = dp.split(os.sep)
            idx = next(i for i, p in enumerate(parts) if kw in p.lower())
            roots[label] = os.sep.join(parts[:idx + 1])
    for lab in [k[0] for k in keys] + ["Other"]:
        if lab in stats:
            s = stats[lab]
            print(f"  {lab:<10s} images={s[0]:<6d} json={s[1]:<6d} csv={s[2]:<4d} txt={s[3]:<4d} root={roots.get(lab, '-')}")
        else:
            print(f"  {lab:<10s} not found")
    print("  Note: Model 3 trains/evaluates on Aariz only; ISBI 2015 and PKU are inspected, not used.")

def print_tree(root, max_depth=3):
    print(f"\nDirectory tree of {root} (depth<={max_depth}):")
    for dp, dn, fn in os.walk(root):
        depth = dp[len(root):].count(os.sep)
        dn.sort()
        if depth > max_depth:
            dn[:] = []; continue
        print(f"  {'  ' * depth}{os.path.basename(dp) or dp}/  ({len(fn)} files)")

def _pick_col(df, tokens):
    for t in tokens:
        for c in df.columns:
            if t in c.lower():
                return c
    return None

def parse_csv_annotations(csv_path):
    """Returns {image_stem: {norm_title: (x, y)}} for long or wide CSV landmark files."""
    df = pd.read_csv(csv_path)
    id_col = _pick_col(df, ["cephalogram", "image", "file", "name"]) or df.columns[0]
    out = {}
    lowcols = {c.lower().strip(): c for c in df.columns}
    if "x" in lowcols and "y" in lowcols:  # long format
        lm_col = _pick_col(df, ["title", "landmark", "symbol"])
        for _, r in df.iterrows():
            out.setdefault(stem(r[id_col]), {})[norm_title(r[lm_col])] = (float(r[lowcols["x"]]), float(r[lowcols["y"]]))
    else:  # wide format: <landmark>_x, <landmark>_y
        pairs = {}
        for c in df.columns:
            m = re.match(r"(.+?)[ _]?([xy])$", c.lower().strip())
            if m and c != id_col:
                pairs.setdefault(norm_title(m.group(1)), {})[m.group(2)] = c
        for _, r in df.iterrows():
            out[stem(r[id_col])] = {t: (float(r[v["x"]]), float(r[v["y"]])) for t, v in pairs.items() if "x" in v and "y" in v}
    return out

def find_aariz_root():
    for dp, dn, fn in os.walk(INPUT_ROOT):
        if any(f.lower() == "cephalogram_machine_mappings.csv" for f in fn):
            return dp
    for dp, dn, fn in os.walk(INPUT_ROOT):
        low = [d.lower() for d in dn]
        if "train" in low and ("valid" in low or "validation" in low) and "test" in low:
            return dp
    raise FileNotFoundError("Could not locate Aariz under /kaggle/input")

def find_csv(root):
    for dp, dn, fn in os.walk(root):
        for f in fn:
            if f.lower() == "cephalogram_machine_mappings.csv":
                return os.path.join(dp, f)
    for dp, dn, fn in os.walk(INPUT_ROOT):
        for f in fn:
            if f.lower() == "cephalogram_machine_mappings.csv":
                return os.path.join(dp, f)
    return None

def stem(s):
    return os.path.splitext(os.path.basename(str(s)))[0]

def find_split(root, aliases):
    for dp, dn, fn in os.walk(root):
        if os.path.basename(dp).lower() in aliases:
            return dp
    raise FileNotFoundError(f"Split folder {aliases} not found under {root}")

def locate_split_files(split_dir):
    # images
    img_dir = None
    for dp, dn, fn in os.walk(split_dir):
        if os.path.basename(dp).lower() == "cephalograms":
            img_dir = dp; break
    if img_dir is None:
        img_dir = split_dir
    imgs = sorted(p for p in glob.glob(os.path.join(img_dir, "**", "*"), recursive=True)
                  if p.lower().endswith(IMG_EXT))
    # senior orthodontist annotations
    ann = {}
    for dp, dn, fn in os.walk(split_dir):
        low = dp.lower()
        if "senior" in low and "landmark" in low:
            for f in fn:
                if f.lower().endswith(".json"):
                    ann[stem(f)] = os.path.join(dp, f)
    if not ann:
        for dp, dn, fn in os.walk(split_dir):
            if "senior" in dp.lower():
                for f in fn:
                    if f.lower().endswith(".json"):
                        ann[stem(f)] = os.path.join(dp, f)
    if not ann:  # CSV annotation fallback
        for dp, dn, fn in os.walk(split_dir):
            if "senior" in dp.lower() or "landmark" in dp.lower() or "annotation" in dp.lower():
                for f in fn:
                    if f.lower().endswith(".csv"):
                        try:
                            ann.update(parse_csv_annotations(os.path.join(dp, f)))
                        except Exception as e:
                            print("  CSV annotation parse failed:", f, type(e).__name__, e)
    return imgs, ann

def load_pixel_sizes(csv_path):
    if csv_path is None:
        print("WARNING: mapping CSV not found; using default pixel size", DEFAULT_PIXEL_SIZE)
        return {}
    df = pd.read_csv(csv_path)
    print(f"Mapping CSV: {csv_path}\n{df.head(3).to_string()}\nColumns: {list(df.columns)}")
    id_col = next((c for c in df.columns if "cephalogram" in c.lower()), None)
    if id_col is None:
        id_col = next((c for c in df.columns if "id" in c.lower() or "name" in c.lower() or "file" in c.lower()), df.columns[0])
    num = [c for c in df.columns if c != id_col and pd.api.types.is_numeric_dtype(df[c])]
    pref = [c for c in num if any(t in c.lower() for t in ("pixel", "spacing", "size", "mm"))]
    px_col = (pref or num)[0]
    print(f"Using id column '{id_col}' and pixel-size column '{px_col}' (mm/px)")
    mp = {stem(r[id_col]): float(r[px_col]) for _, r in df.iterrows()}
    v = np.array(list(mp.values()))
    print(f"Pixel size stats: min={v.min():.4f} median={np.median(v):.4f} max={v.max():.4f}")
    return mp

def norm_title(s):
    return re.sub(r"\s+", " ", str(s).lower().replace("_", " ").replace("-", " ").strip())

def parse_landmarks(path):
    d = json.load(open(path, "r"))
    items = d["landmarks"] if isinstance(d, dict) and "landmarks" in d else d
    out = {}
    for it in items:
        v = it.get("value", it)
        title = it.get("title", it.get("name", it.get("symbol", it.get("landmark_id", ""))))
        out[norm_title(title)] = (float(v["x"]), float(v["y"]))
        sym = it.get("symbol")
        if sym is not None:
            out.setdefault("sym:" + norm_title(sym), (float(v["x"]), float(v["y"])))
    return out

def resolve_landmarks(lm_dict, strict_titles):
    pts = []
    for name, aliases in TARGETS:
        hit = None
        for a in aliases:
            na = norm_title(a)
            if na in lm_dict and not na.startswith("sym:"):
                hit = lm_dict[na]; break
        if hit is None:
            for a in aliases:
                na = "sym:" + norm_title(a)
                if len(a) > 2 and na in lm_dict:
                    hit = lm_dict[na]; break
        if hit is None:
            raise KeyError(f"Landmark '{name}' not found. Available titles: {sorted(k for k in lm_dict if not k.startswith('sym:'))}")
        pts.append(hit)
    return np.array(pts, dtype=np.float32)

# ----------------------------------------------------------------------------
# 2. Preprocessing: aspect-preserving pad + resize, exact forward/inverse maps
# ----------------------------------------------------------------------------
def pad_resize_params(h, w):
    S = max(h, w)
    padx, pady = (S - w) // 2, (S - h) // 2
    return S, padx, pady

def fwd_coords(xy, S, padx, pady):
    out = xy.copy().astype(np.float64)
    out[..., 0] = (out[..., 0] + padx) * IMG / S
    out[..., 1] = (out[..., 1] + pady) * IMG / S
    return out.astype(np.float32)

def inv_coords(xy, S, padx, pady):
    out = xy.copy().astype(np.float64)
    out[..., 0] = out[..., 0] * S / IMG - padx
    out[..., 1] = out[..., 1] * S / IMG - pady
    return out

def preprocess_image(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise IOError(path)
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.shape[2] == 3 else im[..., 0]
    if im.dtype != np.uint8:
        im = im.astype(np.float32)
        im = (255 * (im - im.min()) / max(im.max() - im.min(), 1e-6)).astype(np.uint8)
    h, w = im.shape
    S, px, py = pad_resize_params(h, w)
    canvas = np.zeros((S, S), np.uint8)
    canvas[py:py + h, px:px + w] = im
    canvas = cv2.resize(canvas, (IMG, IMG), interpolation=cv2.INTER_AREA)
    return canvas, (h, w, S, px, py)

def load_split(name, split_dir, pix_map):
    imgs, ann = locate_split_files(split_dir)
    imgs = [p for p in imgs if stem(p) in ann]
    print(f"[{name}] {len(imgs)} images with Senior annotations ({split_dir})")
    def work(p):
        im, meta = preprocess_image(p)
        a = ann[stem(p)]
        lm = resolve_landmarks(parse_landmarks(a) if isinstance(a, str) else a, False)
        return im, meta, lm
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(work, imgs))
    ids = [stem(p) for p in imgs]
    X = np.stack([r[0] for r in res]).astype(np.uint8)
    meta = np.array([r[1] for r in res], dtype=np.int64)  # h,w,S,padx,pady
    gt_orig = np.stack([r[2] for r in res]).astype(np.float32)
    gt512 = np.stack([fwd_coords(gt_orig[i], *meta[i, 2:]) for i in range(len(ids))])
    pix = np.array([pix_map.get(i, DEFAULT_PIXEL_SIZE) for i in ids], dtype=np.float32)
    miss = sum(i not in pix_map for i in ids)
    if miss:
        print(f"  WARNING: {miss} images without CSV pixel size -> default {DEFAULT_PIXEL_SIZE}")
    return dict(ids=ids, X=X, meta=meta, gt_orig=gt_orig, gt512=gt512, pix=pix)

# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class CephDS(Dataset):
    def __init__(self, d, aug):
        self.X, self.Y, self.aug = d["X"], d["gt512"], aug
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        img, lm = self.X[i], self.Y[i].copy()
        if self.aug:
            ang = np.random.uniform(-8, 8)
            sc = np.random.uniform(0.9, 1.1)
            tx, ty = np.random.uniform(-0.05, 0.05, 2) * IMG
            M = cv2.getRotationMatrix2D((IMG / 2, IMG / 2), ang, sc)
            M[0, 2] += tx; M[1, 2] += ty
            img = cv2.warpAffine(img, M, (IMG, IMG), flags=cv2.INTER_LINEAR, borderValue=0)
            lm = (lm @ M[:, :2].T + M[:, 2]).astype(np.float32)
            a, b = np.random.uniform(0.8, 1.2), np.random.uniform(-20, 20)
            img = np.clip(img.astype(np.float32) * a + b, 0, 255)
            g = np.random.uniform(0.8, 1.25)
            img = (255.0 * (img / 255.0) ** g).astype(np.uint8)
        return torch.from_numpy(np.ascontiguousarray(img))[None], torch.from_numpy(lm)

def worker_init(wid):
    s = (torch.initial_seed() + wid) % (2 ** 32)
    np.random.seed(s); random.seed(s)

MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

def to_input(x_u8):
    x = x_u8.to(device, non_blocking=True).float() / 255.0
    x = x.repeat(1, 3, 1, 1)
    return (x - MEAN) / STD

# ----------------------------------------------------------------------------
# 3. Model: ResNet-34 encoder + U-Net decoder + soft-argmax
# ----------------------------------------------------------------------------
class ConvBlock(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBlock(i + skip, o)
    def forward(self, x, s=None):
        x = self.up(x)
        if s is not None:
            x = torch.cat([x, s], 1)
        return self.conv(x)

class SoftArgmax2D(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(1.0))
        r = torch.arange(size, dtype=torch.float32)
        self.register_buffer("xs", r.view(1, 1, 1, size))
        self.register_buffer("ys", r.view(1, 1, size, 1))
    def forward(self, logits):
        B, Kc, H, W = logits.shape
        p = F.softmax(logits.float().view(B, Kc, -1) * self.beta, dim=-1).view(B, Kc, H, W)
        x = (p * self.xs).sum((2, 3))
        y = (p * self.ys).sum((2, 3))
        return torch.stack([x, y], -1)

class ResNet34UNet(nn.Module):
    def __init__(self, n_lm=K, pretrained=True):
        super().__init__()
        try:
            w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            r = torchvision.models.resnet34(weights=w)
            print("ResNet-34: ImageNet-pretrained weights loaded." if pretrained else "ResNet-34: random init.")
        except Exception as e:
            print("Pretrained weights unavailable (", type(e).__name__, ") -> random init.")
            r = torchvision.models.resnet34(weights=None)
        self.conv1, self.bn1, self.relu, self.pool = r.conv1, r.bn1, r.relu, r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.u4 = Up(512, 256, 256)   # 16 -> 32
        self.u3 = Up(256, 128, 128)   # 32 -> 64
        self.u2 = Up(128, 64, 64)     # 64 -> 128
        self.u1 = Up(64, 64, 32)      # 128 -> 256
        self.u0 = Up(32, 0, 16)       # 256 -> 512
        self.head = nn.Conv2d(16, n_lm, 1)
        self.sam = SoftArgmax2D(IMG)
    def forward(self, x):
        x0 = self.relu(self.bn1(self.conv1(x)))   # 256, 64
        x1 = self.l1(self.pool(x0))               # 128, 64
        x2 = self.l2(x1)                          # 64, 128
        x3 = self.l3(x2)                          # 32, 256
        x4 = self.l4(x3)                          # 16, 512
        d = self.u4(x4, x3); d = self.u3(d, x2); d = self.u2(d, x1)
        d = self.u1(d, x0); d = self.u0(d)
        logits = self.head(d)
        return logits, self.sam(logits)

# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------
def wing_loss(pred, tgt, w=10.0, eps=2.0):
    d = (pred - tgt).abs()
    C = w - w * math.log(1 + w / eps)
    return torch.where(d < w, w * torch.log(1 + d / eps), d - C).mean()

def angle_at_torch(v, p1, p2):
    """Angle (deg) at vertex v between rays v->p1 and v->p2. Pure PyTorch, autograd-safe."""
    v, p1, p2 = v.float(), p1.float(), p2.float()
    a, b = p1 - v, p2 - v
    na = torch.linalg.norm(a, dim=-1) + 1e-6
    nb = torch.linalg.norm(b, dim=-1) + 1e-6
    cosv = (a * b).sum(-1) / (na * nb)
    cosv = torch.clamp(cosv, -1.0 + 1e-6, 1.0 - 1e-6)
    return torch.rad2deg(torch.acos(cosv))

def compute_anb_torch(lm):  # lm: (B,K,2) coords in 512x512 padded-square space; ANB = SNA - SNB
    lm = lm.float()
    S, N, A, B = lm[:, IDX_S], lm[:, IDX_N], lm[:, IDX_A], lm[:, IDX_B]
    return angle_at_torch(N, S, A) - angle_at_torch(N, S, B)

def anb_loss(pred_coords, gt_coords):
    return F.l1_loss(compute_anb_torch(pred_coords), compute_anb_torch(gt_coords))

def gaussian_heatmaps(coords, size=IMG, sigma=SIGMA):
    r = torch.arange(size, device=coords.device, dtype=torch.float32)
    gx = torch.exp(-((r.view(1, 1, -1) - coords[..., 0:1]) ** 2) / (2 * sigma ** 2))
    gy = torch.exp(-((r.view(1, 1, -1) - coords[..., 1:2]) ** 2) / (2 * sigma ** 2))
    return gy[:, :, :, None] * gx[:, :, None, :]

# ----------------------------------------------------------------------------
# 4. Metrics
# ----------------------------------------------------------------------------
def angle_at(v, p1, p2):
    a, b = p1 - v, p2 - v
    cosv = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosv, -1, 1)))

def compute_anb(lm):  # lm: (N,K,2) original pixels; ANB = SNA - SNB
    S, N, A, B = lm[:, IDX_S], lm[:, IDX_N], lm[:, IDX_A], lm[:, IDX_B]
    return angle_at(N, S, A) - angle_at(N, S, B)

def anb_class(anb):  # 0: Class I (0-4 deg), 1: Class II (>4), 2: Class III (<0)
    return np.where(anb > 4.0, 1, np.where(anb < 0.0, 2, 0))

@torch.no_grad()
def predict(model, d, bs=16):
    model.eval()
    out = []
    for i in range(0, len(d["X"]), bs):
        x = to_input(torch.from_numpy(d["X"][i:i + bs])[:, None])
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            _, c = model(x)
        out.append(c.float().cpu().numpy())
    return np.concatenate(out)

def evaluate(model, d):
    p512 = predict(model, d)
    p_orig = np.stack([inv_coords(p512[i], *d["meta"][i, 2:]) for i in range(len(p512))])
    dist_px = np.linalg.norm(p_orig - d["gt_orig"], axis=-1)       # (N,K)
    dist_mm = dist_px * d["pix"][:, None]
    anb_p, anb_g = compute_anb(p_orig), compute_anb(d["gt_orig"])
    res = dict(
        mre=float(dist_mm.mean()), std=float(dist_mm.std()),
        sdr={t: float((dist_mm <= t).mean() * 100) for t in SDR_THRESH},
        anb_mae=float(np.abs(anb_p - anb_g).mean()),
        f1=float(f1_score(anb_class(anb_g), anb_class(anb_p), average="macro", labels=[0, 1, 2])),
        f1_per=f1_score(anb_class(anb_g), anb_class(anb_p), average=None, labels=[0, 1, 2]),
        acc=float(accuracy_score(anb_class(anb_g), anb_class(anb_p))),
        cm=confusion_matrix(anb_class(anb_g), anb_class(anb_p), labels=[0, 1, 2]),
        per_lm_mre=dist_mm.mean(0),
    )
    extra = dict(pred512=p512, pred_orig=p_orig, dist_mm=dist_mm, anb_pred=anb_p, anb_gt=anb_g,
                 cls_gt=anb_class(anb_g), cls_pred=anb_class(anb_p))
    return res, extra

def save_npz(path, d, extra):
    np.savez_compressed(
        path, ids=np.array(d["ids"]), landmark_names=np.array(LM_NAMES),
        pred_512=extra["pred512"], pred_orig=extra["pred_orig"].astype(np.float32),
        gt_orig=d["gt_orig"], gt_512=d["gt512"], pixel_size_mm=d["pix"],
        orig_meta_h_w_S_padx_pady=d["meta"], dist_mm=extra["dist_mm"].astype(np.float32),
        anb_pred=extra["anb_pred"].astype(np.float32), anb_gt=extra["anb_gt"].astype(np.float32),
        class_gt=extra["cls_gt"], class_pred=extra["cls_pred"])
    print("Saved:", path)

# ----------------------------------------------------------------------------
# CSV export
# ----------------------------------------------------------------------------
CLASS_NAMES = ["Class I", "Class II", "Class III"]

def save_csv(path, d, extra):
    cols = {
        "image_id": d["ids"], "pixel_size_mm": d["pix"],
        "orig_h": d["meta"][:, 0], "orig_w": d["meta"][:, 1],
        "MRE_mm": extra["dist_mm"].mean(1),
        "anb_gt_deg": extra["anb_gt"], "anb_pred_deg": extra["anb_pred"],
        "anb_abs_err_deg": np.abs(extra["anb_gt"] - extra["anb_pred"]),
        "class_gt": [CLASS_NAMES[i] for i in extra["cls_gt"]],
        "class_pred": [CLASS_NAMES[i] for i in extra["cls_pred"]],
    }
    for k, nm in enumerate(LM_NAMES):
        tag = re.sub(r"[^A-Za-z0-9]+", "_", nm).strip("_")
        cols[f"{tag}_err_mm"] = extra["dist_mm"][:, k]
        cols[f"{tag}_pred_x"] = extra["pred_orig"][:, k, 0]
        cols[f"{tag}_pred_y"] = extra["pred_orig"][:, k, 1]
        cols[f"{tag}_gt_x"] = d["gt_orig"][:, k, 0]
        cols[f"{tag}_gt_y"] = d["gt_orig"][:, k, 1]
    pd.DataFrame(cols).to_csv(path, index=False)
    print("Saved:", path)

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    inspect_inputs()
    print_pku_readme()
    root = find_aariz_root()
    print("Aariz root:", root)
    print_tree(root, 3)
    pix_map = load_pixel_sizes(find_csv(root))
    dirs = {
        "train": find_split(root, ["train"]),
        "valid": find_split(root, ["valid", "val", "validation"]),
        "test": find_split(root, ["test"]),
    }
    t0 = time.time()
    data = {k: load_split(k, v, pix_map) for k, v in dirs.items()}
    for k, exp in (("train", 700), ("valid", 150), ("test", 150)):
        if len(data[k]["ids"]) != exp:
            print(f"WARNING: {k} has {len(data[k]['ids'])} images (expected {exp})")
    print(f"Data loaded in {time.time() - t0:.0f}s | landmarks: {K} | order: {LM_NAMES}")

    g = torch.Generator(); g.manual_seed(SEED)
    tr_loader = DataLoader(CephDS(data["train"], True), batch_size=BATCH, shuffle=True, drop_last=True,
                           num_workers=NUM_WORKERS, pin_memory=True, worker_init_fn=worker_init, generator=g)

    model = ResNet34UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_mre, best_ep = 1e9, -1
    print(f"\nTraining {EPOCHS} epochs | batch {BATCH} | AMP={use_amp}\n")
    for ep in range(1, EPOCHS + 1):
        model.train(); t1 = time.time(); run = {"loss": 0.0, "coord": 0.0, "heat": 0.0, "anb": 0.0}; n = 0
        for x_u8, lm in tr_loader:
            x = to_input(x_u8); lm = lm.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits, coords = model(x)
            with torch.cuda.amp.autocast(enabled=False):
                l_coord = wing_loss(coords.float(), lm)
                l_heat = F.mse_loss(torch.sigmoid(logits.float()), gaussian_heatmaps(lm))
                l_anb = anb_loss(coords.float(), lm.float())
                loss = W_COORD * l_coord + W_HEAT * l_heat + W_ANB * l_anb
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            run["loss"] += loss.item(); run["coord"] += l_coord.item(); run["heat"] += l_heat.item(); run["anb"] += l_anb.item(); n += 1
        sched.step()
        res, _ = evaluate(model, data["valid"])
        tag = ""
        if res["mre"] < best_mre:
            best_mre, best_ep = res["mre"], ep
            torch.save({"model": model.state_dict(), "epoch": ep, "val_mre_mm": res["mre"],
                        "val_anb_mae": res["anb_mae"], "seed": SEED, "landmarks": LM_NAMES}, BEST_PATH)
            tag = " *saved*"
        print(f"Ep {ep:03d}/{EPOCHS} | loss {run['loss']/n:.3f} (wing {run['coord']/n:.3f}, hm {run['heat']/n:.5f}, anb {run['anb']/n:.3f}) "
              f"| val MRE {res['mre']:.3f} mm | SDR2 {res['sdr'][2.0]:.1f}% | val ANB MAE {res['anb_mae']:.3f} deg "
              f"| lr {opt.param_groups[0]['lr']:.2e} | {time.time()-t1:.0f}s{tag}")

    # ---- Final evaluation with best checkpoint ----
    print(f"\nBest epoch: {best_ep} (val MRE {best_mre:.3f} mm). Loading {BEST_PATH}")
    ck = torch.load(BEST_PATH, map_location=device)
    model.load_state_dict(ck["model"])
    val_res, val_ex = evaluate(model, data["valid"])
    test_res, test_ex = evaluate(model, data["test"])
    save_npz(os.path.join(OUT_DIR, "val_predictions_resnet34_unet_anbloss_seed3.npz"), data["valid"], val_ex)
    save_npz(os.path.join(OUT_DIR, "test_predictions_resnet34_unet_anbloss_seed3.npz"), data["test"], test_ex)
    save_csv(os.path.join(OUT_DIR, "val_predictions_resnet34_unet_anbloss_seed3.csv"), data["valid"], val_ex)
    save_csv(os.path.join(OUT_DIR, "test_predictions_resnet34_unet_anbloss_seed3.csv"), data["test"], test_ex)

    def report(title, r):
        print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
        print(f"MRE (mm)        : {r['mre']:.4f} +/- {r['std']:.4f}")
        for t in SDR_THRESH:
            print(f"SDR @ {t:<3} mm   : {r['sdr'][t]:.2f}%")
        print(f"ANB MAE (deg)   : {r['anb_mae']:.4f}")
        print(f"Skeletal Class Accuracy: {r['acc'] * 100:.2f}%")
        print(f"Skeletal Class Macro-F1: {r['f1']:.4f}  (Class I/II/III F1: "
              f"{r['f1_per'][0]:.3f} / {r['f1_per'][1]:.3f} / {r['f1_per'][2]:.3f})")
        print("Confusion matrix (rows=GT, cols=Pred; I/II/III):")
        print(r["cm"])

    report("VALID (best checkpoint) - Model 3, ResNet-34 U-Net + ANB loss, seed 3", val_res)
    report("TEST - Model 3, ResNet-34 U-Net + ANB loss, seed 3", test_res)
    print("\nPer-landmark TEST MRE (mm):")
    for nme, v in zip(LM_NAMES, test_res["per_lm_mre"]):
        print(f"  {nme:<24s} {v:.3f}")
    print("\nOutputs in", OUT_DIR, ":", sorted(os.listdir(OUT_DIR)))

if __name__ == "__main__":
    main()
