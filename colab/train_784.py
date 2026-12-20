# ============================================================================
# train_784.py -- train the 784-256-10 SNN and ANN for the Nexys A7 and export
#                 every file the Verilog and the testbenches need.
#
# Google Colab:
#   Runtime -> Change runtime type -> T4 GPU, upload this file, then run
#       !python train_784.py
#   (about 10-15 min on a T4 GPU). Download out784.zip at the end.
#
# DATA (both networks use exactly the same images)
#   MNIST 28x28      : 55,000 train / 5,000 validation / 10,000 test
#   sklearn digits   : 8x8 images enlarged to 20x20 and centred in 28x28
#                      (same layout as MNIST), split 70% / 10% / 20%
#   Validation images are used ONLY to choose the early-exit setting.
#
# NUMBER FORMATS (8-bit weights, everything integer on the FPGA)
#   SNN : W1 int8 /256 (threshold 1.0 = 256), b1 int16 /256
#         W2 int8 /64,  b2 int16 /64,  leak V -= V>>>3, soft reset
#   ANN : W1 int8 /256, b1 int32 /2^16, hidden = clamp(acc1 >>> 11, 0, 255) /32
#         W2 int8 /32,  b2 int32 /2^10, digit = argmax(acc2)
#
# The accuracy printed at the end comes from BIT-EXACT integer copies of the
# Verilog cores, so it is what the FPGA will give.
# ============================================================================
import os, sys, time, json, zipfile, gzip, urllib.request
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

OUT        = os.environ.get("OUT", "out784")
EPOCHS_SNN = int(os.environ.get("EPOCHS_SNN", 40))
EPOCHS_ANN = int(os.environ.get("EPOCHS_ANN", 40))
BATCH      = 256
N_TB       = 1000                     # images in the hardware testbench files
SEED       = 0

NPIX, NHID, NOUT, T = 784, 256, 10, 32
ROWS       = NPIX // 16               # 49 rows of 16 pixels (128 bits)
# SNN fixed point
S1, S2     = 8, 6                     # W1 scale 2^8 (VTH = 256), W2 scale 2^6
VTH        = 1 << S1
# ANN fixed point
A1, A2, HS = 8, 5, 5                  # W1 /2^8, W2 /2^5, hidden /2^5
SH         = 8 + A1 - HS              # = 11, right shift after layer 1
ANN_LANES  = 32                       # DSP lanes in ann_core.v

torch.manual_seed(SEED); np.random.seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(max(1, os.cpu_count() or 1))
os.makedirs(OUT, exist_ok=True)
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)

# ============================================================================
# 1. Data
# ============================================================================
def load_mnist():
    p = os.environ.get("MNIST_NPZ")
    if p and os.path.exists(p):
        d = np.load(p); return d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    try:
        from tensorflow.keras.datasets import mnist
        (a, b), (c, d) = mnist.load_data(); return a, b, c, d
    except Exception:
        pass
    base = "https://raw.githubusercontent.com/fgnt/mnist/master/"
    def get(f, off):
        if not os.path.exists(f):
            urllib.request.urlretrieve(base + f, f)
        return np.frombuffer(gzip.open(f).read(), np.uint8, offset=off)
    a = get("train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    b = get("train-labels-idx1-ubyte.gz", 8)
    c = get("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    d = get("t10k-labels-idx1-ubyte.gz", 8)
    return a, b, c, d

def sklearn_28():
    """8x8 sklearn digits -> 20x20 (bilinear) -> centred in 28x28, 0..255"""
    from sklearn.datasets import load_digits
    from PIL import Image
    D = load_digits()
    out = np.zeros((len(D.images), 28, 28), np.uint8)
    for k, im in enumerate(D.images):
        a = Image.fromarray(np.round(im * 255 / 16).astype(np.uint8))
        out[k, 4:24, 4:24] = np.asarray(a.resize((20, 20), Image.BILINEAR))
    return out, D.target.astype(np.uint8)

def build_data():
    xtr, ytr, xte, yte = load_mnist()
    xs, ys = sklearn_28()
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(xs))
    i_tr, i_te = train_test_split(idx, test_size=0.2, stratify=ys, random_state=SEED)
    i_tr, i_va = train_test_split(i_tr, test_size=0.125, stratify=ys[i_tr], random_state=SEED)
    f = lambda x: x.reshape(len(x), NPIX).astype(np.uint8)
    D = {
        "train": (np.concatenate([f(xtr[:55000]), f(xs[i_tr])]), np.concatenate([ytr[:55000], ys[i_tr]]),
                  np.concatenate([np.zeros(55000, int), np.ones(len(i_tr), int)])),
        "val":   (np.concatenate([f(xtr[55000:]), f(xs[i_va])]), np.concatenate([ytr[55000:], ys[i_va]]),
                  np.concatenate([np.zeros(5000, int), np.ones(len(i_va), int)])),
        "test":  (np.concatenate([f(xte), f(xs[i_te])]), np.concatenate([yte, ys[i_te]]),
                  np.concatenate([np.zeros(len(xte), int), np.ones(len(i_te), int)])),
    }
    for k, (x, y, s) in D.items():
        log(f"{k:5s}: {len(x):6d} images  (MNIST {np.sum(s == 0)}, sklearn {np.sum(s == 1)})")
    return D

def shift_aug(x):
    """random shift of up to 2 pixels (digits have an empty border)"""
    B = x.shape[0]; x = x.view(B, 28, 28)
    dy, dx = np.random.randint(-2, 3, 2)
    return torch.roll(x, shifts=(int(dy), int(dx)), dims=(1, 2)).reshape(B, NPIX)

# ============================================================================
# 2. Fake quantisation (straight-through) and the two models
# ============================================================================
def fq(w, scale, lo, hi):
    wq = torch.clamp(torch.round(w * scale), lo, hi) / scale
    return w + (wq - w).detach()

class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v); return (v >= 0).float()
    @staticmethod
    def backward(ctx, g):
        v, = ctx.saved_tensors; return g / (1 + 10 * v.abs()) ** 2

class SNN(nn.Module):
    """float copy of snn_core: delta-sigma encoder, LIF hidden, integrate output"""
    def __init__(self):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(NPIX, NHID) * 0.03)
        self.b1 = nn.Parameter(torch.zeros(NHID))
        self.W2 = nn.Parameter(torch.randn(NHID, NOUT) * 0.2)
        self.b2 = nn.Parameter(torch.zeros(NOUT))
        self.temp = nn.Parameter(torch.tensor(2.0))           # training only
    def q(self):
        return (fq(self.W1, 2 ** S1, -128, 127), fq(self.b1, 2 ** S1, -32768, 32767),
                fq(self.W2, 2 ** S2, -128, 127), fq(self.b2, 2 ** S2, -32768, 32767))
    def forward(self, x, prefix=(8,)):
        W1, b1, W2, b2 = self.q()
        B = x.shape[0]
        acc = torch.zeros(B, NPIX, device=x.device)
        V = torch.zeros(B, NHID, device=x.device)
        out = torch.zeros(B, NOUT, device=x.device); part = {}
        for t in range(T):
            acc = acc + x; s = (acc >= 256).float(); acc = acc - 256 * s
            V = V - V / 8 + b1 + s @ W1
            h = Spike.apply(V - 1.0)
            V = V - h
            out = out + b2 + h @ W2
            if t + 1 in prefix: part[t + 1] = out
        return out, part
    def clamp_(self):
        with torch.no_grad():
            self.W1.clamp_(-128 / 2 ** S1, 127 / 2 ** S1); self.W2.clamp_(-128 / 2 ** S2, 127 / 2 ** S2)

class ANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(NPIX, NHID); self.fc2 = nn.Linear(NHID, NOUT)
    def forward(self, x):                                     # x = pixel (0..255)
        x = x / 256.0
        W1 = fq(self.fc1.weight, 2 ** A1, -128, 127); b1 = fq(self.fc1.bias, 2 ** (8 + A1), -2 ** 31, 2 ** 31 - 1)
        W2 = fq(self.fc2.weight, 2 ** A2, -128, 127); b2 = fq(self.fc2.bias, 2 ** (HS + A2), -2 ** 31, 2 ** 31 - 1)
        h = F.relu(F.linear(x, W1, b1))
        hq = torch.clamp(torch.floor(h * 2 ** HS), 0, 255) / 2 ** HS
        h = h + (hq - h).detach()
        return F.linear(h, W2, b2)
    def clamp_(self):
        with torch.no_grad():
            self.fc1.weight.clamp_(-128 / 2 ** A1, 127 / 2 ** A1); self.fc2.weight.clamp_(-128 / 2 ** A2, 127 / 2 ** A2)

def train(net, D, epochs, lr, snn):
    X = torch.tensor(D["train"][0], dtype=torch.float32); Y = torch.tensor(D["train"][1], dtype=torch.long)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(X)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n); tot = cor = 0; t0 = time.time()
        for k in range(0, n, BATCH):
            idx = perm[k:k + BATCH]
            xb, yb = shift_aug(X[idx]).to(dev), Y[idx].to(dev)
            if snn:
                out, part = net(xb)
                loss = F.cross_entropy(net.temp * out / T, yb) + 0.5 * F.cross_entropy(net.temp * part[8] / 8, yb)
            else:
                out = net(xb); loss = F.cross_entropy(out, yb)
            opt.zero_grad(); loss.backward(); opt.step(); net.clamp_()
            cor += (out.argmax(1) == yb).sum().item(); tot += len(idx)
        sched.step()
        log(f"  epoch {ep+1:2d}/{epochs}  train acc {cor/tot*100:6.2f}%  ({time.time()-t0:.0f}s)")
    return net

# ============================================================================
# 3. Bit-exact integer models of the Verilog cores
# ============================================================================
def to_int(t, scale, lo, hi):
    return np.clip(np.round(t.detach().cpu().numpy() * scale), lo, hi).astype(np.int64)

def snn_hw(X, W1, B1, W2, B2, chunk=2000):
    """runs all 32 steps; returns per-step argmax, margin (best-second),
       input spikes and hidden spikes per step"""
    N = len(X); am = np.zeros((N, T), np.int64); mg = np.zeros((N, T), np.int64)
    nin = np.zeros((N, T), np.int64); nhd = np.zeros((N, T), np.int64)
    W1f, W2f = W1.astype(np.float64), W2.astype(np.float64)
    vmax = 0; omax = 0
    for c in range(0, N, chunk):
        x = X[c:c + chunk].astype(np.int64); n = len(x)
        eacc = np.zeros_like(x); Vh = np.zeros((n, NHID), np.int64); Vo = np.zeros((n, NOUT), np.int64)
        for t in range(T):
            e = eacc + x; s = e >= 256; eacc = np.where(s, e - 256, e)
            V = Vh - (Vh >> 3) + B1 + (s.astype(np.float64) @ W1f).astype(np.int64)
            vmax = max(vmax, np.abs(V).max())
            h = V >= VTH; Vh = np.where(h, V - VTH, V)
            Vo = Vo + B2 + (h.astype(np.float64) @ W2f).astype(np.int64)
            omax = max(omax, np.abs(Vo).max())
            top = np.sort(Vo, 1)
            am[c:c + n, t] = Vo.argmax(1); mg[c:c + n, t] = top[:, -1] - top[:, -2]
            nin[c:c + n, t] = s.sum(1); nhd[c:c + n, t] = h.sum(1)
    assert vmax < 2 ** 19 and omax < 2 ** 23, f"membrane overflow {vmax} {omax}"
    return dict(am=am, mg=mg, nin=nin, nhd=nhd, vmax=int(vmax), omax=int(omax))

def early_exit(R, min_t, margin):
    """stop after step t (1-based) if t >= min_t, t < T and margin >= M"""
    N = len(R["am"]); steps = np.full(N, T)
    ok = (R["mg"] >= margin); ok[:, :min_t - 1] = False; ok[:, T - 1] = False
    any_ = ok.any(1); steps[any_] = ok[any_].argmax(1) + 1
    pred = R["am"][np.arange(N), steps - 1]
    return pred, steps

def ann_hw(X, W1, B1, W2, B2):
    acc1 = (X.astype(np.float64) @ W1.astype(np.float64)).astype(np.int64) + B1
    assert np.abs(acc1).max() < 2 ** 31
    h = np.clip(acc1 >> SH, 0, 255)
    acc2 = (h.astype(np.float64) @ W2.astype(np.float64)).astype(np.int64) + B2
    assert np.abs(acc2).max() < 2 ** 31
    return acc2.argmax(1), h

# ---------------------------------------------------------------------------
# Cycle models (checked against the Verilog simulations, see README)
# ---------------------------------------------------------------------------
# Cycle models -- checked cycle-for-cycle against the Verilog (Verilator,
# 1000 images): busy cycles from the cycle after 'start' to 'done'.
ENC_CYC, FIRE_CYC, END_CYC, ARG_CYC, DONE_CYC = 50, 1, 1, 11, 1
def snn_fast_cycles(R, steps, event=True, ee_eval=None):
    """busy cycles of snn_core_fast for each image.
       ee_eval(t) -> True when the argmax/early-exit check runs after step t"""
    N = len(steps); cyc = np.full(N, DONE_CYC)
    for t in range(1, T + 1):
        live = steps >= t
        nin, nhd = R["nin"][:, t - 1], R["nhd"][:, t - 1]
        l1 = np.where(nin > 0, nin + 5, 1) if event else NPIX + 4      # 5-stage spike pipeline
        l2 = np.where(nhd > 0, nhd + 5, 1) if event else NHID + 4
        per = ENC_CYC + l1 + FIRE_CYC + l2 + END_CYC + (ARG_CYC if ee_eval(t) else 0)
        cyc = cyc + np.where(live, per, 0)
    return cyc

# baseline (snn_core_base.v): fixed, does not depend on the image
BASE_CYC = DONE_CYC + T * ((NPIX + 1) + NHID * (NPIX + 2) + NOUT * (NHID + 2) + END_CYC) + ARG_CYC
# ANN (ann_core.v): 8 groups x (784 + 4) + layer 2 (256 + 4) + argmax
ANN_CYC  = DONE_CYC + (NHID // ANN_LANES) * (NPIX + 4) + (NHID + 4) + ARG_CYC

# ============================================================================
# 4. Export helpers
# ============================================================================
def hexrow(vals, bits):
    """lane 0 in the least significant bits"""
    v = 0
    for k, x in enumerate(vals):
        v |= (int(x) & ((1 << bits) - 1)) << (bits * k)
    return f"{v:0{len(vals) * bits // 4}x}\n"

def wfile(name, lines):
    with open(os.path.join(OUT, name), "w") as f: f.writelines(lines)

def acc_str(pred, y, src):
    m0, m1 = src == 0, src == 1
    return (f"all {np.mean(pred == y)*100:6.2f}%   MNIST {np.mean(pred[m0] == y[m0])*100:6.2f}%   "
            f"sklearn {np.mean(pred[m1] == y[m1])*100:6.2f}%")

# ============================================================================
def main():
    t_start = time.time()
    log(f"device: {dev}")
    D = build_data()
    Xte, yte, ste = D["test"]; Xva, yva, sva = D["val"]

    # ---------------- SNN ----------------
    LOAD = os.environ.get("LOAD_MODELS")          # re-export without training
    if LOAD:
        ck = torch.load(LOAD, map_location=dev)
        snn = SNN().to(dev); snn.load_state_dict(ck["snn"])
        log(f"\n=== SNN loaded from {LOAD} ===")
    else:
        log(f"\n=== SNN 784-256-10 training ({EPOCHS_SNN} epochs) ===")
        snn = train(SNN().to(dev), D, EPOCHS_SNN, 2e-3, True)
    W1 = to_int(snn.W1, 2 ** S1, -128, 127); B1 = to_int(snn.b1, 2 ** S1, -32768, 32767)
    W2 = to_int(snn.W2, 2 ** S2, -128, 127); B2 = to_int(snn.b2, 2 ** S2, -32768, 32767)

    Rva = snn_hw(Xva, W1, B1, W2, B2)
    Rte = snn_hw(Xte, W1, B1, W2, B2)
    p32 = Rte["am"][:, T - 1]; acc32_va = np.mean(Rva["am"][:, T - 1] == yva)

    # choose the early-exit setting on VALIDATION images only
    best = None
    for min_t in range(2, 13):
        for m_real in (0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16):
            M = int(m_real * 2 ** S2)
            pv, sv = early_exit(Rva, min_t, M)
            if np.mean(pv == yva) >= acc32_va - 0.001:
                if best is None or sv.mean() < best[2]:
                    best = (min_t, M, sv.mean())
    EE_MIN_T, EE_MARGIN = best[0], best[1]
    pee, kee = early_exit(Rte, EE_MIN_T, EE_MARGIN)

    log("\nSNN accuracy (bit-exact FPGA model, test images):")
    log("  32 steps          : " + acc_str(p32, yte, ste))
    log(f"  early exit        : " + acc_str(pee, yte, ste))
    log(f"  early exit setting: min {EE_MIN_T} steps, margin {EE_MARGIN} (= {EE_MARGIN / 2**S2:.2f}), "
        f"chosen on {len(yva)} validation images")
    log(f"  average steps {kee.mean():.2f} of {T}; stop at <= 8 steps: {np.mean(kee <= 8)*100:.1f}%")
    for fixed in (4, 8, 16):
        log(f"  fixed {fixed:2d} steps    : " + acc_str(Rte["am"][:, fixed - 1], yte, ste))
    nin_avg = Rte["nin"].mean(); nhd_avg = Rte["nhd"].mean()
    log(f"  spikes per step: inputs {nin_avg:.1f} of {NPIX} ({100*nin_avg/NPIX:.1f}%), "
        f"hidden {nhd_avg:.1f} of {NHID} ({100*nhd_avg/NHID:.1f}%)")
    log(f"  largest |V| hidden {Rte['vmax']} (20-bit ok), output {Rte['omax']} (24-bit ok)")

    # cycles for the ablation (same 32 steps unless early exit is on)
    k32 = np.full(len(yte), T)
    last = lambda t: t == T
    eecheck = lambda t: (t >= EE_MIN_T) or t == T
    cyc = {
        "base"        : np.full(len(yte), BASE_CYC),
        "P"           : snn_fast_cycles(Rte, k32, event=False, ee_eval=last),
        "P+E"         : snn_fast_cycles(Rte, k32, event=True, ee_eval=last),
        "P+E+M"       : snn_fast_cycles(Rte, k32, event=True, ee_eval=last),
        "P+E+M+EE"    : snn_fast_cycles(Rte, kee, event=True, ee_eval=eecheck),
    }
    log("\nSNN cycles per image (test set average, 100 MHz):")
    for k, v in cyc.items():
        log(f"  {k:10s}: {v.mean():12.1f} cycles = {v.mean()/100:10.2f} us")

    # ---------------- ANN ----------------
    if LOAD:
        ann = ANN().to(dev); ann.load_state_dict(ck["ann"])
        log(f"\n=== ANN loaded from {LOAD} ===")
    else:
        log(f"\n=== ANN 784-256-10 training ({EPOCHS_ANN} epochs) ===")
        ann = train(ANN().to(dev), D, EPOCHS_ANN, 2e-3, False)
    AW1 = to_int(ann.fc1.weight.t(), 2 ** A1, -128, 127); AB1 = to_int(ann.fc1.bias, 2 ** (8 + A1), -2 ** 31, 2 ** 31 - 1)
    AW2 = to_int(ann.fc2.weight.t(), 2 ** A2, -128, 127); AB2 = to_int(ann.fc2.bias, 2 ** (HS + A2), -2 ** 31, 2 ** 31 - 1)
    pann, _ = ann_hw(Xte, AW1, AB1, AW2, AB2)
    log("ANN accuracy (bit-exact FPGA model): " + acc_str(pann, yte, ste))
    log(f"ANN cycles per image: {ANN_CYC} = {ANN_CYC/100:.2f} us ({ANN_LANES} DSP lanes)")

    # ---------------- export ----------------
    log("\nwriting hex files ...")
    wfile("snn_w1.hex", [hexrow(W1[i], 8) for i in range(NPIX)])                  # 784 x 2048 bit
    wfile("snn_w2.hex", [hexrow(W2[j], 8) for j in range(NHID)])                  # 256 x 80 bit
    wfile("snn_b1.hex", [f"{int(v) & 0xFFFF:04x}\n" for v in B1])
    wfile("snn_b2.hex", [f"{int(v) & 0xFFFF:04x}\n" for v in B2])
    wfile("snn_w1_flat.hex", [f"{int(v) & 0xFF:02x}\n" for v in W1.ravel()])      # addr i*256+j
    wfile("snn_w2_flat.hex", [f"{int(v) & 0xFF:02x}\n" for v in W2.ravel()])      # addr j*10+k
    G = NHID // ANN_LANES
    wfile("ann_w1.hex", [hexrow(AW1[i, g * ANN_LANES:(g + 1) * ANN_LANES], 8)
                         for g in range(G) for i in range(NPIX)])                 # addr g*784+i
    wfile("ann_w2.hex", [hexrow(AW2[j], 8) for j in range(NHID)])
    wfile("ann_b1.hex", [f"{int(v) & 0xFFFFFFFF:08x}\n" for v in AB1])
    wfile("ann_b2.hex", [f"{int(v) & 0xFFFFFFFF:08x}\n" for v in AB2])
    with open(os.path.join(OUT, "snn_defs_trained.vh"), "w") as f:
        f.write(f"// written by train_784.py -- early-exit setting chosen on validation images\n"
                f"`define EE_MIN_T  {EE_MIN_T}\n`define EE_MARGIN {EE_MARGIN}\n")

    # testbench set: 900 MNIST + 100 sklearn test images
    tb = np.concatenate([np.where(ste == 0)[0][:900], np.where(ste == 1)[0][:100]])[:N_TB]
    wfile("tb_images.hex", [hexrow(Xte[n, r * 16:(r + 1) * 16], 8) for n in tb for r in range(ROWS)])
    wfile("tb_labels.hex", [f"{int(yte[n]):02x}\n" for n in tb])
    wfile("tb_snn_p32.hex", [f"{int(p32[n]):02x}\n" for n in tb])
    wfile("tb_snn_pee.hex", [f"{int(pee[n]):02x}\n" for n in tb])
    wfile("tb_snn_kee.hex", [f"{int(kee[n]):02x}\n" for n in tb])
    wfile("tb_snn_cyc.hex", [f"{int(cyc['P+E+M+EE'][n]):08x}\n" for n in tb])
    wfile("tb_snn_cyc32.hex", [f"{int(cyc['P+E'][n]):08x}\n" for n in tb])
    wfile("tb_snn_cycP.hex", [f"{int(cyc['P'][n]):08x}\n" for n in tb])
    wfile("tb_ann_pred.hex", [f"{int(pann[n]):02x}\n" for n in tb])
    # image preloaded in the UART buffer (testbench image 0) for BTNC / power runs
    wfile("preload_image.hex", [hexrow(Xte[tb[0], r * 16:(r + 1) * 16], 8) for r in range(ROWS)])
    # the same 1000 images for the board test (board_test.py): 784 bytes each
    with open(os.path.join(OUT, "board_test_images.bin"), "wb") as f:
        for n in tb: f.write(bytes(Xte[n].tolist()))
    wfile("board_test_labels.txt", [f"{int(yte[n])} {int(pee[n])} {int(pann[n])}\n" for n in tb])

    # Tera Term files: 784 raw bytes, pixel 0 first (row-major)
    os.makedirs(os.path.join(OUT, "teraterm"), exist_ok=True)
    pics = []
    for name, s in (("mnist", 0), ("sklearn", 1)):
        for d in range(10):
            n = np.where((ste == s) & (yte == d))[0][0]
            with open(os.path.join(OUT, "teraterm", f"{name}_digit{d}.bin"), "wb") as f:
                f.write(bytes(Xte[n].tolist()))
            pics.append((name, d, n))
    try:
        from PIL import Image
        sheet = Image.new("L", (10 * 30, 2 * 30), 0)
        for k, (name, d, n) in enumerate(pics):
            sheet.paste(Image.fromarray(Xte[n].reshape(28, 28)), ((k % 10) * 30 + 1, (k // 10) * 30 + 1))
        sheet.resize((600, 120), Image.NEAREST).save(os.path.join(OUT, "teraterm", "preview.png"))
    except Exception:
        pass
    log("Tera Term files: " + ", ".join(f"{a}_digit{d}.bin -> SNN {pee[n]}, ANN {pann[n]}" for a, d, n in pics))

    # results
    res = dict(
        test_images=int(len(yte)), mnist_test=int(np.sum(ste == 0)), sklearn_test=int(np.sum(ste == 1)),
        snn_acc32=float(np.mean(p32 == yte)), snn_accEE=float(np.mean(pee == yte)),
        snn_acc32_mnist=float(np.mean(p32[ste == 0] == yte[ste == 0])),
        snn_accEE_mnist=float(np.mean(pee[ste == 0] == yte[ste == 0])),
        snn_acc32_sklearn=float(np.mean(p32[ste == 1] == yte[ste == 1])),
        snn_accEE_sklearn=float(np.mean(pee[ste == 1] == yte[ste == 1])),
        snn_fixed={str(f): float(np.mean(Rte["am"][:, f - 1] == yte)) for f in (4, 8, 16, 32)},
        ee_min_t=EE_MIN_T, ee_margin=EE_MARGIN, avg_steps=float(kee.mean()),
        spikes_in=float(nin_avg), spikes_hid=float(nhd_avg),
        cycles={k: float(v.mean()) for k, v in cyc.items()},
        ann_acc=float(np.mean(pann == yte)),
        ann_acc_mnist=float(np.mean(pann[ste == 0] == yte[ste == 0])),
        ann_acc_sklearn=float(np.mean(pann[ste == 1] == yte[ste == 1])),
        ann_cycles=ANN_CYC, tb_images=int(len(tb)),
        tb_snn_correct=int(np.sum(pee[tb] == yte[tb])), tb_ann_correct=int(np.sum(pann[tb] == yte[tb])),
        tb_snn_avg_cycles=float(cyc["P+E+M+EE"][tb].mean()),
    )
    with open(os.path.join(OUT, "results.json"), "w") as f: json.dump(res, f, indent=1)
    log(f"\ntestbench set ({len(tb)} images): SNN {res['tb_snn_correct']} correct, "
        f"ANN {res['tb_ann_correct']} correct, SNN avg {res['tb_snn_avg_cycles']:.1f} cycles")
    log(f"total time {time.time()-t_start:.0f}s")
    with open(os.path.join(OUT, "results.txt"), "w") as f: f.write("\n".join(LOG) + "\n")
    torch.save({"snn": snn.state_dict(), "ann": ann.state_dict()}, os.path.join(OUT, "models.pt"))

    zp = OUT + ".zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(OUT):
            for fn in files:
                if fn != "models.pt":
                    p = os.path.join(root, fn); z.write(p, os.path.relpath(p, os.path.dirname(OUT) or "."))
    log(f"wrote {zp}")
    try:
        from google.colab import files; files.download(zp)
    except Exception:
        pass

if __name__ == "__main__":
    main()
