"""Experiment 22: quantisation-aware fine-tune of hdfyer-2x-s-r2 for the INT8 MediaTek NPU (HDFyer-Mobile, M4 follow-up).

Goal: the INT8 model on the tablet NPU should match the FP16 model more closely, especially thin dark lines and
near-black areas (M4: post-training INT8 = 38.6 dB / LPIPS 0.040 against the GPU FP16 output, worst on exam set D).

The INT8 model the app runs is unchanged in form: HDFyer-Mobile's export (v2raw: the network ending at its 12-channel
conv, pixel shuffle in the app) quantised by ai_edge_quantizer's static_wi8_ai8 and compiled for MT6989. QAT here only
changes the weights. The fake quantisation mirrors static_wi8_ai8:
  weights      int8, symmetric, per output channel (narrow range -127..127)
  activations  int8, asymmetric, per tensor, min/max range always including 0: the input and the output of every op
               the INT8 TFLite graph stores in int8 (conv, sigmoid, sub, mul, add, cat; SiLU as sigmoid then mul, as
               LiteRT lowers it); sigmoid outputs use TFLite's fixed int8 parameters (scale 1/256, zero point -128)
  the final 12-channel conv output is fake-quantised before the pixel shuffle (a permutation, so it is the same as
  v2raw's INT8 output tensor)
Activation ranges are calibrated on training patches before training and then kept fixed.

Loss: the r2 distillation loss (L1 + 0.5 edge-L1 vs the teacher, outputs clamped to [0, 1], as exp16/distill.py)
plus --r2-weight x L1 vs the r2 FP16 model's own output (so QAT does not drift from today's look). Starts from r2.

Stages:
  bank   cut training patches (112 input / 224 teacher answer, detail-weighted as distill.py) from the 548 training
         pages of data/training/v3 and data/teacher/ultrasharp-2x/training-v3; plus the 30 test pages for scoring.
         Never the exam pages.
  train  QAT fine-tune; a checkpoint every --ckpt-minutes (and at step 0, before any update).
  score  every checkpoint's fake-quant INT8 model on the 30 test pages, against the r2 FP16 output and the teacher
         (PSNR, mean |diff|); the best by PSNR vs r2 FP16 is copied to qat_best.pt.

    python experiments/exp22/qat.py bank  --out outputs/exp22                       # laptop, once
    python experiments/exp22/qat.py train --bank outputs/exp22/bank --out outputs/exp22/smoke --steps 50 --smoke
    python experiments/exp22/qat_job.py --smoke / --auto ...                         # the cloud run (vastrun)

Self-contained (torch, spandrel, opencv, numpy, tqdm) so it runs on a rented GPU as-is. Writes progress.json in the
working directory (the vastrun contract) when --progress is given.
"""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse, glob, json, math, shutil, sys, time, traceback, zipfile
import cv2, numpy as np
from tqdm import tqdm

P, J = 96, 8                 # training crop (input px) and jitter margin, as distill.py
PS = P + 2 * J               # stored patches: 112 input, 224 answer
STRIP, OVERLAP = 384, 32     # scoring: the app's strip height


# ---------------------------------------------------------------- progress (vastrun contract)
class Progress:
    def __init__(self, path):
        self.path, self.d = path, {"phase": "starting", "done": 0, "total": 0, "started": time.time()}
        self.save()

    def __call__(self, **kw):
        self.d.update(kw); self.save()

    def save(self):
        if not self.path:
            return
        self.d["updated"] = time.time()
        with open(self.path + ".tmp", "w") as f:
            json.dump(self.d, f)
        os.replace(self.path + ".tmp", self.path)


# ---------------------------------------------------------------- model
def load_r2(path, dev):
    """r2 through spandrel, folded once (as hdfyer.digest.model.fold_reparam: Conv3XC branches merged into eval_conv)."""
    from spandrel import ModelLoader
    d = ModelLoader().load_from_file(path)
    assert d.scale == 2
    m = d.model.float().eval().to(dev)
    for mod in m.modules():
        if hasattr(mod, "update_params") and hasattr(mod, "eval_conv"):
            mod.update_params()
            mod.update_params = lambda: None
        if hasattr(mod, "inplace"):
            mod.inplace = False
    return m


def fq_tensor(x, lo, hi):
    """int8 asymmetric per-tensor fake quant for range [lo, hi] (0 included)."""
    import torch
    lo = torch.clamp(lo, max=0.0); hi = torch.clamp(hi, min=0.0)
    scale = torch.clamp((hi - lo) / 255.0, min=1e-8)
    zp = torch.clamp(torch.round(-128 - lo / scale), -128, 127).to(torch.int32)
    return torch.fake_quantize_per_tensor_affine(x, scale.float(), zp, -128, 127)


def make_modules():
    import torch, torch.nn as nn, torch.nn.functional as F

    class ActFQ(nn.Module):
        """Activation fake quant with a min/max calibrated range (fixed: scale 1/256, zp -128 for sigmoid outputs)."""
        def __init__(self, fixed=False):
            super().__init__()
            self.fixed = fixed
            self.register_buffer("lo", torch.tensor(float("inf")))
            self.register_buffer("hi", torch.tensor(float("-inf")))
            self.calibrating = False
            self.enabled = True

        def forward(self, x):
            if self.fixed:
                return torch.fake_quantize_per_tensor_affine(x, 1.0 / 256, -128, -128, 127) if self.enabled else x
            if self.calibrating:
                with torch.no_grad():
                    self.lo.copy_(torch.minimum(self.lo, x.detach().min()))
                    self.hi.copy_(torch.maximum(self.hi, x.detach().max()))
                return x
            return fq_tensor(x, self.lo, self.hi) if self.enabled else x

    class QConv(nn.Conv2d):
        """Conv2d whose weight is fake-quantised int8 symmetric per output channel."""
        enabled = True

        def forward(self, x):
            w = self.weight
            if self.enabled:
                scale = (w.detach().abs().amax(dim=(1, 2, 3)) / 127.0).clamp_min(1e-12)
                zp = torch.zeros_like(scale, dtype=torch.int32)
                w = torch.fake_quantize_per_channel_affine(w, scale, zp, 0, -127, 127)
            return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)

    return ActFQ, QConv


def build_qat(model):
    """The folded model as an fx graph with fake quant inserted (see the module docstring). Returns the GraphModule;
    its parameter names are the original module paths, so its conv weights map back onto the model one to one."""
    import torch, torch.nn as nn, torch.fx as fx
    ActFQ, QConv = make_modules()
    gm = fx.symbolic_trace(model)
    g = gm.graph
    n_fq = [0]

    def add_fq(after, fixed=False):
        name = f"fq_{n_fq[0]}"; n_fq[0] += 1
        gm.add_submodule(name, ActFQ(fixed))
        with g.inserting_after(after):
            node = g.call_module(name, (after,))
        after.replace_all_uses_with(node, delete_user_cb=lambda u: u is not node)
        return node

    # SiLU -> sigmoid, mul (LiteRT lowers it to LOGISTIC + MUL, each with an int8 output)
    for node in list(g.nodes):
        if node.op == "call_module" and isinstance(gm.get_submodule(node.target), nn.SiLU):
            with g.inserting_before(node):
                s = g.call_function(torch.sigmoid, (node.args[0],))
                m = g.call_function(torch.mul, (node.args[0], s))
            node.replace_all_uses_with(m); g.erase_node(node)
    # convs -> QConv (same parameter names)
    for name, mod in list(gm.named_modules()):
        if type(mod) is nn.Conv2d:
            q = QConv(mod.in_channels, mod.out_channels, mod.kernel_size, mod.stride, mod.padding, mod.dilation,
                      mod.groups, mod.bias is not None, mod.padding_mode).to(mod.weight.device)
            q.load_state_dict(mod.state_dict())
            parent, _, leaf = name.rpartition(".")
            setattr(gm.get_submodule(parent) if parent else gm, leaf, q)
    quant_fns = {torch.sigmoid, torch.mul, torch.add, torch.sub, torch.cat, "add", "mul", "sub"}
    import operator
    quant_fns |= {operator.add, operator.mul, operator.sub, operator.truediv}
    for node in list(g.nodes):
        if node.op == "placeholder":
            add_fq(node)
        elif node.op == "call_module" and isinstance(gm.get_submodule(node.target), nn.Conv2d):
            add_fq(node)
        elif node.op == "call_module" and isinstance(gm.get_submodule(node.target), nn.PixelShuffle):
            pass  # a permutation of already-quantised values
        elif node.op in ("call_function", "call_method") and (node.target in quant_fns or node.target in ("sigmoid", "add", "mul", "sub")):
            fixed = node.target in (torch.sigmoid, "sigmoid")
            add_fq(node, fixed)
    g.lint(); gm.recompile()
    return gm


def act_fqs(gm):
    return [m for n, m in gm.named_modules() if n.startswith("fq_")]


def set_mode(gm, calibrating=False, enabled=True):
    ActFQ, QConv = make_modules()
    for n, m in gm.named_modules():
        if n.startswith("fq_"):
            m.calibrating, m.enabled = calibrating, enabled
        if type(m).__name__ == "QConv":
            m.enabled = enabled


def folded_state(gm):
    """The trained weights under their original module paths (no fake-quant buffers)."""
    return {k: v.detach().cpu() for k, v in gm.state_dict().items() if not k.startswith("fq_")}


# ---------------------------------------------------------------- data
def training_jobs(root):
    """(cbz path, entry, teacher png) for the training pages and the test pages, from the v3 manifest (exp16 layout)."""
    man = json.load(open(os.path.join(root, "data/training/v3/manifest.json")))
    stem = lambda n: os.path.splitext(os.path.basename(n))[0]
    def jobs(cbz, entries):
        return [(os.path.join(root, "data/training/v3", cbz), e["entry"],
                 os.path.join(root, "data/teacher/ultrasharp-2x/training-v3", e["series_label"], stem(e["cbz"]), stem(e["page"]) + ".png"))
                for e in entries]
    train = [j for cbz, es in man["train"].items() for j in jobs(cbz, es)]
    return train, jobs("test.cbz", man["test"])


def stage_bank(a):
    """Patch bank from the training pages (detail-weighted as distill.py: 80% detail, 15% flat, 5% blank), plus the
    30 test pages and their teacher answers for scoring. Never the exam pages."""
    sys.path.insert(0, os.path.join(a.root, "experiments", "exp16"))
    import distill as d
    train, test = training_jobs(a.root)
    assert len(train) == 548 and len(test) == 30, (len(train), len(test))
    out = os.path.join(a.out, "bank"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(22)
    cap = len(train) * a.patches_per_page
    LR = np.lib.format.open_memmap(os.path.join(out, "train_lr.part.npy"), "w+", np.uint8, (cap, PS, PS, 3))
    HR = np.lib.format.open_memmap(os.path.join(out, "train_hr.part.npy"), "w+", np.uint8, (cap, 2 * PS, 2 * PS, 3))
    k = 0
    by_cbz = {}
    for j in train:
        by_cbz.setdefault(j[0], []).append(j)
    for cbz, js in by_cbz.items():
        with zipfile.ZipFile(cbz) as z:
            for _, entry, png in tqdm(js, desc=f"bank <- {os.path.basename(cbz)}", unit="page"):
                lr = cv2.imdecode(np.frombuffer(z.read(entry), np.uint8), cv2.IMREAD_COLOR)
                hr = cv2.imread(png, cv2.IMREAD_COLOR)
                assert hr is not None and hr.shape[:2] == (lr.shape[0] * 2, lr.shape[1] * 2), png
                for y, x, c in d.sample_positions(lr, a.patches_per_page, rng, {0: 0.05, 1: 0.15, 2: 0.80}):
                    LR[k] = lr[y:y + PS, x:x + PS]; HR[k] = hr[2 * y:2 * y + 2 * PS, 2 * x:2 * x + 2 * PS]; k += 1
    # trim to the patches actually cut (small pages give fewer), then rename into place
    for name, arr in (("train_lr", LR), ("train_hr", HR)):
        np.save(os.path.join(out, name + ".npy"), arr[:k])
    del LR, HR
    for name in ("train_lr", "train_hr"):
        os.remove(os.path.join(out, name + ".part.npy"))
    print(f"train patches: {k} from {len(train)} pages", flush=True)
    tdir = os.path.join(out, "test"); os.makedirs(tdir, exist_ok=True)
    with zipfile.ZipFile(test[0][0]) as z:
        for k, (_, entry, png) in enumerate(test):
            lr = cv2.imdecode(np.frombuffer(z.read(entry), np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(os.path.join(tdir, f"{k:02d}_lr.png"), lr)
            shutil.copyfile(png, os.path.join(tdir, f"{k:02d}_teacher.png"))
    print(f"test pages: {len(test)} -> {tdir}", flush=True)


# ---------------------------------------------------------------- whole pages (scoring)
def plan(h, H=STRIP, ov=OVERLAP):
    """The app's strip plan (HDFyer-Mobile Planner): windows of H rows stepping H - ov, the last anchored to the bottom."""
    if h <= H:
        return [(0, 0, h)]
    out, y = [], 0
    while y + H < h:
        out.append((y, y, y + H)); y += H - ov
    out.append((h - H, y, h))
    return out


def upscale_page(run, img_bgr, dev):
    """Whole page through `run` (NCHW float RGB [0,1] -> 2x) in the app's strips (reflect-padded when short), the
    desktop/app vertical blend; returns uint8 RGB 2x."""
    import torch
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    out = np.zeros((h * 2, w * 2, 3), np.uint8)
    prev_end = -1
    for win, s, e in plan(h):
        tile = rgb[win:win + STRIP] if h > STRIP else np.pad(rgb, ((0, STRIP - h), (0, 0), (0, 0)), mode="reflect")
        x = torch.from_numpy(np.ascontiguousarray(tile.transpose(2, 0, 1)))[None].to(dev).float() / 255
        with torch.no_grad():
            y = run(x).float().clamp(0, 1)
        y = torch.round(y[0] * 255).byte().permute(1, 2, 0).cpu().numpy()
        band = y[(s - win) * 2:(e - win) * 2]
        y0 = s * 2
        ramp = prev_end * 2 - y0 if prev_end > s else 0
        if ramp > 0:
            a = (np.arange(ramp) / (ramp - 1))[:, None, None]
            out[y0:y0 + ramp] = (out[y0:y0 + ramp] * (1 - a) + band[:ramp] * a).astype(np.uint8)
            out[y0 + ramp:e * 2] = band[ramp:]
        else:
            out[y0:e * 2] = band
        prev_end = e
    return out


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


# ---------------------------------------------------------------- train + score
def stage_train(a):
    import torch
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    torch.backends.cudnn.benchmark = dev == "cuda"
    prog = Progress(a.progress)
    os.makedirs(a.out, exist_ok=True); cdir = os.path.join(a.out, "ckpt"); os.makedirs(cdir, exist_ok=True)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    def logj(**kw):
        kw["time"] = time.time(); log.write(json.dumps(kw) + "\n"); log.flush(); tqdm.write(json.dumps(kw))

    prog(phase="loading")
    lr_b = np.load(os.path.join(a.bank, "train_lr.npy"), mmap_mode="r")
    hr_b = np.load(os.path.join(a.bank, "train_hr.npy"), mmap_mode="r")
    if a.smoke_pages:
        n = min(len(lr_b), a.smoke_pages * a.patches_per_page)
        lr_b, hr_b = np.array(lr_b[:n]), np.array(hr_b[:n])
    N = len(lr_b)
    r2 = load_r2(a.weights, dev)                     # the FP16 reference (frozen)
    r2_half = load_r2(a.weights, dev).half() if dev == "cuda" else r2
    gm = build_qat(load_r2(a.weights, dev)).to(dev)
    n_fq = len(act_fqs(gm)); n_conv = sum(1 for m in gm.modules() if type(m).__name__ == "QConv")
    logj(event="model", act_fake_quants=n_fq, convs=n_conv, patches=N, dev=dev,
         gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__)
    rng = np.random.default_rng(3)
    to_dev = lambda arr: torch.from_numpy(np.ascontiguousarray(arr[..., ::-1].transpose(0, 3, 1, 2))).to(dev).float().div_(255)

    def batch(bs):
        idx = np.sort(rng.integers(0, N, bs))
        oy, ox = rng.integers(0, 2 * J + 1, 2)
        lr = lr_b[idx][:, oy:oy + P, ox:ox + P]; hr = hr_b[idx][:, 2 * oy:2 * oy + 2 * P, 2 * ox:2 * ox + 2 * P]
        k = int(rng.integers(0, 4)); flip = bool(rng.integers(0, 2))
        lr = np.rot90(lr, k, axes=(1, 2)); hr = np.rot90(hr, k, axes=(1, 2))
        if flip:
            lr = lr[:, :, ::-1]; hr = hr[:, :, ::-1]
        return to_dev(lr), to_dev(hr)

    def edge_l1(o, y):
        w = torch.tensor([0.299, 0.587, 0.114], device=o.device).view(1, 3, 1, 1)
        lo, ly = (o * w).sum(1), (y * w).sum(1)
        return ((lo[..., 1:] - lo[..., :-1]) - (ly[..., 1:] - ly[..., :-1])).abs().mean() + \
               ((lo[..., 1:, :] - lo[..., :-1, :]) - (ly[..., 1:, :] - ly[..., :-1, :])).abs().mean()

    # calibrate activation ranges (min/max over training patches, as the export's PTQ calibration does)
    last = os.path.join(cdir, "last.pt")
    start = 0
    opt = torch.optim.AdamW([p for p in gm.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.99), weight_decay=0)
    warm = min(200, max(1, a.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))) * 0.95 + 0.05)
    if os.path.exists(last):
        st = torch.load(last, map_location=dev)
        gm.load_state_dict(st["gm"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); start = st["step"]
        logj(event="resumed", step=start)
    else:
        set_mode(gm, calibrating=True)
        prog(phase="calibrating", done=0, total=a.calib_batches)
        with torch.no_grad():
            for i in tqdm(range(a.calib_batches), desc="calibrate", unit="batch"):
                x, _ = batch(a.batch); gm(x); prog(done=i + 1)
        set_mode(gm, calibrating=False)
        bad = [m for m in act_fqs(gm) if not m.fixed and not torch.isfinite(m.lo)]
        assert not bad, f"{len(bad)} activation ranges never calibrated"
        torch.save({"gm": gm.state_dict(), "step": 0}, os.path.join(cdir, "ckpt_00000.pt"))
    gm.train()
    t_ckpt = time.time()
    run = None
    prog(phase="training", done=start, total=a.steps)
    bar = tqdm(initial=start, total=a.steps, desc="qat", unit="step")
    t0 = time.perf_counter(); deadline = time.time() + a.train_minutes * 60 if a.train_minutes else None
    for step in range(start, 10 ** 9):
        if step >= a.steps:
            break
        bar.update(1)
        x, y = batch(a.batch)
        with torch.no_grad():
            ref = (r2_half(x.half()) if dev == "cuda" else r2(x)).float().clamp(0, 1)
        o = gm(x).float().clamp(0, 1)
        pix = (o - y).abs().mean()
        loss = pix + a.edge_weight * edge_l1(o, y) + a.r2_weight * (o - ref).abs().mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(gm.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            vs_r2 = (o - ref).abs().mean().item()
        run = (loss.item(), pix.item(), vs_r2) if run is None else tuple(0.98 * r + 0.02 * v for r, v in zip(run, (loss.item(), pix.item(), vs_r2)))
        if a.train_minutes and step + 1 == start + 100:
            rate = 100 / (time.perf_counter() - t0)
            fit = int(start + 100 + rate * (deadline - time.time()) * 0.97)
            logj(event="schedule", steps_per_s=round(rate, 2), steps_before=a.steps, steps=fit)
            a.steps = fit                      # the LR lambda reads a.steps, so the cosine now ends on time
            bar.total = fit; prog(total=fit)
        if (step + 1) % 10 == 0:
            prog(done=step + 1)
        if (step + 1) % a.log_every == 0 or step + 1 == a.steps:
            bar.set_postfix(loss=f"{run[0]:.4f}", teacher=f"{run[1] * 255:.2f}", vs_r2=f"{run[2] * 255:.2f}", lr=f"{sched.get_last_lr()[0]:.1e}")
            logj(event="step", step=step + 1, loss=round(run[0], 5), l1_teacher_levels=round(run[1] * 255, 3),
                 l1_vs_r2_levels=round(run[2] * 255, 3), lr=sched.get_last_lr()[0],
                 steps_per_s=round((step + 1 - start) / (time.perf_counter() - t0), 2))
        done = step + 1 == a.steps or (deadline and time.time() > deadline)
        if time.time() - t_ckpt > a.ckpt_minutes * 60 or done:
            torch.save({"gm": gm.state_dict(), "step": step + 1}, os.path.join(cdir, f"ckpt_{step + 1:05d}.pt"))
            torch.save({"gm": gm.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1}, last + ".tmp")
            os.replace(last + ".tmp", last)
            t_ckpt = time.time(); logj(event="checkpoint", step=step + 1)
        if done:
            break
    log.close()
    return gm


def stage_score(a):
    """Every checkpoint's fake-quant INT8 model on the 30 test pages vs the r2 FP16 output and the teacher."""
    import torch
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    prog = Progress(a.progress)
    tdir = os.path.join(a.bank, "test")
    pages = sorted(glob.glob(os.path.join(tdir, "*_lr.png")))
    if a.score_pages:
        pages = pages[:a.score_pages]
    ckpts = sorted(glob.glob(os.path.join(a.out, "ckpt", "ckpt_*.pt")))
    r2 = load_r2(a.weights, dev)
    r2h = r2.half() if dev == "cuda" else r2
    prog(phase="scoring: r2 FP16 reference", done=0, total=len(ckpts) * len(pages))
    refs, teach, lrs = [], [], []
    for p in tqdm(pages, desc="r2 FP16 reference", unit="page"):
        lr = cv2.imread(p, cv2.IMREAD_COLOR); lrs.append(lr)
        refs.append(upscale_page(lambda x: r2h(x.half() if dev == "cuda" else x), lr, dev))
        teach.append(cv2.cvtColor(cv2.imread(p.replace("_lr.png", "_teacher.png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
    r2_vs_teacher = float(np.mean([psnr(r, t) for r, t in zip(refs, teach)]))
    gm = build_qat(load_r2(a.weights, dev)).to(dev).eval()
    scores = {"r2_fp16_vs_teacher_psnr": r2_vs_teacher, "pages": len(pages), "checkpoints": []}
    done = 0
    for c in ckpts:
        st = torch.load(c, map_location=dev)
        gm.load_state_dict(st["gm"]); set_mode(gm, calibrating=False, enabled=True); gm.eval()
        rows = []
        for lr, ref, t in zip(lrs, refs, teach):
            o = upscale_page(gm, lr, dev)
            rows.append({"psnr_vs_r2": psnr(o, ref), "psnr_vs_teacher": psnr(o, t),
                         "mean_diff_vs_r2": float(np.abs(o.astype(np.int16) - ref.astype(np.int16)).mean())})
            done += 1; prog(done=done)
        s = {"ckpt": os.path.basename(c), "step": st["step"],
             **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
             "worst_psnr_vs_r2": float(min(r["psnr_vs_r2"] for r in rows))}
        scores["checkpoints"].append(s)
        tqdm.write(json.dumps(s))
    best = max(scores["checkpoints"], key=lambda s: s["psnr_vs_r2"])
    scores["best"] = best
    st = torch.load(os.path.join(a.out, "ckpt", best["ckpt"]), map_location="cpu")
    gm.load_state_dict(st["gm"])
    fin = a.final or a.out
    os.makedirs(fin, exist_ok=True)
    torch.save({"folded_state": folded_state(gm), "act_ranges": {n: (float(m.lo), float(m.hi)) for n, m in gm.named_modules() if n.startswith("fq_")},
                "step": best["step"], "score": best, "weights_from": os.path.basename(a.weights), "args": vars(a)},
               os.path.join(fin, "qat_best.pt.tmp"))
    os.replace(os.path.join(fin, "qat_best.pt.tmp"), os.path.join(fin, "qat_best.pt"))
    with open(os.path.join(fin, "scores.json.tmp"), "w") as f:
        json.dump(scores, f, indent=1)
    os.replace(os.path.join(fin, "scores.json.tmp"), os.path.join(fin, "scores.json"))
    print(f"best: {best}", flush=True)
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["bank", "train", "score", "all"])
    ap.add_argument("--root", default=".", help="main repo root (bank stage)")
    ap.add_argument("--bank", default="outputs/exp22/bank")
    ap.add_argument("--out", default="outputs/exp22/run")
    ap.add_argument("--weights", default="models/hdfyer/hdfyer-2x-s-r2.pth")
    ap.add_argument("--patches-per-page", type=int, default=40)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5, help="peak learning rate (r2 trained at 2e-4)")
    ap.add_argument("--edge-weight", type=float, default=0.5, help="as r2 (exp16 run_20261013_0044)")
    ap.add_argument("--r2-weight", type=float, default=0.2, help="L1 vs r2's own FP16 output")
    ap.add_argument("--calib-batches", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt-minutes", type=float, default=5)
    ap.add_argument("--train-minutes", type=float, default=0,
                    help="training time budget: after 100 steps the total step count is set to fit it (the cosine "
                         "schedule then ends on time); training also stops when it runs out. 0 = --steps as given")
    ap.add_argument("--final", default="", help="directory for the deliverables (qat_best.pt, scores.json, "
                                                "train_log.jsonl, qat.log), each renamed into place when complete")
    ap.add_argument("--copy-log", default="", help="this process's log file, copied to <final>/qat.log at the end")
    ap.add_argument("--smoke-pages", type=int, default=0, help="train on the first N pages' patches only")
    ap.add_argument("--score-pages", type=int, default=0)
    ap.add_argument("--progress", default="", help="write progress.json here (vastrun)")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    prog = Progress(a.progress)
    try:
        if a.stage == "bank":
            stage_bank(a)
        if a.stage in ("train", "all"):
            stage_train(a)
        if a.stage in ("score", "all"):
            stage_score(a)
        if a.final:
            for src, dst in ((os.path.join(a.out, "train_log.jsonl"), "train_log.jsonl"), (a.copy_log, "qat.log")):
                if src and os.path.exists(src):
                    sys.stdout.flush(); sys.stderr.flush()
                    shutil.copyfile(src, os.path.join(a.final, dst + ".tmp"))
                    os.replace(os.path.join(a.final, dst + ".tmp"), os.path.join(a.final, dst))
        prog(phase="finished")
    except BaseException:
        prog(phase="error", error=traceback.format_exc()[-3000:])
        raise


if __name__ == "__main__":
    main()
