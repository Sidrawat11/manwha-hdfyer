# Run from the repository root, with HDFyer-Mobile checked out next to it (../HDFyer-Mobile).
import sys, glob, numpy as np, torch, cv2
sys.path.insert(0, "../HDFyer-Mobile/bench"); sys.path.insert(0, "experiments/exp23")
import int8_pages as P, qat as Q
dev = "cuda"
st = torch.load("outputs/exp23/cloud/qat_best.pt", map_location=dev)
gm = Q.build_qat(Q.load_r2("models/hdfyer/hdfyer-2x-s-r2.pth", dev)).to(dev)
gm.load_state_dict(st["folded_state"], strict=False)
for n, (lo, hi) in st["act_ranges"].items():
    m = gm.get_submodule(n); m.lo.fill_(lo); m.hi.fill_(hi)
Q.set_mode(gm, calibrating=False, enabled=True); gm.eval()
class FQ:                                   # int8_pages.Model's interface, running the fake-quant torch graph
    def __init__(self, w): self.h, self.w, self.raw = 384, w, False
    def run(self, x):
        with torch.no_grad():
            y = gm(torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(dev))
        return y[0].float().permute(1, 2, 0).cpu().numpy()
fqm = {w: FQ(w) for w in P.WIDTHS}
i8 = {w: P.Model(f"../HDFyer-Mobile/outputs/models/hdfyer-2x-s-qatfin-qr_384x{w}_v2raw_int8.tflite") for w in P.WIDTHS}
psnr = lambda a, b: float(10 * np.log10(255 ** 2 / np.mean((a.astype(np.float64) - b) ** 2)))
rows = []
for p in sorted(glob.glob("outputs/exp23/bank/test/*_lr.png"))[:10]:
    lr = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB); ref = cv2.cvtColor(cv2.imread(p.replace("_lr", "_ref")), cv2.COLOR_BGR2RGB)
    full = Q.upscale_page(gm, cv2.imread(p), dev)          # the training score's own path: full width, one window across
    a, b = P.upscale(fqm, lr), P.upscale(i8, lr)
    rows.append((lr.shape[1], psnr(full, ref), psnr(a, ref), psnr(b, ref), psnr(a, b)))
    print("GEOM w=%d  fq full-width %.2f | fq app-geometry %.2f | INT8 app-geometry %.2f | fq-vs-int8 %.2f" % rows[-1], flush=True)
r = np.array(rows); print("GEOM mean  fq full-width %.2f | fq app-geometry %.2f | INT8 %.2f | fq-vs-int8 %.2f" % tuple(r[:, 1:].mean(0)))
