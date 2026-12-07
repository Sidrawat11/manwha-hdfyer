# Run from the repository root, with HDFyer-Mobile checked out next to it (../HDFyer-Mobile).
import sys, numpy as np, torch, cv2, glob
sys.path.insert(0, "../HDFyer-Mobile/export"); sys.path.insert(0, "experiments/exp23")
import qat_ranges as R, qat as Q
from ai_edge_litert.interpreter import Interpreter, OpResolverType
ck = "outputs/exp23/cloud/qat_best.pt"
fp32 = "../HDFyer-Mobile/outputs/models/hdfyer-2x-s-qatfin_384x720_v2raw_fp32.tflite"
i8p = "../HDFyer-Mobile/outputs/models/hdfyer-2x-s-qatfin-qr_384x720_v2raw_int8.tflite"
_, rows = R.calibration_from_qat(fp32, ck)
st = torch.load(ck, map_location="cpu")
gm = Q.build_qat(Q.load_r2("models/hdfyer/hdfyer-2x-s-r2.pth", "cpu"))
gm.load_state_dict(st["folded_state"], strict=False)
for n, (lo, hi) in st["act_ranges"].items():
    m = gm.get_submodule(n); m.lo.fill_(lo); m.hi.fill_(hi)
Q.set_mode(gm, calibrating=False, enabled=True); gm.eval()
out = {}
for n, m in gm.named_modules():
    if n.startswith("fq_"): m.register_forward_hook(lambda mod, i, o, n=n: out.__setitem__(n, o.detach().numpy()[0].transpose(1, 2, 0)))
lr = cv2.cvtColor(cv2.imread(sorted(glob.glob("outputs/exp23/bank/test/*_lr.png"))[0]), cv2.COLOR_BGR2RGB)
x = (lr[:384, :720].astype(np.float32) / 255)
with torch.no_grad(): gm(torch.from_numpy(x.transpose(2, 0, 1).copy())[None])
it = Interpreter(model_path=i8p, experimental_preserve_all_tensors=True, experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
it.allocate_tensors()
i = it.get_input_details()[0]
if i["dtype"] != np.float32:
    s, z = i["quantization"]; it.set_tensor(i["index"], np.clip(np.floor(x / s + 0.5) + z, -128, 127).astype(np.int8)[None])
else: it.set_tensor(i["index"], x[None])
it.invoke()
by = {t["name"]: t for t in it.get_tensor_details()}
for r in rows:
    t = by[r["tensor"]]; q = it.get_tensor(t["index"])[0]
    s = float(t["quantization_parameters"]["scales"][0]); z = int(t["quantization_parameters"]["zero_points"][0])
    d = (q.astype(np.float32) - z) * s if q.dtype == np.int8 else q
    e = np.abs(d - out[r["fq"]]) / s
    print("L %-6s %-13s mean %.3f steps  max %5.1f  >1 step %.4f" % (r["fq"], r["op"], e.mean(), e.max(), (e > 1.01).mean()), flush=True)
