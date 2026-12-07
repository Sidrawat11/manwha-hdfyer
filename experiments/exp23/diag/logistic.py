# Run from the repository root, with HDFyer-Mobile checked out next to it (../HDFyer-Mobile).
import sys, numpy as np, cv2, glob
sys.path.insert(0, "../HDFyer-Mobile/export")
import qat_ranges as R
from ai_edge_litert.interpreter import Interpreter, OpResolverType
ck = "outputs/exp23/cloud/qat_best.pt"
fp32 = "../HDFyer-Mobile/outputs/models/hdfyer-2x-s-qatfin_384x720_v2raw_fp32.tflite"
i8p = "../HDFyer-Mobile/outputs/models/hdfyer-2x-s-qatfin-qr_384x720_v2raw_int8.tflite"
_, rows = R.calibration_from_qat(fp32, ck)
lr = cv2.cvtColor(cv2.imread(sorted(glob.glob("outputs/exp23/bank/test/*_lr.png"))[0]), cv2.COLOR_BGR2RGB)
x = lr[:384, :720].astype(np.float32) / 255
for label, resolver in (("builtin (no XNNPACK)", OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES), ("default (XNNPACK)", OpResolverType.AUTO)):
    it = Interpreter(model_path=i8p, experimental_preserve_all_tensors=True, experimental_op_resolver_type=resolver)
    it.allocate_tensors(); inp = it.get_input_details()[0]
    s, z = inp["quantization"]; it.set_tensor(inp["index"], np.clip(np.floor(x / s + 0.5) + z, -128, 127).astype(np.int8)[None]); it.invoke()
    by = {t["name"]: t for t in it.get_tensor_details()}
    def get(fq):
        r = next(r for r in rows if r["fq"] == fq); t = by[r["tensor"]]
        q = it.get_tensor(t["index"])[0].copy(); p = t["quantization_parameters"]
        return q, float(p["scales"][0]), int(p["zero_points"][0])
    for src, dst in (("fq_2", "fq_3"), ("fq_5", "fq_6"), ("fq_8", "fq_9")):
        qi, si, zi = get(src); qo, so, zo = get(dst)
        xin = (qi.astype(np.float32) - zi) * si
        want = np.clip(np.round(1 / (1 + np.exp(-xin.astype(np.float64))) * 256) - 128, -128, 127)
        e = np.abs(qo.astype(np.int32) - want)
        print(f"LOG {label:22s} {dst} (input scale {si:.4f}, out {so:.6f}/{zo}): exact-sigmoid vs kernel max {e.max()} steps, >1 step {(e > 1).mean():.4f}; "
              f"input range seen [{xin.min():.2f}, {xin.max():.2f}]", flush=True)
    del it
