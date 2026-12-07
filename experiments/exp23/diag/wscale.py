# Run from the repository root, with HDFyer-Mobile checked out next to it (../HDFyer-Mobile).
import sys, numpy as np, torch
sys.path.insert(0, "experiments/exp23")
import qat as Q
from ai_edge_litert.interpreter import Interpreter, OpResolverType
st = torch.load("outputs/exp23/cloud/qat_best.pt", map_location="cpu")
gm = Q.build_qat(Q.load_r2("models/hdfyer/hdfyer-2x-s-r2.pth", "cpu")); gm.load_state_dict(st["folded_state"], strict=False)
convs = [gm.get_submodule(n.target) for n in gm.graph.nodes if n.op == "call_module" and type(gm.get_submodule(n.target)).__name__ == "QConv"]
it = Interpreter(model_path="../HDFyer-Mobile/outputs/models/hdfyer-2x-s-qatfin-qr_384x720_v2raw_int8.tflite",
                 experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
det = {t["index"]: t for t in it.get_tensor_details()}
ops = [o for o in it._get_ops_details() if o["op_name"] == "CONV_2D"]
worst_w = worst_b = 0.0; bias_steps = []
for k, (o, m) in enumerate(zip(ops, convs)):
    wt = det[o["inputs"][1]]; bt = det[o["inputs"][2]]
    sw = wt["quantization_parameters"]["scales"]; amax = m.weight.detach().abs().amax(dim=(1, 2, 3)).numpy()
    worst_w = max(worst_w, float(np.max(np.abs(sw - amax / 127) / (amax / 127))))
    qw = it.get_tensor(wt["index"]).astype(np.float32)                  # OHWI int8
    w_sim = np.clip(np.round(m.weight.detach().numpy() / (amax / 127)[:, None, None, None]), -127, 127).transpose(0, 2, 3, 1)
    dq = np.abs(qw - w_sim).max()
    qb = it.get_tensor(bt["index"]).astype(np.float64) * bt["quantization_parameters"]["scales"]
    b = m.bias.detach().numpy().astype(np.float64)
    # the bias error in units of the conv OUTPUT step: how much the int32 bias rounding alone moves the output
    out_scale = det[o["outputs"][0]]["quantization_parameters"]["scales"][0]
    bias_steps.append(float(np.max(np.abs(qb - b)) / out_scale))
    if k < 3 or dq > 0: print(f"W conv {k}: weight scale rel diff {np.max(np.abs(sw - amax/127)/(amax/127)):.1e}, int8 weights differ by up to {dq:.0f}, bias error {bias_steps[-1]:.4f} output steps, dtype {wt['dtype'].__name__}")
print(f"W all {len(ops)} convs: worst weight-scale rel diff {worst_w:.1e}; worst bias rounding {max(bias_steps):.4f} output steps")
# the output conv under the depth-to-space channel order: TFLite channel (i*2+j)*3+c <- torch channel c*4+i*2+j
o, m = ops[-1], convs[-1]
perm = [c * 4 + i * 2 + j for i in range(2) for j in range(2) for c in range(3)]
wt = det[o["inputs"][1]]; bt = det[o["inputs"][2]]
w = m.weight.detach().numpy()[perm]; amax = np.abs(w).max(axis=(1, 2, 3))
qw = it.get_tensor(wt["index"]).astype(np.float32)
w_sim = np.clip(np.round(w / (amax / 127)[:, None, None, None]), -127, 127).transpose(0, 2, 3, 1)
qb = it.get_tensor(bt["index"]).astype(np.float64) * bt["quantization_parameters"]["scales"]
out_scale = det[o["outputs"][0]]["quantization_parameters"]["scales"][0]
print(f"W output conv, permuted: weight scale rel diff {np.max(np.abs(wt['quantization_parameters']['scales'] - amax/127)/(amax/127)):.1e}, "
      f"int8 weights differ by up to {np.abs(qw - w_sim).max():.0f}, bias error {np.max(np.abs(qb - m.bias.detach().numpy()[perm])) / out_scale:.4f} output steps")
