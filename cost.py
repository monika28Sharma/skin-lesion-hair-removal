"""Parameters, FLOPs and latency per stage (Table 9).

FLOPs are counted analytically from every Conv2d / ConvTranspose2d / Linear layer with forward
hooks (2 operations per multiply-accumulate). Latency: mean of --runs forward passes after
--warmup passes, batch 1, FP32, CUDA synchronised, data loading excluded.

Usage:
  python cost.py --ckpt runs/hair_fold0/best.pt
  python cost.py --ckpt runs/hair_fold0/best.pt --seg mymodels:ResAttUNet --seg-kwargs '{"in_ch": 6}'
The --seg option imports your segmentation class so the end-to-end row can be measured.
"""
import argparse, importlib, json, time
import torch
import torch.nn as nn
from models import DenoiseNet, HairRemovalNet, count_params


def flops(model, x):
    total = [0]

    def hook(m, inp, out):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
            n_out = out.numel() if isinstance(m, nn.Conv2d) else inp[0].numel() // m.in_channels * m.out_channels * m.stride[0] * m.stride[1]
            total[0] += 2 * k * n_out
        elif isinstance(m, nn.Linear):
            total[0] += 2 * m.in_features * out.numel()
    hs = [m.register_forward_hook(hook) for m in model.modules()]
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return total[0]


@torch.no_grad()
def latency_ms(fn, x, warmup=10, runs=50):
    cuda = x.is_cuda
    for _ in range(warmup):
        fn(x)
    if cuda:
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(runs):
        fn(x)
    if cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--seg", help="module:Class of your segmentation network")
    ap.add_argument("--seg-kwargs", default="{}")
    ap.add_argument("--runs", type=int, default=50)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x3 = torch.rand(1, 3, 256, 256, device=dev)
    dn, hr = DenoiseNet().to(dev).eval(), HairRemovalNet().to(dev).eval()
    if a.ckpt:
        c = torch.load(a.ckpt, map_location=dev)
        dn.load_state_dict(c["denoise"]); hr.load_state_dict(c["hair"])
    rows = [("DenoiseNet", dn, x3), ("HairRemovalNet", hr, x3)]
    seg = None
    if a.seg:
        mod, cls = a.seg.split(":")
        seg = getattr(importlib.import_module(mod), cls)(**json.loads(a.seg_kwargs)).to(dev).eval()
        rows.append(("Residual Attention U-Net", seg, torch.rand(1, 6, 256, 256, device=dev)))
    print(f"device: {torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU'}")
    print(f"{'Stage':28s} {'Params (M)':>10s} {'FLOPs (G)':>10s} {'Latency (ms)':>13s}")
    tot_p = tot_f = 0
    for name, m, x in rows:
        p, f = count_params(m), flops(m, x)
        tot_p += p; tot_f += f
        print(f"{name:28s} {p/1e6:10.3f} {f/1e9:10.2f} {latency_ms(m, x, runs=a.runs):13.2f}")
    if seg is not None:
        def e2e(x):
            clean = hr(dn(x)).clamp(0, 1)
            return seg(torch.cat([x, clean], 1))
        print(f"{'End-to-end pipeline':28s} {tot_p/1e6:10.3f} {tot_f/1e9:10.2f} {latency_ms(e2e, x3, runs=a.runs):13.2f}")
        print("Note: if your segmentation network expects [-1, 1] inputs, normalise inside e2e before seg().")
