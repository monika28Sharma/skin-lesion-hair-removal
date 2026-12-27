
import time
import csv
import torch
import torch.nn as nn
from pathlib import Path
from models import DenoiseNet, HairRemovalNet
from unet_baseline import UNetBaseline


class ProposedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.denoise = DenoiseNet()
        self.hair = HairRemovalNet()

    def forward(self, x):
        return self.hair(self.denoise(x)).clamp(0, 1)


def count_params(model):
    return sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )


@torch.inference_mode()
def count_macs(model, x):
    total = 0

    def hook(m, inp, out):
        nonlocal total

        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size
            total += (
                out.numel()
                * (m.in_channels // m.groups)
                * kh * kw
            )

        elif isinstance(m, nn.ConvTranspose2d):
            kh, kw = m.kernel_size
            total += (
                inp[0].numel()
                * (m.out_channels // m.groups)
                * kh * kw
            )

        elif isinstance(m, nn.Linear):
            total += out.numel() * m.in_features

    handles = [
        m.register_forward_hook(hook)
        for m in model.modules()
        if isinstance(
            m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)
        )
    ]

    try:
        model(x)
    finally:
        for h in handles:
            h.remove()

    return total


@torch.inference_mode()
def benchmark(model, x, warmup=30, runs=200):
    for _ in range(warmup):
        model(x)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    baseline_memory = torch.cuda.memory_allocated()

    times = []

    for _ in range(runs):
        torch.cuda.synchronize()
        start = time.perf_counter()

        model(x)

        torch.cuda.synchronize()
        times.append(
            (time.perf_counter() - start) * 1000
        )

    mean = sum(times) / len(times)

    sd = (
        sum((t - mean) ** 2 for t in times)
        / (len(times) - 1)
    ) ** 0.5

    peak = torch.cuda.max_memory_allocated()
    extra = peak - baseline_memory

    return mean, sd, peak / 1024**2, extra / 1024**2


def main():
    assert torch.cuda.is_available(), "CUDA not available"

    torch.manual_seed(42)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    device = torch.device("cuda")

    x = torch.rand(
        1, 3, 256, 256,
        device=device,
        dtype=torch.float32
    )

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Input:", tuple(x.shape))
    print("Precision: FP32")
    print("Warmup: 30")
    print("Timed runs: 200")

    rows = []

    for name in ["Proposed", "UNet"]:

        torch.cuda.empty_cache()

        if name == "Proposed":
            model = ProposedModel()

            ckpt = torch.load(
                "runs/hair_fold0_joint/best.pt",
                map_location="cpu",
                weights_only=True
            )

            model.denoise.load_state_dict(
                ckpt["denoise"]
            )
            model.hair.load_state_dict(
                ckpt["hair"]
            )

        else:
            model = UNetBaseline()

            ckpt = torch.load(
                "runs/unet_fold0/best.pt",
                map_location="cpu",
                weights_only=True
            )

            model.load_state_dict(ckpt["model"])

        model = model.to(device).float().eval()
        del ckpt

        params = count_params(model)
        macs = count_macs(model, x)
        flops = 2 * macs

        latency, latency_sd, peak, extra = benchmark(
            model, x
        )

        row = {
            "method": name,
            "parameters": params,
            "parameters_M": params / 1e6,
            "weights_MiB_FP32": params * 4 / 1024**2,
            "MACs_G": macs / 1e9,
            "FLOPs_G": flops / 1e9,
            "latency_ms_mean": latency,
            "latency_ms_sd": latency_sd,
            "FPS": 1000 / latency,
            "peak_allocated_MiB": peak,
            "extra_forward_MiB": extra
        }

        rows.append(row)

        print("\n" + "=" * 60)

        for key, value in row.items():
            print(f"{key}: {value}")

        del model
        torch.cuda.empty_cache()

    out = Path("results/complexity_comparison")
    out.mkdir(parents=True, exist_ok=True)

    with open(
        out / "complexity.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nCOMPLEXITY COMPARISON COMPLETED")
    print("Results:", out / "complexity.csv")


if __name__ == "__main__":
    main()
