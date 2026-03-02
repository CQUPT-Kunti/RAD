# mask_pel.py
import os
import sys
import math
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ---- 兼容旧 torch：没有 torch.pi 就补上 ----
if not hasattr(torch, "pi"):
    torch.pi = math.pi

# ---- 确保能导入 RAD 项目里的 src/diffusers ----
PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(PROJ_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)


def _ensure_bhw(x: torch.Tensor, batch_size: int, resolution: int) -> torch.Tensor:
    B = int(batch_size)
    H = W = int(resolution)

    # [B,H,W,1] -> [B,H,W]
    if x.dim() == 4 and x.shape[-1] == 1:
        x = x[..., 0]
    # [B,1,H,W] -> [B,H,W]
    if x.dim() == 4 and x.shape[1] == 1:
        x = x[:, 0]
    # [H,W] -> [1,H,W]
    if x.dim() == 2:
        x = x.unsqueeze(0)

    if x.dim() != 3:
        raise RuntimeError(f"Unexpected field shape: {tuple(x.shape)}")
    if x.shape[0] != B or x.shape[1] != H or x.shape[2] != W:
        raise RuntimeError(f"Field shape mismatch, got {tuple(x.shape)}, expected {(B, H, W)}")
    return x


def gaussian_blur_field(field_bhw: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    纯 torch 高斯模糊（不依赖 torchvision）。
    field_bhw: [B,H,W] float
    """
    if sigma is None or sigma <= 0:
        return field_bhw

    B, H, W = field_bhw.shape
    x = field_bhw.unsqueeze(1)  # [B,1,H,W]

    k = int(round(6.0 * float(sigma) + 1.0))
    k = max(3, k)
    if k % 2 == 0:
        k += 1

    t = torch.arange(k, device=x.device, dtype=torch.float32) - (k - 1) / 2.0
    g = torch.exp(-(t * t) / (2.0 * float(sigma) * float(sigma)))
    g = g / g.sum()

    kernel2d = (g[:, None] * g[None, :]).to(x.dtype).view(1, 1, k, k)

    pad = k // 2
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    x = F.conv2d(x, kernel2d)
    return x.squeeze(1)  # [B,H,W]


def normalize_01(field_bhw: torch.Tensor) -> torch.Tensor:
    B = field_bhw.shape[0]
    flat = field_bhw.view(B, -1)
    mn = flat.min(dim=1).values.view(B, 1, 1)
    mx = flat.max(dim=1).values.view(B, 1, 1)
    return (field_bhw - mn) / (mx - mn + 1e-8)


def make_field(
    batch_size: int,
    resolution: int,
    device,
    mode: str = "blobs",           # fbm / blobs / perlin / mix / rand
    sigma: float = 10.0,         # 云团尺度：越大越“大片云”
    octaves: int = 3,            # fbm 用：多尺度叠加
    mix_alpha: float = 0.5,      # mix 用：0=全perlin，1=全rand
    blobs_min: int = 6,          # blobs 用：云朵数量范围
    blobs_max: int = 12,
    blob_sigma_min: float = 10.0, # blobs 用：单朵云的半径范围（sigma）
    blob_sigma_max: float = 22.0,
):
    B = int(batch_size)
    H = W = int(resolution)

    if mode == "rand":
        field = torch.rand((B, H, W), device=device, dtype=torch.float32)
        return field

    if mode in ("perlin", "mix"):
        # 注意：这里强制 sig=0，避免触发你项目 noise_gen.py 内部的 GaussianBlur 依赖问题
        from diffusers.utils.noise_gen import generate_perlin_noise_2d
        perlin = generate_perlin_noise_2d((B, H, W), rand=True, sig=0.0)
        perlin = torch.as_tensor(perlin, device=device, dtype=torch.float32)
        perlin = _ensure_bhw(perlin, B, H)
        perlin = normalize_01(perlin)

        if mode == "perlin":
            field = perlin
        else:
            rand_field = torch.rand((B, H, W), device=device, dtype=torch.float32)
            a = float(mix_alpha)
            field = (1.0 - a) * perlin + a * rand_field
        # 用脚本自己的 sigma 产生云团感
        field = gaussian_blur_field(field, sigma=float(sigma))
        field = normalize_01(field)
        field = field + 1e-6 * torch.randn_like(field)
        return field

    if mode == "fbm":
        # 多尺度“云噪声”：大尺度 + 小尺度细节
        field = torch.zeros((B, H, W), device=device, dtype=torch.float32)
        base = float(sigma)

        for o in range(int(octaves)):
            # 大尺度为主，越往后越细
            sig_o = max(0.5, base / (2 ** o))
            noise = torch.rand((B, H, W), device=device, dtype=torch.float32)
            noise = gaussian_blur_field(noise, sigma=sig_o)
            w = 0.5 ** o
            field = field + w * noise

        field = normalize_01(field)
        field = field + 1e-6 * torch.randn_like(field)
        return field

    if mode == "blobs":
        # 随机生成若干个高斯云团（更像一朵朵云随机撒在图上）
        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij",
        )

        field = torch.zeros((B, H, W), device=device, dtype=torch.float32)

        for i in range(B):
            n_blobs = int(torch.randint(int(blobs_min), int(blobs_max) + 1, (1,), device=device).item())
            for _ in range(n_blobs):
                cx = float(torch.randint(0, W, (1,), device=device).item())
                cy = float(torch.randint(0, H, (1,), device=device).item())
                sig = float(torch.empty((), device=device).uniform_(float(blob_sigma_min), float(blob_sigma_max)).item())
                g = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig * sig))
                field[i] = field[i] + g

        field = normalize_01(field)
        # 再轻微模糊一下，让边缘更“云”
        field = gaussian_blur_field(field, sigma=max(0.0, float(sigma) * 0.25))
        field = normalize_01(field)
        field = field + 1e-6 * torch.randn_like(field)
        return field

    raise ValueError(f"Unknown mode: {mode}")


def field_to_mask_by_ratio(field_bhw: torch.Tensor, p_min: float, p_max: float) -> (torch.Tensor, torch.Tensor, torch.Tensor):
    """
    用阈值把连续场变二值云团：保留 top-p 的区域为白色。
    返回 mask:[B,H,W], p:[B], actual:[B]
    """
    B, H, W = field_bhw.shape
    N = H * W

    p = torch.empty((B,), device=field_bhw.device).uniform_(float(p_min), float(p_max))
    flat = field_bhw.view(B, -1)  # [B,N]

    # 用 sort 取分位阈值（兼容老 torch），并用严格 ">" 降低 ties 放大
    sorted_flat, _ = flat.sort(dim=1)  # 升序
    k = ((1.0 - p) * (N - 1)).long().clamp(0, N - 1)  # [B]
    thr = sorted_flat[torch.arange(B, device=field_bhw.device), k].view(B, 1, 1)

    mask = (field_bhw > thr).to(torch.float32)
    actual = mask.mean(dim=(1, 2))
    return mask, p, actual


def save_mask_png(mask_2d: torch.Tensor, out_path: str):
    m = mask_2d.detach().float().cpu().clamp(0, 1).squeeze()
    if m.ndim == 3:
        if m.shape[-1] == 1:
            m = m[..., 0]
        else:
            m = m[0]
    if m.ndim != 2:
        raise RuntimeError(f"save_mask_png expects 2D, got shape {tuple(m.shape)}")

    img = (m.numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(img, mode="L").save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch", type=int, default=1)

    parser.add_argument("--pmin", type=float, default=0.10)
    parser.add_argument("--pmax", type=float, default=0.15)

    # 云团参数
    parser.add_argument("--mode", type=str, default="fbm",
                        choices=["fbm", "blobs", "perlin", "mix", "rand"])
    parser.add_argument("--sigma", type=float, default=10.0,
                        help="Cloud scale. Bigger => larger blobs.")
    parser.add_argument("--octaves", type=int, default=3, help="fbm only")

    parser.add_argument("--mix_alpha", type=float, default=0.5, help="mix only")

    parser.add_argument("--blobs_min", type=int, default=6, help="blobs only")
    parser.add_argument("--blobs_max", type=int, default=12, help="blobs only")
    parser.add_argument("--blob_sigma_min", type=float, default=8.0, help="blobs only")
    parser.add_argument("--blob_sigma_max", type=float, default=20.0, help="blobs only")

    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    field = make_field(
        batch_size=args.batch,
        resolution=args.size,
        device=device,
        mode=args.mode,
        sigma=args.sigma,
        octaves=args.octaves,
        mix_alpha=args.mix_alpha,
        blobs_min=args.blobs_min,
        blobs_max=args.blobs_max,
        blob_sigma_min=args.blob_sigma_min,
        blob_sigma_max=args.blob_sigma_max,
    )

    mask, p, actual = field_to_mask_by_ratio(field, args.pmin, args.pmax)

    print("target p:", p.detach().cpu().numpy())
    print("actual white ratios:", actual.detach().cpu().numpy())

    if args.batch == 1:
        out_path = args.out or f"mask_{args.size}.png"
        save_mask_png(mask[0], out_path)
        print("Saved:", os.path.abspath(out_path))
    else:
        prefix = args.out or f"mask_{args.size}"
        for i in range(args.batch):
            out_path = f"{prefix}_{i:02d}.png"
            save_mask_png(mask[i], out_path)
        print("Saved to current dir with prefix:", prefix)


if __name__ == "__main__":
    main()



# 最像“云团随机分布”（推荐从这组开始）：

# bash
# python mask_pel.py 256 --mode fbm --sigma 14 --octaves 3 --pmin 0.10 --pmax 0.15
# 云更“大块、更连续”：

# bash
# python mask_pel.py 256 --mode fbm --sigma 20 --octaves 2 --pmin 0.10 --pmax 0.15
# 更像“一朵朵云随机撒开”（离散云团）：

# bash
# python mask_pel.py 256 --mode blobs --sigma 6 --blobs_min 6 --blobs_max 12 --blob_sigma_min 10 --blob_sigma_max 22 --pmin 0.10 --pmax 0.15
# 你现在希望云团是“很多小朵”还是“少数大朵”？给我一个你觉得接近的 mask 图片（或描述一下），我再帮你把默认参数固定成你最想要的风格。