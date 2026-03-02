# perlin_mask.py
import os
import sys
import argparse
import numpy as np
import torch
from PIL import Image

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--sigma", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--binary", action="store_true")
    args = parser.parse_args()

    # 确保导入 RAD 项目里的 diffusers（你这里实际在 RAD/src 下）[conversation_history:1]
    proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    src_root = os.path.join(proj_root, "src")
    sys.path.insert(0, src_root)

    if args.seed is not None:
        torch.manual_seed(args.seed)

    from diffusers.utils.noise_gen import generate_perlin_noise_2d

    size = args.size
    out_path = args.out or f"mask_{size}.png"

    # 关键：传 shape=(B,H,W)，不要再传 rand=True 这种和位置参数冲突的写法
    # 如果 noise_gen.py 里参数名是 rand/sig 就按 rand/sig 传；如果不是，就删掉它们。
    mask = generate_perlin_noise_2d(shape=(1, size, size), rand=True, sig=args.sigma)

    mask = torch.as_tensor(mask).detach().cpu().float().squeeze()
    if mask.ndim == 3:
        mask = mask[0]

    mmin = float(mask.min())
    mmax = float(mask.max())
    mask = (mask - mmin) / (mmax - mmin + 1e-8)

    if args.binary:
        mask = (mask > 0.5).float()

    img = (mask.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(img, mode="L").save(out_path)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
