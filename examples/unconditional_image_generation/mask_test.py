"""
批量生成柏林噪声mask，测试随机性
"""
import os
import sys
import numpy as np
import torch
from PIL import Image

# 导入 mask_pel
PROJ_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

from mask_pel import make_field, field_to_mask_by_ratio


def generate_perlin_mask(resolution, seed):
    """生成柏林噪声mask"""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 生成连续场（使用你的blobs参数）
    field = make_field(
        batch_size=1,
        resolution=resolution,
        device=device,
        mode="blobs",
        sigma=6.0,
        blobs_min=6,
        blobs_max=12,
        blob_sigma_min=10.0,
        blob_sigma_max=22.0,
    )
    
    # 转二值mask
    mask, _, actual = field_to_mask_by_ratio(field, p_min=0.20, p_max=0.25)
    return mask[0].cpu(), actual[0].item()  # [H, W], white_ratio


def save_mask_png(mask, path):
    """保存mask为PNG"""
    mask_np = (mask.clamp(0, 1).numpy() * 255).astype(np.uint8)
    Image.fromarray(mask_np, mode="L").save(path)


def main():
    # 配置
    OUTPUT_DIR = "gene_mask"
    RESOLUTION = 512
    NUM_SAMPLES = 10  # 生成10个样本
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 60)
    print("批量生成柏林噪声mask（测试随机性）")
    print("=" * 60)
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"分辨率: {RESOLUTION}x{RESOLUTION}")
    print(f"生成数量: {NUM_SAMPLES}")
    print(f"参数: mode=blobs, sigma=6, blobs_min=6, blobs_max=12")
    print(f"      blob_sigma_min=10, blob_sigma_max=22")
    print(f"      pmin=0.20, pmax=0.25")
    print("=" * 60)
    
    white_ratios = []
    
    for i in range(NUM_SAMPLES):
        # 用不同的随机种子生成
        seed = 42 + i
        
        print(f"\n[{i+1}/{NUM_SAMPLES}] 生成 perlin_{i:02d}.png (seed={seed})")
        
        mask, white_ratio = generate_perlin_mask(RESOLUTION, seed=seed)
        white_ratios.append(white_ratio)
        
        # 保存
        save_path = os.path.join(OUTPUT_DIR, f"perlin_{i:02d}.png")
        save_mask_png(mask, save_path)
        
        print(f"          白色占比: {white_ratio:.3f}")
        print(f"          已保存: {save_path}")
    
    # 统计
    print("\n" + "=" * 60)
    print("📊 统计信息")
    print("=" * 60)
    print(f"白色占比范围: {min(white_ratios):.3f} ~ {max(white_ratios):.3f}")
    print(f"白色占比平均: {np.mean(white_ratios):.3f}")
    print(f"白色占比标准差: {np.std(white_ratios):.3f}")
    
    print("\n✅ 完成！所有柏林噪声mask已保存到:")
    print(f"   {os.path.abspath(OUTPUT_DIR)}")
    print("\n💡 提示：打开这些图片查看，确认每张都不一样（不单调）")
    print("=" * 60)


if __name__ == "__main__":
    main()
