import os
import cv2
import numpy as np
import random
from PIL import Image, ImageEnhance
from shutil import copy2


def random_affine(image, target_size):
    rows, cols = image.shape[:2]
    pts1 = np.float32([[0,0], [cols-1,0], [0,rows-1]])
    delta = 0.05 * min(rows, cols)
    pts2 = np.float32([
        [random.uniform(-delta, delta), random.uniform(-delta, delta)],
        [cols-1 + random.uniform(-delta, delta), random.uniform(-delta, delta)],
        [random.uniform(-delta, delta), rows-1 + random.uniform(-delta, delta)]
    ])
    M = cv2.getAffineTransform(pts1, pts2)
    warped = cv2.warpAffine(image, M, (cols, rows), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    return keep_image_size(warped, target_size)


def random_rotate(image, target_size):
    angle = random.uniform(-20, 20)
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w/2,h/2), angle, 1)
    rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    return keep_image_size(rotated, target_size)


def random_shift(image, target_size):
    h, w = image.shape[:2]
    max_tx = 0.1*w
    max_ty = 0.1*h
    tx = random.uniform(-max_tx, max_tx)
    ty = random.uniform(-max_ty, max_ty)
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    shifted = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    return keep_image_size(shifted, target_size)


def random_zoom(image, target_size):
    scale = random.uniform(0.9, 1.1)
    h, w = image.shape[:2]
    new_h, new_w = int(h*scale), int(w*scale)
    image_zoomed = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return keep_image_size(image_zoomed, target_size)


def hflip(image, target_size):
    """左右翻转（确定性，不是随机）"""
    flipped = cv2.flip(image, 1)
    return keep_image_size(flipped, target_size)


def random_color(image, target_size):
    """只对RGB图生效，mask跳过"""
    if len(image.shape) == 2 or image.shape[2] == 1:
        return keep_image_size(image, target_size)
    
    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    brightness = ImageEnhance.Brightness(pil_img)
    contrast = ImageEnhance.Contrast(pil_img)
    pil_img = brightness.enhance(random.uniform(0.8,1.2))
    pil_img = contrast.enhance(random.uniform(0.8,1.2))
    img_out = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return keep_image_size(img_out, target_size)


def keep_image_size(img, target_size):
    """等比例缩放并居中填充黑边到 target_size×target_size"""
    h, w = img.shape[:2]
    scale = min(target_size/w, target_size/h)
    nw, nh = int(w*scale), int(h*scale)
    img_resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    
    # 判断是灰度图还是彩色图
    if len(img.shape) == 2:
        new_img = np.zeros((target_size, target_size), dtype=img.dtype)
    else:
        new_img = np.zeros((target_size, target_size, img.shape[2]), dtype=img.dtype)
    
    x_offset = (target_size - nw)//2
    y_offset = (target_size - nh)//2
    new_img[y_offset:y_offset+nh, x_offset:x_offset+nw, ...] = img_resized
    return new_img


def apply_same_transform(img, mask, ops, target_size):
    """对图片和mask应用相同的几何变换"""
    # 保存随机状态
    state = random.getstate()
    
    # 对图片应用变换
    aug_img = img.copy()
    for op in ops:
        random.setstate(state)
        aug_img = op(aug_img, target_size)
        state = random.getstate()
    
    # 重置随机状态，对mask应用相同变换
    random.setstate(state)
    aug_mask = mask.copy()
    for op in ops:
        if op == random_color:
            # mask不做颜色变换
            continue
        random.setstate(state)
        aug_mask = op(aug_mask, target_size)
        state = random.getstate()
    
    return aug_img, aug_mask


# ==================== 配置区域 ====================
input_image_dir = "clear/origin"        # 原始图片目录
input_mask_dir = "clear/mask"           # 原始mask目录
output_base_dir = "clear_data"     # 输出根目录
target_size = 1024                             # 目标尺寸
num_augment = 3                               # 每张图生成3个增强版本
# ==================================================

# 创建输出目录
output_image_dir = os.path.join(output_base_dir, "image")
output_mask_dir = os.path.join(output_base_dir, "mask")
os.makedirs(output_image_dir, exist_ok=True)
os.makedirs(output_mask_dir, exist_ok=True)

# 几何变换方法（不包括颜色，因为mask不能改颜色）
geometric_augmentations = [
    random_rotate,
    random_shift,
    random_affine,
    random_zoom,
]

# 获取所有文件
image_files = sorted([f for f in os.listdir(input_image_dir) 
                      if f.lower().endswith(('.jpg','.jpeg','.png'))])
total_files = len(image_files)

print("=" * 60)
print(f"📂 原始图片: {input_image_dir}")
print(f"📂 原始mask: {input_mask_dir}")
print(f"📂 输出图片: {output_image_dir}")
print(f"📂 输出mask: {output_mask_dir}")
print(f"📊 找到 {total_files} 张图片")
print(f"🎯 每张图生成:")
print(f"   - 1 个原图")
print(f"   - 1 个左右翻转")
print(f"   - {num_augment} 个增强版本")
print(f"   = 总共 {total_files * (2 + num_augment)} 张")
print("=" * 60)

counter = 0  # 全局计数器，从0000开始

for idx, fname in enumerate(image_files, 1):
    img_path = os.path.join(input_image_dir, fname)
    mask_path = os.path.join(input_mask_dir, fname)
    
    # 读取图片和mask
    image = cv2.imread(img_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # mask读成灰度图
    
    if image is None:
        print(f"⚠️  跳过 {fname} (图片读取失败)")
        continue
    if mask is None:
        print(f"⚠️  跳过 {fname} (mask读取失败)")
        continue
    
    # ========== 1. 保存原图和原mask ==========
    image_resized = keep_image_size(image, target_size)
    mask_resized = keep_image_size(mask, target_size)
    
    out_name = f"{counter:04d}.png"
    cv2.imwrite(os.path.join(output_image_dir, out_name), image_resized)
    cv2.imwrite(os.path.join(output_mask_dir, out_name), mask_resized)
    counter += 1
    
    # ========== 2. 保存左右翻转版本 ==========
    image_flip = hflip(image, target_size)
    mask_flip = hflip(mask, target_size)
    
    out_name = f"{counter:04d}.png"
    cv2.imwrite(os.path.join(output_image_dir, out_name), image_flip)
    cv2.imwrite(os.path.join(output_mask_dir, out_name), mask_flip)
    counter += 1
    
    # ========== 3. 生成 num_augment 个增强版本 ==========
    for i in range(num_augment):
        # 随机选择2-3个几何变换
        num_ops = random.randint(2, 3)
        ops = random.sample(geometric_augmentations, k=num_ops)
        
        # 随机决定是否加入颜色变换（只对图片，不对mask）
        if random.random() > 0.5:
            ops_with_color = ops + [random_color]
        else:
            ops_with_color = ops
        
        # 对图片应用变换（包括颜色）
        aug_img = image.copy()
        state = random.getstate()
        for op in ops_with_color:
            aug_img = op(aug_img, target_size)
        
        # 对mask应用相同的几何变换（不包括颜色）
        random.setstate(state)
        aug_mask = mask.copy()
        for op in ops:
            aug_mask = op(aug_mask, target_size)
        
        # 最终统一尺寸
        aug_img = keep_image_size(aug_img, target_size)
        aug_mask = keep_image_size(aug_mask, target_size)
        
        # 保存
        out_name = f"{counter:04d}.png"
        cv2.imwrite(os.path.join(output_image_dir, out_name), aug_img)
        cv2.imwrite(os.path.join(output_mask_dir, out_name), aug_mask)
        counter += 1
    
    print(f"[{idx}/{total_files}] ✅ {fname} → 生成 {2 + num_augment} 个版本 (0000-{counter-1:04d})")

print("=" * 60)
print(f"✅ 数据增强完成！")
print(f"📂 输出目录: {output_base_dir}")
print(f"   - image/: {counter} 张图片")
print(f"   - mask/:  {counter} 张mask")
print(f"📝 命名: 0000.png ~ {counter-1:04d}.png")
print("=" * 60)
