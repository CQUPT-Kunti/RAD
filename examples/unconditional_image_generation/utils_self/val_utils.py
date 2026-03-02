import os
import copy
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

from diffusers.pipelines.localddpm.inpainting_pipeline_localddpm import InPaintLocalDDPMPipeline
from diffusers.utils.noise_gen import generate_perlin_noise_2d
from diffusers.schedulers.scheduling_localddpm import LocalDDPMScheduler

# 和 train_RAD3_val.py 里保持一致的 import 路径
from diffusers.utils.set_random_steps import set_random_steps as setrandomsteps


def _tensor_to_pil(x: torch.Tensor) -> Image.Image:
    """
    x: torch.Tensor, shape (3, H, W), value in [-1, 1]
    """
    x = (x.float() * 0.5 + 0.5).clamp(0, 1)
    x = (x.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(x)


def _mask_to_pil(m: torch.Tensor) -> Image.Image:
    """
    m: torch.Tensor, shape (H, W) or (1, H, W), value in [0, 1]
    """
    if m.ndim == 3:
        m = m[0]
    m = m.float().clamp(0, 1).cpu().numpy()
    m = (m * 255).astype(np.uint8)
    return Image.fromarray(m)


def _ensure_scheduler_steps(val_scheduler, noise_scheduler, args):
    """
    让 val_scheduler 具备 pipeline 需要的 m_steps（以及可能的 om_steps/random_steps）。
    优先从训练的 noise_scheduler 拷贝；没有就用 setrandomsteps(args) 重建。
    """
    # 1) m_steps（pipeline 明确会用到）
    if hasattr(noise_scheduler, "m_steps"):
        val_scheduler.m_steps = copy.deepcopy(noise_scheduler.m_steps)
    elif hasattr(noise_scheduler, "msteps"):
        # 兼容你们代码里可能存在的命名
        val_scheduler.m_steps = copy.deepcopy(noise_scheduler.msteps)
    else:
        # 兜底：重建
        randomsteps, msteps, omsteps = setrandomsteps(args)
        val_scheduler.m_steps = msteps

    # 2) om_steps（有的实现会用到；不一定必须，但拷贝/重建更稳）
    if hasattr(noise_scheduler, "om_steps"):
        val_scheduler.om_steps = copy.deepcopy(noise_scheduler.om_steps)
    elif hasattr(noise_scheduler, "omsteps"):
        val_scheduler.om_steps = copy.deepcopy(noise_scheduler.omsteps)
    else:
        randomsteps, msteps, omsteps = setrandomsteps(args)
        val_scheduler.om_steps = omsteps

    # 3) random_steps（同理，尽量补齐）
    if hasattr(noise_scheduler, "random_steps"):
        val_scheduler.random_steps = copy.deepcopy(noise_scheduler.random_steps)
    elif hasattr(noise_scheduler, "randomsteps"):
        val_scheduler.random_steps = copy.deepcopy(noise_scheduler.randomsteps)
    else:
        randomsteps, msteps, omsteps = setrandomsteps(args)
        val_scheduler.random_steps = randomsteps


def run_val_sampling(
    accelerator,
    model,
    noise_scheduler,
    valdataset,
    output_dir,
    step_id,
    resolution,
    blur_sigma,
    num_inference_steps,
    num_images=5,
    seed=0,
    dtype=torch.float32,
    args=None,
):
    """
    保存目录结构：
      output_dir/val/<step_id>/

    每次保存 N 张，每张 3 个文件：
      00_input.png, 00_mask.png, 00_output.png
      01_input.png, ...
    """
    if not accelerator.is_main_process:
        return

    if args is None:
        raise ValueError("run_val_sampling: args is None, please pass args from training script.")

    save_dir = os.path.join(output_dir, "val", str(step_id))
    os.makedirs(save_dir, exist_ok=True)
    accelerator.print(f"[VAL] saving to: {save_dir}")

    # unwrap + eval
    unet = accelerator.unwrap_model(model)
    was_training = unet.training
    unet.eval()

    # 关键：验证用独立 scheduler，避免污染训练 scheduler
    val_scheduler = LocalDDPMScheduler.from_config(noise_scheduler.config)

    # 关键：补齐 pipeline 需要的 runtime 字段（m_steps 等）
    _ensure_scheduler_steps(val_scheduler, noise_scheduler, args)

    pipe = InPaintLocalDDPMPipeline(unet=unet, scheduler=val_scheduler).to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    # 固定随机性（可选）
    if seed is not None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

    # 取一个 batch 做可视化
    valloader = DataLoader(valdataset, batch_size=int(num_images), shuffle=False)
    batch = next(iter(valloader))
    image = batch["input"].to(accelerator.device, dtype=dtype)

    # 用真实 batch size，避免最后一个 batch 不满
    bs = int(image.shape[0])

    mask = generate_perlin_noise_2d(
        (bs, int(resolution), int(resolution)),
        rand=True,
        sig=blur_sigma,
    ).to(accelerator.device)

    with torch.no_grad():
        outputs = pipe(
            clean_image=image,
            mask=mask,
            num_inference_steps=int(num_inference_steps),
            output_type=np,
            args=args,
        )
        out_imgs = outputs.images

    for i in range(bs):
        _tensor_to_pil(image[i]).save(os.path.join(save_dir, f"{i:02d}_input.png"))
        _mask_to_pil(mask[i]).save(os.path.join(save_dir, f"{i:02d}_mask.png"))
        plt.imsave(os.path.join(save_dir, f"{i:02d}_output.png"), out_imgs[i])

    if was_training:
        unet.train()


def run_val_sampling_xray(
    accelerator,
    model,
    noise_scheduler,
    valdataset,
    val_mask_dataset,  # 新增：真实 mask dataset
    output_dir,
    step_id,
    resolution,
    blur_sigma,
    num_inference_steps,
    num_images=5,
    seed=0,
    dtype=torch.float32,
    args=None,
):
    """
    使用真实 mask 进行验证（不自动生成 Perlin 噪声）
    
    保存目录结构：
      output_dir/val_xray/<step_id>/
    
    每次保存 N 张，每张 3 个文件：
      00_input.png, 00_mask.png, 00_output.png
      01_input.png, ...
    """
    if not accelerator.is_main_process:
        return

    if args is None:
        raise ValueError("run_val_sampling_xray: args is None")

    save_dir = os.path.join(output_dir, "val_xray", str(step_id))
    os.makedirs(save_dir, exist_ok=True)
    accelerator.print(f"[VAL_XRAY] saving to: {save_dir}")

    # unwrap + eval
    unet = accelerator.unwrap_model(model)
    was_training = unet.training
    unet.eval()

    # 验证用独立 scheduler
    val_scheduler = LocalDDPMScheduler.from_config(noise_scheduler.config)
    _ensure_scheduler_steps(val_scheduler, noise_scheduler, args)

    pipe = InPaintLocalDDPMPipeline(unet=unet, scheduler=val_scheduler).to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    # 固定随机性
    if seed is not None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

    # 取一个 batch（图像 + 真实 mask）
    valloader = DataLoader(valdataset, batch_size=int(num_images), shuffle=False)
    val_mask_loader = DataLoader(val_mask_dataset, batch_size=int(num_images), shuffle=False)
    
    batch = next(iter(valloader))
    mask_batch = next(iter(val_mask_loader))
    
    image = batch["input"].to(accelerator.device, dtype=dtype)
    
    # 处理真实 mask（从 val_mask_dataset 来）
    real_masks = []
    for mask_img in mask_batch["image"]:
        import cv2
        mask_np = np.array(mask_img.convert("L"))  # 转灰度
        mask_resized = cv2.resize(mask_np, (int(resolution), int(resolution)), interpolation=cv2.INTER_NEAREST)
        mask_normalized = mask_resized.astype(np.float32) / 255.0  # 归一化到 [0,1]
        mask_tensor = torch.from_numpy(mask_normalized)  # [H, W]
        real_masks.append(mask_tensor)
    
    mask = torch.stack(real_masks).to(accelerator.device, dtype=dtype)  # [B, H, W]
    
    # 可选：高斯模糊（和训练保持一致）
# ====== 给 pipeline 用的 mask：强制 [B,1,H,W] ======
    merged_mask_4d = merged_mask
    if merged_mask_4d.ndim == 3:
        merged_mask_4d = merged_mask_4d.unsqueeze(1)  # [B,1,H,W]

    # ====== 可选：高斯模糊（保持 4D，不要 squeeze 回去）=====
    if blur_sigma > 0:
        from torchvision.transforms.functional import gaussian_blur
        kernel_size = int(blur_sigma * 6) | 1
        merged_mask_4d = gaussian_blur(merged_mask_4d, kernel_size=kernel_size, sigma=float(blur_sigma))

    # ====== 推理 ======
    with torch.no_grad():
        outputs = pipe(
            clean_image=image,
            mask=merged_mask_4d,   # 注意：这里用 merged_mask_4d
            num_inference_steps=int(num_inference_steps),
            output_type="np",
            args=args,
        )
        out_imgs = outputs.images

    for i in range(bs):
        _tensor_to_pil(image[i]).save(os.path.join(save_dir, f"{i:02d}_input.png"))
        _mask_to_pil(mask[i]).save(os.path.join(save_dir, f"{i:02d}_mask.png"))
        plt.imsave(os.path.join(save_dir, f"{i:02d}_output.png"), out_imgs[i])

    if was_training:
        unet.train()


def run_val_sampling_merge(
    accelerator,
    model,
    noise_scheduler,
    valdataset,
    val_mask_dataset,
    output_dir,
    step_id,
    resolution,
    blur_sigma,
    num_inference_steps,
    num_images=5,
    seed=0,
    dtype=torch.float32,
    args=None,
):
    """
    验证时使用和训练一样的mask合并策略（真实mask + 柏林噪声）
    
    保存目录结构：
      output_dir/val_merge/<step_id>/
    
    每次保存 N 张，每张 4 个文件：
      00_input.png, 00_real_mask.png, 00_merged_mask.png, 00_output.png
    """
    if not accelerator.is_main_process:
        return

    if args is None:
        raise ValueError("run_val_sampling_merge: args is None")

    save_dir = os.path.join(output_dir, "val_merge", str(step_id))
    os.makedirs(save_dir, exist_ok=True)
    accelerator.print(f"[VAL_MERGE] saving to: {save_dir}")

    # unwrap + eval
    unet = accelerator.unwrap_model(model)
    was_training = unet.training
    unet.eval()

    # 验证用独立 scheduler
    val_scheduler = LocalDDPMScheduler.from_config(noise_scheduler.config)
    _ensure_scheduler_steps(val_scheduler, noise_scheduler, args)

    pipe = InPaintLocalDDPMPipeline(unet=unet, scheduler=val_scheduler).to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    # 固定随机性
    if seed is not None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

    # 取一个 batch
    valloader = DataLoader(valdataset, batch_size=int(num_images), shuffle=False)
    val_mask_loader = DataLoader(val_mask_dataset, batch_size=int(num_images), shuffle=False)
    
    batch = next(iter(valloader))
    mask_batch = next(iter(val_mask_loader))
    
    image = batch["input"].to(accelerator.device, dtype=dtype)
    
    # ====== 处理真实mask ======
    import cv2
    real_masks = []
    for mask_img in mask_batch["image"]:
        mask_np = np.array(mask_img.convert("L"))
        mask_resized = cv2.resize(mask_np, (int(resolution), int(resolution)), interpolation=cv2.INTER_NEAREST)
        mask_normalized = mask_resized.astype(np.float32) / 255.0
        real_masks.append(torch.from_numpy(mask_normalized))
    
    real_mask = torch.stack(real_masks).to(accelerator.device, dtype=dtype)  # [B, H, W]
    
    # ====== 生成柏林噪声mask（和训练一样）======
    import sys
    PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if PROJ_ROOT not in sys.path:
        sys.path.insert(0, PROJ_ROOT)
    
    from mask_pel import make_field, field_to_mask_by_ratio
    
    bs = int(image.shape[0])
    
    perlin_field = make_field(
        batch_size=bs,
        resolution=int(resolution),
        device=accelerator.device,
        mode=args.perlin_mode,
        sigma=args.perlin_sigma,
        octaves=args.perlin_octaves,
    )
    
    perlin_mask, _, _ = field_to_mask_by_ratio(
        perlin_field,
        p_min=args.perlin_pmin,
        p_max=args.perlin_pmax
    )  # [B, H, W]
    
    # ====== 合并mask（和训练逻辑完全一致）======
    if args.mask_merge_strategy == "real_only":
        merged_mask = real_mask
    elif args.mask_merge_strategy == "perlin_only":
        merged_mask = perlin_mask
    elif args.mask_merge_strategy == "weighted_mix":
        merged_mask = args.mask_merge_alpha * real_mask + (1.0 - args.mask_merge_alpha) * perlin_mask
    elif args.mask_merge_strategy == "multiply":
        merged_mask = real_mask * perlin_mask
    elif args.mask_merge_strategy == "max":
        merged_mask = torch.max(real_mask, perlin_mask)
    elif args.mask_merge_strategy == "random_choice":
        if torch.rand(1).item() > 0.5:
            merged_mask = real_mask
        else:
            merged_mask = perlin_mask
    else:
        merged_mask = real_mask
    
    # ====== 可选：高斯模糊 ======
    if blur_sigma > 0:
        from torchvision.transforms.functional import gaussian_blur
        merged_mask = merged_mask.unsqueeze(1)  # [B, 1, H, W]
        kernel_size = int(blur_sigma * 6) | 1
        merged_mask = gaussian_blur(merged_mask, kernel_size=kernel_size, sigma=float(blur_sigma))
        merged_mask = merged_mask.squeeze(1)  # [B, H, W]
    
    # ====== 推理 ======
    with torch.no_grad():
        outputs = pipe(
            clean_image=image,
            mask=merged_mask,  # 用合并后的mask
            num_inference_steps=int(num_inference_steps),
            output_type="np",
            args=args,
        )
        out_imgs = outputs.images

    # ====== 保存结果（保存4张：input/real_mask/merged_mask/output）======
    for i in range(bs):
        _tensor_to_pil(image[i]).save(os.path.join(save_dir, f"{i:02d}_input.png"))
        _mask_to_pil(real_mask[i]).save(os.path.join(save_dir, f"{i:02d}_real_mask.png"))
        _mask_to_pil(merged_mask[i]).save(os.path.join(save_dir, f"{i:02d}_merged_mask.png"))
        plt.imsave(os.path.join(save_dir, f"{i:02d}_output.png"), out_imgs[i])

    if was_training:
        unet.train()


def run_val_sampling_merge_safe(
    accelerator,
    model,
    noise_scheduler,
    valdataset,
    val_mask_dataset,
    output_dir,
    step_id,
    resolution,
    blur_sigma,
    num_inference_steps,
    num_images=5,
    seed=0,
    dtype=torch.float32,
    args=None,
):
    """
    新版：不改你原来的 run_val_sampling_merge()，但更鲁棒：
    - val_mask_dataset 输出 PIL：用 collate_fn=lambda x: x 避免 default_collate 崩
    - val_mask_dataset 输出 Tensor：也能处理（不会再 mask_img.convert 报错）
    """
    if not accelerator.is_main_process:
        return

    if args is None:
        raise ValueError("run_val_sampling_merge_safe: args is None")

    save_dir = os.path.join(output_dir, "val_merge", str(step_id))
    os.makedirs(save_dir, exist_ok=True)
    accelerator.print(f"[VAL_MERGE_SAFE] saving to: {save_dir}")

    # unwrap + eval
    unet = accelerator.unwrap_model(model)
    was_training = unet.training
    unet.eval()

    # 验证用独立 scheduler
    val_scheduler = LocalDDPMScheduler.from_config(noise_scheduler.config)
    _ensure_scheduler_steps(val_scheduler, noise_scheduler, args)

    pipe = InPaintLocalDDPMPipeline(unet=unet, scheduler=val_scheduler).to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    # 固定随机性
    if seed is not None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

    # 取一个 batch
    valloader = DataLoader(valdataset, batch_size=int(num_images), shuffle=False)

    # 关键：mask loader 用 identity collate，避免 PIL 被默认 collate 报错
    val_mask_loader = DataLoader(
        val_mask_dataset,
        batch_size=int(num_images),
        shuffle=False,
        collate_fn=lambda x: x,   # 返回 list[example]
    )

    batch = next(iter(valloader))
    mask_batch = next(iter(val_mask_loader))   # list[dict]（每个 dict 里可能是 PIL 或 Tensor）

    image = batch["input"].to(accelerator.device, dtype=dtype)
    bs = int(image.shape[0])

    # ====== 处理真实mask（兼容 PIL / Tensor）======
    import cv2
    real_masks = []
    for ex in mask_batch:
        m = ex["image"]

        # Case A: PIL
        if hasattr(m, "convert"):
            mask_np = np.array(m.convert("L"))  # [H,W] uint8
            mask_resized = cv2.resize(
                mask_np, (int(resolution), int(resolution)), interpolation=cv2.INTER_NEAREST
            )
            mask_normalized = mask_resized.astype(np.float32) / 255.0
            real_masks.append(torch.from_numpy(mask_normalized))  # [H,W] float

        # Case B: Tensor
        elif isinstance(m, torch.Tensor):
            mt = m
            # 允许 [H,W] / [1,H,W]
            if mt.ndim == 3 and mt.shape[0] == 1:
                mt = mt.squeeze(0)
            elif mt.ndim != 2:
                raise ValueError(f"Unexpected mask tensor shape: {tuple(mt.shape)}")

            # mt 可能是 0~1，也可能是 0~255；做一个稳妥归一化
            mt = mt.detach().float().cpu()
            if mt.max() > 1.5:
                mt = mt / 255.0

            # resize（走 numpy/cv2）
            mask_np = (mt.clamp(0, 1).numpy() * 255).astype(np.uint8)
            mask_resized = cv2.resize(
                mask_np, (int(resolution), int(resolution)), interpolation=cv2.INTER_NEAREST
            )
            mask_normalized = mask_resized.astype(np.float32) / 255.0
            real_masks.append(torch.from_numpy(mask_normalized))

        else:
            raise TypeError(f"Unsupported mask type: {type(m)}")

    real_mask = torch.stack(real_masks).to(accelerator.device, dtype=dtype)  # [B, H, W]

    # ====== 生成柏林噪声mask（和你原函数一致）======
    import sys
    PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if PROJ_ROOT not in sys.path:
        sys.path.insert(0, PROJ_ROOT)

    from mask_pel import make_field, field_to_mask_by_ratio

    perlin_field = make_field(
        batch_size=bs,
        resolution=int(resolution),
        device=accelerator.device,
        mode=args.perlin_mode,
        sigma=args.perlin_sigma,
        octaves=args.perlin_octaves,
    )
    perlin_mask, _, _ = field_to_mask_by_ratio(
        perlin_field,
        p_min=args.perlin_pmin,
        p_max=args.perlin_pmax,
    )  # [B,H,W]

    # ====== 合并mask（和你原函数一致）======
    if args.mask_merge_strategy == "real_only":
        merged_mask = real_mask
    elif args.mask_merge_strategy == "perlin_only":
        merged_mask = perlin_mask
    elif args.mask_merge_strategy == "weighted_mix":
        merged_mask = args.mask_merge_alpha * real_mask + (1.0 - args.mask_merge_alpha) * perlin_mask
    elif args.mask_merge_strategy == "multiply":
        merged_mask = real_mask * perlin_mask
    elif args.mask_merge_strategy == "max":
        merged_mask = torch.max(real_mask, perlin_mask)
    elif args.mask_merge_strategy == "random_choice":
        merged_mask = real_mask if torch.rand(1).item() > 0.5 else perlin_mask
    else:
        merged_mask = real_mask

    # ====== 可选：高斯模糊 ======
    if blur_sigma > 0:
        from torchvision.transforms.functional import gaussian_blur
        merged_mask = merged_mask.unsqueeze(1)  # [B,1,H,W]
        kernel_size = int(blur_sigma * 6) | 1
        merged_mask = gaussian_blur(merged_mask, kernel_size=kernel_size, sigma=float(blur_sigma))
        merged_mask = merged_mask.squeeze(1)    # [B,H,W]

    # ====== 推理 ======
    with torch.no_grad():
        outputs = pipe(
            clean_image=image,
            mask=merged_mask,
            num_inference_steps=int(num_inference_steps),
            output_type="np",
            args=args,
        )
        out_imgs = outputs.images

    # ====== 保存 ======
    for i in range(bs):
        _tensor_to_pil(image[i]).save(os.path.join(save_dir, f"{i:02d}_input.png"))
        _mask_to_pil(real_mask[i]).save(os.path.join(save_dir, f"{i:02d}_real_mask.png"))
        _mask_to_pil(merged_mask[i]).save(os.path.join(save_dir, f"{i:02d}_merged_mask.png"))
        plt.imsave(os.path.join(save_dir, f"{i:02d}_output.png"), out_imgs[i])

    if was_training:
        unet.train()




def run_val_sampling_merge_v2(
    accelerator,
    model,
    noise_scheduler,
    valdataset,
    val_mask_dataset,
    output_dir,
    step_id,
    resolution,
    blur_sigma,
    num_inference_steps,
    num_images=5,
    seed=0,
    dtype=torch.float32,
    args=None,
):
    """
    新版验证：不依赖 _ensure_scheduler_steps，不修改旧函数，
    自己构建一个全新的 val_scheduler，避免形状冲突。

    功能：和 run_val_sampling_merge 一样，也是
      - 实图像 batch
      - 真实 mask + Perlin mask 按策略 merge
      - 保存 input / real_mask / merged_mask / output
    """

    if not accelerator.is_main_process:
        return

    if args is None:
        raise ValueError("run_val_sampling_merge_v2: args is None")

    save_dir = os.path.join(output_dir, "val_merge", str(step_id))
    os.makedirs(save_dir, exist_ok=True)
    accelerator.print(f"[VAL_MERGE_V2] saving to: {save_dir}")

    # -------- 1. unwrap + eval --------
    unet = accelerator.unwrap_model(model)
    was_training = unet.training
    unet.eval()

    # -------- 2. 创建“全新”的 scheduler（不从训练 scheduler 拷 m_steps 等）--------
    #    只用 config + setrandomsteps(args) 初始化，避免内部状态带有旧的 batch 形状。
    val_scheduler = LocalDDPMScheduler.from_config(noise_scheduler.config)
    randomsteps, msteps, omsteps = setrandomsteps(args)
    val_scheduler.m_steps = msteps
    val_scheduler.om_steps = omsteps
    val_scheduler.random_steps = randomsteps

    pipe = InPaintLocalDDPMPipeline(unet=unet, scheduler=val_scheduler).to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    # -------- 3. 固定随机性 --------
    if seed is not None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

    # -------- 4. 取一个 batch（图像 + mask）--------
    valloader = DataLoader(valdataset, batch_size=int(num_images), shuffle=False)

    # 关键：mask loader 用 identity collate，避免 PIL 被 default_collate 报错
    val_mask_loader = DataLoader(
        val_mask_dataset,
        batch_size=int(num_images),
        shuffle=False,
        collate_fn=lambda x: x,  # 返回 list[example]
    )

    batch = next(iter(valloader))
    mask_batch = next(iter(val_mask_loader))  # list[dict]

    image = batch["input"].to(accelerator.device, dtype=dtype)
    bs = int(image.shape[0])

    # -------- 5. 处理真实 mask（兼容 PIL / Tensor）--------
    import cv2
    real_masks = []
    for ex in mask_batch:
        m = ex["image"]

        # Case A: PIL
        if hasattr(m, "convert"):
            mask_np = np.array(m.convert("L"))  # [H,W] uint8
            mask_resized = cv2.resize(
                mask_np, (int(resolution), int(resolution)), interpolation=cv2.INTER_NEAREST
            )
            mask_normalized = mask_resized.astype(np.float32) / 255.0
            real_masks.append(torch.from_numpy(mask_normalized))  # [H,W] float

        # Case B: Tensor
        elif isinstance(m, torch.Tensor):
            mt = m
            # 允许 [H,W] / [1,H,W]
            if mt.ndim == 3 and mt.shape[0] == 1:
                mt = mt.squeeze(0)
            elif mt.ndim != 2:
                raise ValueError(f"Unexpected mask tensor shape: {tuple(mt.shape)}")

            mt = mt.detach().float().cpu()
            if mt.max() > 1.5:  # 若是 0~255，则归一化到 0~1
                mt = mt / 255.0

            mask_np = (mt.clamp(0, 1).numpy() * 255).astype(np.uint8)
            mask_resized = cv2.resize(
                mask_np, (int(resolution), int(resolution)), interpolation=cv2.INTER_NEAREST
            )
            mask_normalized = mask_resized.astype(np.float32) / 255.0
            real_masks.append(torch.from_numpy(mask_normalized))

        else:
            raise TypeError(f"Unsupported mask type: {type(m)}")

    real_mask = torch.stack(real_masks).to(accelerator.device, dtype=dtype)  # [B, H, W]

    # -------- 6. 生成 Perlin mask（和训练一致）--------
    import sys
    PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if PROJ_ROOT not in sys.path:
        sys.path.insert(0, PROJ_ROOT)

    from mask_pel import make_field, field_to_mask_by_ratio

    perlin_field = make_field(
        batch_size=bs,
        resolution=int(resolution),
        device=accelerator.device,
        mode=args.perlin_mode,
        sigma=args.perlin_sigma,
        octaves=args.perlin_octaves,
    )
    perlin_mask, _, _ = field_to_mask_by_ratio(
        perlin_field,
        p_min=args.perlin_pmin,
        p_max=args.perlin_pmax,
    )  # [B,H,W]

    # -------- 7. 按策略合并 mask（和训练逻辑相同）--------
    if args.mask_merge_strategy == "real_only":
        merged_mask = real_mask
    elif args.mask_merge_strategy == "perlin_only":
        merged_mask = perlin_mask
    elif args.mask_merge_strategy == "weighted_mix":
        merged_mask = args.mask_merge_alpha * real_mask + (1.0 - args.mask_merge_alpha) * perlin_mask
    elif args.mask_merge_strategy == "multiply":
        merged_mask = real_mask * perlin_mask
    elif args.mask_merge_strategy == "max":
        merged_mask = torch.max(real_mask, perlin_mask)
    elif args.mask_merge_strategy == "random_choice":
        merged_mask = real_mask if torch.rand(1).item() > 0.5 else perlin_mask
    else:
        merged_mask = real_mask

    # -------- 8. 给 pipeline 用的 mask：统一成 [B,1,H,W]，可选 blur --------
    merged_mask_4d = merged_mask
    if merged_mask_4d.ndim == 3:
        merged_mask_4d = merged_mask_4d.unsqueeze(1)  # [B,1,H,W]

    if blur_sigma > 0:
        from torchvision.transforms.functional import gaussian_blur
        kernel_size = int(blur_sigma * 6) | 1
        merged_mask_4d = gaussian_blur(
            merged_mask_4d,
            kernel_size=kernel_size,
            sigma=float(blur_sigma),
        )  # 仍是 [B,1,H,W]

    # -------- 9. 推理 --------
    with torch.no_grad():
        outputs = pipe(
            clean_image=image,
            mask=merged_mask_4d,
            num_inference_steps=int(num_inference_steps),
            output_type="np",
            args=args,
        )
        out_imgs = outputs.images

    # -------- 10. 保存结果 --------
    for i in range(bs):
        _tensor_to_pil(image[i]).save(os.path.join(save_dir, f"{i:02d}_input.png"))
        _mask_to_pil(real_mask[i]).save(os.path.join(save_dir, f"{i:02d}_real_mask.png"))
        _mask_to_pil(merged_mask[i]).save(os.path.join(save_dir, f"{i:02d}_merged_mask.png"))
        plt.imsave(os.path.join(save_dir, f"{i:02d}_output.png"), out_imgs[i])

    if was_training:
        unet.train()
