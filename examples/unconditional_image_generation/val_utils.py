import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader

from diffusers.pipelines.localddpm.inpainting_pipeline_localddpm import InPaintLocalDDPMPipeline
from diffusers.utils.noise_gen import generate_perlin_noise_2d


def _tensor_to_pil(x):
    """
    x: torch.Tensor, shape (3, H, W), value in [-1, 1]
    """
    x = (x.float() * 0.5 + 0.5).clamp(0, 1)
    x = (x.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return Image.fromarray(x)


def _mask_to_pil(m):
    """
    m: torch.Tensor, shape (H, W) or (1, H, W), value in [0, 1]
    """
    if m.ndim == 3:
        m = m[0]
    m = m.float().clamp(0, 1).cpu().numpy()
    m = (m * 255).astype(np.uint8)
    return Image.fromarray(m)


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
):
    """
    保存目录结构：
      output_dir/val/<step_id>/

    每次保存 num_images 张，每张 3 个文件：
      00_input.png, 00_mask.png, 00_output.png
      01_input.png, ...
    """
    if not accelerator.is_main_process:
        return

    save_dir = os.path.join(output_dir, "val", str(step_id))
    os.makedirs(save_dir, exist_ok=True)

    unet = accelerator.unwrap_model(model)
    was_training = unet.training
    unet.eval()

    pipe = InPaintLocalDDPMPipeline(unet=unet, scheduler=noise_scheduler)
    pipe = pipe.to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)

    bs = int(num_images)
    valloader = DataLoader(valdataset, batch_size=bs, shuffle=False)
    batch = next(iter(valloader))
    image = batch["input"].to(accelerator.device, dtype=dtype)

    mask = generate_perlin_noise_2d(bs, resolution, resolution, rand=True, sig=blur_sigma).to(accelerator.device)

    gen = torch.Generator(device=accelerator.device).manual_seed(int(seed))

    with torch.no_grad():
        outputs = pipe(
            image=image,
            mask_image=mask,
            num_inference_steps=int(num_inference_steps),
            generator=gen,
            output_type="pil",
        )
        out_imgs = outputs.images

    for i in range(bs):
        _tensor_to_pil(image[i]).save(os.path.join(save_dir, f"{i:02d}_input.png"))
        _mask_to_pil(mask[i]).save(os.path.join(save_dir, f"{i:02d}_mask.png"))
        out_imgs[i].save(os.path.join(save_dir, f"{i:02d}_output.png"))

    if was_training:
        unet.train()
