#!/usr/bin/env bash
set -euo pipefail
set -x

# ----------------------------
# 环境变量
# ----------------------------
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

# ----------------------------
# 脚本目录 & 模型目录
# ----------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# OUT_DIR="${SCRIPT_DIR}/ddpm-model-huggan/flowers-102-categories-256/Local-flowers-102-categories-2000-1000_lora_rank_16"

OUT_DIR="${SCRIPT_DIR}/ddpm-model-huggan/flowers-102-categories-256/Local-flowers-102-categories-2000-1000_scratch_full_unet-1"


CKPT="checkpoint-230000"

# 这里使用之前转换好的 thick/box/extreme 数据目录
VAL_DIR="${SCRIPT_DIR}/data/official-X-ray"

# pretrained 模型路径必须指向含 config.json 的 unet 子目录
PRETRAIN_DIR="${OUT_DIR}/${CKPT}/unet"

# # ----------------------------
# # 自检
# # ----------------------------
# ls -al "${OUT_DIR}" | head -n 30
# test -d "${OUT_DIR}/${CKPT}"
# test -d "${OUT_DIR}/${CKPT}/unet"
# test -f "${OUT_DIR}/${CKPT}/unet/config.json"

# ----------------------------
# 启动 inpaint.py
# ----------------------------
# accelerate launch --num_processes 1 inpaint.py \
#   --pretrained_model_name_or_path "${PRETRAIN_DIR}" \
#   --resume_from_checkpoint "${CKPT}" \
#   --output_dir "${OUT_DIR}" \
#   --val_data_path "${VAL_DIR}" \
#   --dataset_name "huggan/flowers-102-categories" \
#   --rank 16 \
#   --ddpm_num_inference_steps 2000 \
#   --num_samples 100 \
#   --train_batch_size 1 \
#   --seed 42 \


# accelerate launch --num_processes 1 inpaint_val.py \
#   --pretrained_model_name_or_path "${OUT_DIR}/${CKPT}/unet" \
#   --unet_weights_path "${OUT_DIR}/${CKPT}/unet/diffusion_pytorch_model.safetensors" \
#   --unet_config_dir "${PRETRAIN_DIR}/" \
#   --output_dir "${OUT_DIR}" \
#   --val_data_path "${VAL_DIR}" \
#   --ddpm_num_inference_steps 100 \
#   --num_samples 100 \
#   --train_batch_size 1 \
#   --seed 42


accelerate launch --num_processes 1 inpaint_val.py \
  --pretrained_model_name_or_path "${OUT_DIR}/${CKPT}/unet" \
  --unet_weights_path "${OUT_DIR}/${CKPT}/unet/diffusion_pytorch_model.safetensors" \
  --unet_config_dir "${OUT_DIR}/${CKPT}/unet" \
  --val_data_path "${VAL_DIR}" \
  --dataset_name "huggan/flowers-102-categories" \
  --resolution 256 \
  --rank 16 \
  --output_dir "${OUT_DIR}" \
  --resume_from_checkpoint "" \
  --ddpm_num_inference_steps 1000 \
  --num_samples 100 \
  --train_batch_size 1 \
