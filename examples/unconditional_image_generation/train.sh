#!/usr/bin/env bash

# 可以直接跑

export CUDA_VISIBLE_DEVICES=1
export TOKENIZERS_PARALLELISM=false

# accelerate launch train_RAD.py \
#   --train_data_dir ../../data/images \
#   --resolution 768 \
#   --output_dir X-ray-debug \
#   --train_batch_size 1 \
#   --gradient_accumulation_steps 1 \
#   --num_train_epochs 1 \
#   --learning_rate 1e-4 \
#   --lr_scheduler constant \
#   --lr_warmup_steps 0 \
#   --dataloader_num_workers 0 \
#   --use_ema \
#   --ddpm_num_steps 1000 \
#   --validation_prompt "X-ray of scoliosis" \
#   --validation_epochs 1 \
#   --num_validation_images 1


# accelerate launch train_RAD2.py \
#   --dataset_name="huggan/flowers-102-categories" \
#   --resolution=256 --center_crop --random_flip \
#   --output_dir="ddpm-ema-flowers-64" \
#   --train_batch_size=10 \
#   --num_train_epochs=100 \
#   --gradient_accumulation_steps=1 \
#   --use_ema \
#   --learning_rate=1e-5 \
#   --lr_warmup_steps=500 \
#   --mixed_precision=no \
#   --ddpm_num_steps 2000


accelerate launch train_RAD3.py \
  --dataset_name="huggan/flowers-102-categories" \
  --resolution=256 --center_crop --random_flip \
  --output_dir="ddpm-full-flowers-64" \
  --train_batch_size=10 \
  --num_train_epochs=100 \
  --gradient_accumulation_steps=1 \
  --learning_rate=1e-5 \
  --lr_warmup_steps=500 \
  --mixed_precision=no \
  --ddpm_num_steps=2000
