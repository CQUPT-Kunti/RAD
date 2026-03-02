import os
import numpy as np
from collections import Counter
from datasets import load_dataset, Image as HFImage


def split_image_and_mask_same_order(train_img_dir, train_mask_dir, cache_dir=None, test_size=0.1, seed=42):
    # ====== DEBUG：打印实际传入的路径 ======
    print(f"[DEBUG] train_img_dir  = {train_img_dir}")
    print(f"[DEBUG] train_mask_dir = {train_mask_dir}")
    
    # ====== 自动矫正：如果传入的是父目录，强制指向 mask 子目录 ======
    if os.path.basename(train_mask_dir) != "mask" and os.path.isdir(os.path.join(train_mask_dir, "mask")):
        train_mask_dir = os.path.join(train_mask_dir, "mask")
        print(f"[AutoFix] train_mask_dir corrected to: {train_mask_dir}")
    
    # 同理，确保 train_img_dir 指向正确的图片目录（如果需要的话）
    if os.path.basename(train_img_dir) != "origin" and os.path.isdir(os.path.join(train_img_dir, "origin")):
        train_img_dir = os.path.join(train_img_dir, "origin")
        print(f"[AutoFix] train_img_dir corrected to: {train_img_dir}")
    # ====== 矫正结束 ======

    img_ds = load_dataset("imagefolder", data_dir=train_img_dir, cache_dir=cache_dir, split="train")
    msk_ds = load_dataset("imagefolder", data_dir=train_mask_dir, cache_dir=cache_dir, split="train")

    img_ds = img_ds.cast_column("image", HFImage(decode=False))
    msk_ds = msk_ds.cast_column("image", HFImage(decode=False))

    def add_fname(ex):
        ex["fname"] = os.path.basename(ex["image"]["path"])
        return ex

    img_ds = img_ds.map(add_fname)
    msk_ds = msk_ds.map(add_fname)

    # ====== 数量/重复打印 ======
    print(f"[Count] images: {len(img_ds)}")
    print(f"[Count] masks(raw): {len(msk_ds)}")

    c = Counter(msk_ds["fname"])
    dup_names = [k for k, v in c.items() if v > 1]
    print(f"[Count] mask duplicate filenames: {len(dup_names)}")
    if dup_names:
        top = sorted([(k, c[k]) for k in dup_names], key=lambda x: -x[1])[:10]
        print(f"[DupTop10] {top}")
        # 打印一个重复文件名对应的前几个路径，看看重复来自哪里
        ex_name = top[0][0]
        ex_paths = [msk_ds[i]["image"]["path"] for i, n in enumerate(msk_ds["fname"]) if n == ex_name][:5]
        print(f"[DupExample] fname={ex_name} paths={ex_paths}")
    # ====== 打印结束 ======

    mask_map = {}
    dup = []
    for i, name in enumerate(msk_ds["fname"]):
        if name in mask_map:
            dup.append(name)
        else:
            mask_map[name] = i

    aligned_mask_indices = []
    missing = []
    for name in img_ds["fname"]:
        if name not in mask_map:
            missing.append(name)
        else:
            aligned_mask_indices.append(mask_map[name])

    if missing:
        raise ValueError(f"Missing {len(missing)} masks. Example: {missing[:10]}")

    if dup:
        print(f"[Warn] mask duplicate filenames: {len(set(dup))} (show 10) -> {sorted(set(dup))[:10]}")

    aligned_msk_ds = msk_ds.select(aligned_mask_indices)
    print(f"[Count] masks(aligned): {len(aligned_msk_ds)}")

    N = len(img_ds)
    n_test = int(np.ceil(test_size * N)) if isinstance(test_size, float) else int(test_size)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    test_idx = perm[:n_test].tolist()
    train_idx = perm[n_test:].tolist()

    dataset = img_ds.select(train_idx)
    val_dataset = img_ds.select(test_idx)
    mask_dataset = aligned_msk_ds.select(train_idx)
    val_mask_dataset = aligned_msk_ds.select(test_idx)

    dataset = dataset.cast_column("image", HFImage(decode=True))
    val_dataset = val_dataset.cast_column("image", HFImage(decode=True))
    mask_dataset = mask_dataset.cast_column("image", HFImage(decode=True))
    val_mask_dataset = val_mask_dataset.cast_column("image", HFImage(decode=True))

    return dataset, val_dataset, mask_dataset, val_mask_dataset
