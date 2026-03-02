#!/usr/bin/env python3
"""
convert_to_official_format.py (updated to automatically match mask_XXXX.png <-> image_XXXX.*)
"""

from pathlib import Path
import argparse
import shutil
import sys
from PIL import Image

IMG_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
MASK_EXTS = IMG_EXTS


def find_files_by_ext(directory, exts):
    p = Path(directory).resolve()
    if not p.exists():
        return []
    return [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts]


def build_map(original_dir, mask_dir):
    images = find_files_by_ext(original_dir, IMG_EXTS)
    masks = find_files_by_ext(mask_dir, MASK_EXTS)

    # 将 mask 按 stem 映射到 list
    mask_map = {}
    for m in masks:
        if m.stem not in mask_map:
            mask_map[m.stem] = []
        mask_map[m.stem].append(m)

    pairs = {}
    for im in images:
        matched_mask = None
        # 优先完全匹配 stem
        if im.stem in mask_map:
            candidates = mask_map[im.stem]
            for c in candidates:
                if c.suffix.lower() == im.suffix.lower():
                    matched_mask = c
                    break
            if matched_mask is None:
                matched_mask = candidates[0]
        else:
            # 自动匹配 mask_XXXX -> image_XXXX
            if im.stem.startswith('image_'):
                suffix = im.stem[6:]  # XXXX
                candidate_stem = 'mask_' + suffix
                if candidate_stem in mask_map:
                    matched_mask = mask_map[candidate_stem][0]
        pairs[im.stem] = (im, matched_mask)
    return pairs


def ensure_dirs(dst_root, modes):
    for mode in modes:
        (dst_root / mode / 'images').mkdir(parents=True, exist_ok=True)
        (dst_root / mode / 'masks').mkdir(parents=True, exist_ok=True)


def copy_or_link(src, dst, method='copy'):
    if method == 'symlink':
        if dst.exists():
            dst.unlink()
        dst.symlink_to(src)
    else:
        shutil.copy2(src, dst)


def resize_image(in_path, out_path, size):
    im = Image.open(in_path)
    im = im.convert('RGB')
    im = im.resize((size, size), Image.LANCZOS)
    im.save(out_path)


def process_mask(in_path, out_path, size=None):
    im = Image.open(in_path)
    im = im.convert('L')
    if size:
        im = im.resize((size, size), Image.NEAREST)
    bw = im.point(lambda p: 255 if p > 128 else 0)
    bw.save(out_path)


def main():
    parser = argparse.ArgumentParser(description='Convert original/mask -> thick/box/extreme structure')
    parser.add_argument('--src', required=True, help='source directory that contains original/ and mask/')
    parser.add_argument('--dst', required=True, help='destination root (will be created)')
    parser.add_argument('--modes', nargs='+', choices=['thick', 'box', 'extreme'], default=['thick'], help='which mask categories to populate')
    parser.add_argument('--method', choices=['copy', 'symlink'], default='copy', help='copy files or create symlinks')
    parser.add_argument('--resize', type=int, default=0, help='resize images and masks to SIZE x SIZE (0 = no resize)')
    parser.add_argument('--dry-run', action='store_true', help='do not write files, just show what would be done')
    args = parser.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    orig_dir = src / 'original'
    mask_dir = src / 'mask'

    print(f"Resolved src dir: {src}")
    print(f"Looking for original dir at: {orig_dir}")
    print(f"Looking for mask dir at: {mask_dir}")

    if not orig_dir.exists():
        print(f"ERROR: source original dir not found: {orig_dir}")
        sys.exit(1)
    if not mask_dir.exists():
        print(f"WARNING: source mask dir not found: {mask_dir}  (will proceed but masks may be missing)")

    pairs = build_map(orig_dir, mask_dir)
    total_images = len(pairs)
    print(f"Found {total_images} images in {orig_dir}")

    ensure_dirs(dst, args.modes)

    missing_masks = []
    processed = 0

    for stem, (img_path, mask_path) in pairs.items():
        for mode in args.modes:
            dst_img = dst / mode / 'images' / img_path.name
            dst_mask = dst / mode / 'masks' / (mask_path.name if mask_path is not None else (stem + '.png'))

            if args.dry_run:
                print(f"[DRY] {img_path} -> {dst_img}")
                if mask_path:
                    print(f"[DRY] {mask_path} -> {dst_mask}")
                else:
                    print(f"[DRY] missing mask for {stem}")
                continue

            if args.resize:
                resize_image(img_path, dst_img, args.resize)
            else:
                copy_or_link(img_path, dst_img, method=args.method)

            if mask_path:
                if args.resize:
                    process_mask(mask_path, dst_mask, size=args.resize)
                else:
                    copy_or_link(mask_path, dst_mask, method=args.method)
            else:
                missing_masks.append(stem)

        processed += 1

    print('\n=== Summary ===')
    print(f'Images processed: {processed}')
    if missing_masks:
        print(f'Missing masks for {len(missing_masks)} images. Examples: {missing_masks[:10]}')
    else:
        print('All images had matching masks.')
    print(f"Output written to: {dst} (modes: {', '.join(args.modes)})")
    print('Note: this script does NOT change mask semantics; if you need to generate box/ extreme-style masks automatically, that is a different operation.')


if __name__ == '__main__':
    main()
