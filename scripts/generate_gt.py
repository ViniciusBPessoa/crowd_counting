"""Generate density map and weight map ground-truth .npy files.

Suporta ShanghaiTech (Part A/B) e UCF-QNRF_ECCV18.

Para cada imagem, lê as anotações .mat e gera:
  density/<stem>.npy  – density map via Gaussian fixo (σ=4), mesmo tamanho da imagem
  weight/<stem>.npy   – weight map = min(probability_map, attention_map)

Uso:
    uv run python scripts/generate_gt.py --dataset shanghaitech --part A B
    uv run python scripts/generate_gt.py --dataset qnrf
    uv run python scripts/generate_gt.py --dataset qnrf --split Train Test
"""

import argparse
import os
import numpy as np
import scipy.io
import scipy.ndimage
from PIL import Image
from pathlib import Path


SIGMA = 4   # fixed Gaussian sigma (paper Section 4.4)


def load_points_shanghaitech(mat_path):
    """Retorna array (N, 2) de (x, y) para arquivos .mat do ShanghaiTech."""
    mat = scipy.io.loadmat(mat_path)
    # ShanghaiTech: mat['image_info'][0,0][0,0][0]
    points = mat['image_info'][0, 0][0, 0][0].astype(np.float32)
    return points  # (N, 2): col x, row y


def load_points_qnrf(mat_path):
    """Retorna array (N, 2) de (x, y) para arquivos _ann.mat do UCF-QNRF."""
    mat = scipy.io.loadmat(mat_path)
    # UCF-QNRF: mat['annPoints'] shape (N, 2) direto
    points = mat['annPoints'].astype(np.float32)
    return points  # (N, 2): col x, row y


def make_density_map(h, w, points):
    """Gaussian-blurred point map: D_GT = Σ δ(x-xᵢ) * G(0, σ²)."""
    density = np.zeros((h, w), dtype=np.float32)
    for pt in points:
        x, y = int(round(pt[0])), int(round(pt[1]))
        x = np.clip(x, 0, w - 1)
        y = np.clip(y, 0, h - 1)
        density[y, x] += 1.0
    density = scipy.ndimage.gaussian_filter(density, sigma=SIGMA)
    return density


def make_weight_map(density_map, points, h, w):
    """Weight map = min(probability_map, attention_map).

    probability_map: per-pixel Gaussian centred on each head, normalised to [0,1].
    attention_map:   binary mask (head region) smoothed with a wider Gaussian.
    """
    prob = np.zeros((h, w), dtype=np.float32)
    attn = np.zeros((h, w), dtype=np.float32)

    for pt in points:
        x, y = int(round(pt[0])), int(round(pt[1]))
        x = np.clip(x, 0, w - 1)
        y = np.clip(y, 0, h - 1)
        prob[y, x] += 1.0
        attn[y, x] = 1.0

    # probability map: Gaussian with sigma proportional to local density
    prob = scipy.ndimage.gaussian_filter(prob, sigma=SIGMA * 2)
    if prob.max() > 0:
        prob /= prob.max()

    # attention map: binary region smoothed
    attn = scipy.ndimage.gaussian_filter(attn, sigma=SIGMA * 4)
    if attn.max() > 0:
        attn /= attn.max()

    weight = np.minimum(prob, attn).astype(np.float32)
    return weight


def _process_image(img_path, mat_path, density_dir, weight_dir, load_fn):
    stem    = os.path.splitext(os.path.basename(img_path))[0]
    img     = Image.open(img_path)
    w, h    = img.size
    points  = load_fn(mat_path)
    density = make_density_map(h, w, points)
    weight  = make_weight_map(density, points, h, w)
    np.save(os.path.join(density_dir, stem + '.npy'), density)
    np.save(os.path.join(weight_dir,  stem + '.npy'), weight)


def process_split_shanghaitech(part_dir, split):
    split_dir   = os.path.join(part_dir, f'{split}_data')
    img_dir     = os.path.join(split_dir, 'images')
    gt_dir      = os.path.join(split_dir, 'ground_truth')
    density_dir = os.path.join(split_dir, 'density')
    weight_dir  = os.path.join(split_dir, 'weight')

    os.makedirs(density_dir, exist_ok=True)
    os.makedirs(weight_dir,  exist_ok=True)

    img_files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    print(f"  {split}: {len(img_files)} imagens")

    for fname in img_files:
        stem     = os.path.splitext(fname)[0]
        img_path = os.path.join(img_dir, fname)
        mat_path = os.path.join(gt_dir, f'GT_{stem}.mat')
        _process_image(img_path, mat_path, density_dir, weight_dir, load_points_shanghaitech)

    print(f"  -> salvo em {density_dir} e {weight_dir}")


def process_split_qnrf(qnrf_root, split):
    """Processa Train ou Test do UCF-QNRF.

    Estrutura esperada:
        data/UCF-QNRF_ECCV18/Test/img_0001.jpg
        data/UCF-QNRF_ECCV18/Test/img_0001_ann.mat
    """
    split_dir   = os.path.join(qnrf_root, split)
    density_dir = os.path.join(split_dir, 'density')
    weight_dir  = os.path.join(split_dir, 'weight')

    os.makedirs(density_dir, exist_ok=True)
    os.makedirs(weight_dir,  exist_ok=True)

    img_files = sorted(
        f for f in os.listdir(split_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    )
    print(f"  {split}: {len(img_files)} imagens")

    for fname in img_files:
        stem     = os.path.splitext(fname)[0]
        img_path = os.path.join(split_dir, fname)
        mat_path = os.path.join(split_dir, f'{stem}_ann.mat')
        if not os.path.exists(mat_path):
            print(f"  [AVISO] anotação não encontrada: {mat_path}, pulando.")
            continue
        _process_image(img_path, mat_path, density_dir, weight_dir, load_points_qnrf)

    print(f"  -> salvo em {density_dir} e {weight_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--dataset', choices=['shanghaitech', 'qnrf'], default='shanghaitech',
        help='Dataset alvo',
    )
    # ShanghaiTech
    parser.add_argument('--root', default='data/ShanghaiTech', help='Raiz do ShanghaiTech')
    parser.add_argument('--part', nargs='+', choices=['A', 'B'], default=['A', 'B'])
    # UCF-QNRF
    parser.add_argument('--qnrf-root', default='data/UCF-QNRF_ECCV18', dest='qnrf_root')
    parser.add_argument('--split', nargs='+', choices=['Train', 'Test'], default=['Train', 'Test'])
    args = parser.parse_args()

    if args.dataset == 'shanghaitech':
        for part in args.part:
            part_dir = os.path.join(args.root, f'part_{part}_final')
            print(f"\nShanghaiTech Part {part}: {part_dir}")
            for split in ('train', 'test'):
                process_split_shanghaitech(part_dir, split)
    else:
        print(f"\nUCF-QNRF: {args.qnrf_root}")
        for split in args.split:
            process_split_qnrf(args.qnrf_root, split)

    print("\nConcluído.")


if __name__ == '__main__':
    main()
