"""Inference: run WAFNet on a single image and display results.

Usage:
    uv run python scripts/infer.py --image path/to/img.jpg --checkpoint checkpoints/partA_best.pth
"""

import argparse
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from src.models import WAFNet
from src.data.transforms import to_tensor_normalize


def infer(image_path, checkpoint, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = WAFNet(pretrained=False).to(device)
    ckpt  = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt.get('model', ckpt))
    model.eval()

    image = Image.open(image_path).convert('RGB')
    img_tensor = to_tensor_normalize(image).unsqueeze(0).to(device)

    with torch.no_grad():
        weight_map, density_map = model(img_tensor, return_weight=True)

    density = density_map.squeeze().cpu().numpy()
    weight  = weight_map.squeeze().cpu().numpy()
    count   = density.sum()

    print(f"Predicted count: {count:.1f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title('Input Image')
    axes[0].axis('off')

    axes[1].imshow(weight, cmap='hot')
    axes[1].set_title('Weight Map')
    axes[1].axis('off')

    axes[2].imshow(density, cmap='jet')
    axes[2].set_title(f'Density Map  (count ≈ {count:.0f})')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig('output_infer.png', dpi=150)
    print("Saved: output_infer.png")
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image',      required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device',     default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else None
    infer(args.image, args.checkpoint, device)
