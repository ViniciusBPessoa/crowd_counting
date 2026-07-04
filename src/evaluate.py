import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .models import WAFNet
from .data import ShanghaiTechDataset, UCFQNRFDataset


def _run_eval(model, dataloader, device, dataset_len):
    mae_sum = 0.0
    mse_sum = 0.0

    with torch.no_grad():
        for img, density_gt, _, gt_count in tqdm(dataloader, total=dataset_len, unit='img'):
            img = img.to(device)

            pred_density = model(img, return_weight=False)

            pred_count = pred_density.sum().item()
            true_count = gt_count.item()

            # A soma do density map já é a contagem, a rede aprende isso direto
            err = abs(pred_count - true_count)
            mae_sum += err
            mse_sum += err ** 2

    mae = mae_sum / dataset_len
    mse = math.sqrt(mse_sum / dataset_len)
    return mae, mse


def evaluate(
    data_root='data/ShanghaiTech',
    part='A',
    checkpoint=None,
    device=None,
):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    test_ds = ShanghaiTechDataset(data_root, part=part, split='test', augment=False)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"Test samples: {len(test_ds)}")

    model = WAFNet(pretrained=False).to(device)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device)
        state = ckpt.get('model', ckpt)
        model.load_state_dict(state)
        print(f"Loaded: {checkpoint}")
    model.eval()

    mae, mse = _run_eval(model, test_dl, device, len(test_ds))

    print(f"\nShanghaiTech Part {part} - Test Results")
    print(f"  MAE : {mae:.2f}")
    print(f"  MSE : {mse:.2f}")
    print(f"\nPaper targets ->  Part A: MAE 57.2 | MSE 94.1  |  Part B: MAE 6.9 | MSE 11.3")
    return mae, mse


def evaluate_qnrf(
    data_root='data/UCF-QNRF_ECCV18',
    split='Test',
    checkpoint=None,
    device=None,
):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    test_ds = UCFQNRFDataset(data_root, split=split, augment=False)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"UCF-QNRF {split} samples: {len(test_ds)}")

    model = WAFNet(pretrained=False).to(device)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device)
        state = ckpt.get('model', ckpt)
        model.load_state_dict(state)
        print(f"Loaded: {checkpoint}")
    model.eval()

    mae, mse = _run_eval(model, test_dl, device, len(test_ds))

    print(f"\nUCF-QNRF {split} - Results")
    print(f"  MAE : {mae:.2f}")
    print(f"  MSE : {mse:.2f}")
    print(f"\nPaper target ->  MAE 82.5 | MSE 142.8")
    return mae, mse
