import os
import time
import torch
from torch.utils.data import DataLoader

from .models import WAFNet
from .data import ShanghaiTechDataset, UCFQNRFDataset
from .losses import WAFNetLoss
from .evaluate import _run_eval


def _train_loop(
    train_ds,
    checkpoint_prefix,
    epochs,
    lr,
    checkpoint_dir,
    resume,
    device,
    save_every,
    eval_ds=None,
    eval_every=5,
):
    """Loop de treino genérico, usado por ShanghaiTech e UCF-QNRF.

    Se eval_ds for passado, avalia MAE/MSE a cada eval_every épocas e salva
    o melhor checkpoint pelo menor MAE (critério do artigo). Sem eval_ds,
    usa o menor loss de treino como critério.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Crop fixo em 384×384 → o cuDNN encontra o algoritmo de conv mais rápido
    # para esse shape e reutiliza. Só acelera, não muda o resultado.
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    # num_workers>0 abre JPG + npy + augmentation em paralelo com o treino da GPU,
    # eliminando a ociosidade do data loading.
    train_dl = DataLoader(
        train_ds, batch_size=1, shuffle=True,
        num_workers=4, pin_memory=True, persistent_workers=True,
    )
    print(f"Train samples: {len(train_ds)}")

    eval_dl = None
    if eval_ds is not None:
        eval_dl = DataLoader(
            eval_ds, batch_size=1, shuffle=False,
            num_workers=2, persistent_workers=True,
        )
        print(f"Eval samples:  {len(eval_ds)}")

    model     = WAFNet(pretrained=True).to(device)
    criterion = WAFNetLoss(lam=0.8)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    start_epoch  = 1
    best_loss    = float('inf')
    best_mae     = float('inf')
    loss_history = []

    if resume:
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch  = ckpt['epoch'] + 1
        best_loss    = ckpt.get('best_loss', best_loss)
        best_mae     = ckpt.get('best_mae', best_mae)
        loss_history = ckpt.get('loss_history', [])
        print(f"Resumed from epoch {ckpt['epoch']} ({len(loss_history)} loss entries)")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        t0 = time.time()

        for img, density_gt, weight_gt, _ in train_dl:
            img        = img.to(device)
            density_gt = density_gt.to(device)
            weight_gt  = weight_gt.to(device)

            pred_weight, pred_density = model(img, return_weight=True)
            loss, l1, l2 = criterion(pred_density, density_gt, pred_weight, weight_gt)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_dl)
        elapsed  = time.time() - t0
        entry = {'epoch': epoch, 'loss': avg_loss}
        # entry é referência viva na lista — mae/mse preenchidos após o eval
        # aparecem automaticamente nos saves seguintes.
        loss_history.append(entry)

        # Salva ANTES do eval: a avaliação processa imagens inteiras e pode
        # demorar muito ou travar por VRAM. O "_last" garante que a época
        # treinada nunca se perde e serve para --resume.
        last_path = os.path.join(checkpoint_dir, f'{checkpoint_prefix}_last.pth')
        torch.save({
            'epoch':        epoch,
            'model':        model.state_dict(),
            'optimizer':    optimizer.state_dict(),
            'best_loss':    best_loss,
            'best_mae':     best_mae,
            'loss_history': loss_history,
        }, last_path)

        # Avaliação periódica — critério de seleção do artigo (menor MAE)
        mae = mse = None
        if eval_dl is not None and (epoch % eval_every == 0 or epoch == epochs):
            model.eval()
            mae, mse = _run_eval(model, eval_dl, device, len(eval_ds))
            entry['mae'] = mae
            entry['mse'] = mse

        msg = f"Epoch [{epoch:03d}/{epochs}]  loss={avg_loss:.6f}  time={elapsed:.1f}s"
        if mae is not None:
            msg += f"  MAE={mae:.2f}  MSE={mse:.2f}"
        print(msg)

        # Checkpoint periódico
        if epoch % save_every == 0 or epoch == epochs:
            ckpt_path = os.path.join(checkpoint_dir, f'{checkpoint_prefix}_epoch{epoch:03d}.pth')
            torch.save({
                'epoch':        epoch,
                'model':        model.state_dict(),
                'optimizer':    optimizer.state_dict(),
                'best_loss':    best_loss,
                'best_mae':     best_mae,
                'loss_history': loss_history,
            }, ckpt_path)
            print(f"  Saved: {ckpt_path}")

        # Melhor checkpoint por MAE (com eval) ou por loss (sem eval)
        is_best = False
        if mae is not None:
            if mae < best_mae:
                best_mae = mae
                is_best = True
        elif avg_loss < best_loss:
            best_loss = avg_loss
            is_best = True

        if is_best:
            best_path = os.path.join(checkpoint_dir, f'{checkpoint_prefix}_best.pth')
            torch.save({
                'epoch':        epoch,
                'model':        model.state_dict(),
                'best_mae':     best_mae,
                'best_loss':    best_loss,
                'loss_history': loss_history,
            }, best_path)
            tag = f"MAE={best_mae:.2f}" if mae is not None else f"loss={best_loss:.6f}"
            print(f"  * Novo melhor ({tag}) -> {best_path}")


def train(
    data_root='data/ShanghaiTech',
    part='A',
    epochs=200,
    lr=1e-5,
    checkpoint_dir='checkpoints',
    resume=None,
    device=None,
    save_every=10,
    eval_every=5,
):
    train_ds = ShanghaiTechDataset(data_root, part=part, split='train', augment=True)
    eval_ds  = ShanghaiTechDataset(data_root, part=part, split='test', augment=False)
    _train_loop(
        train_ds, f'part{part}', epochs, lr, checkpoint_dir, resume, device,
        save_every, eval_ds=eval_ds, eval_every=eval_every,
    )


def train_qnrf(
    data_root='data/UCF-QNRF_ECCV18',
    epochs=200,
    lr=1e-5,
    checkpoint_dir='checkpoints',
    resume=None,
    device=None,
    save_every=10,
    eval_every=5,
):
    train_ds = UCFQNRFDataset(data_root, split='Train', augment=True)
    eval_ds  = UCFQNRFDataset(data_root, split='Test', augment=False)
    _train_loop(
        train_ds, 'qnrf', epochs, lr, checkpoint_dir, resume, device,
        save_every, eval_ds=eval_ds, eval_every=eval_every,
    )
