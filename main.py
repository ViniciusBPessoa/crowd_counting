"""WAFNet entry point.

Usage:
    # ── Gerar ground-truth (rode uma vez antes de treinar) ──────────────────
    uv run python scripts/generate_gt.py --dataset shanghaitech --part A B
    uv run python scripts/generate_gt.py --dataset qnrf

    # ── ShanghaiTech ────────────────────────────────────────────────────────
    uv run python main.py train --part A --epochs 200
    uv run python main.py train --part B --epochs 200
    uv run python main.py eval  --part A --checkpoint checkpoints/partA_best.pth

    # ── UCF-QNRF ────────────────────────────────────────────────────────────
    # Só avaliar (test set, 334 imagens):
    uv run python main.py eval-qnrf --checkpoint checkpoints/partA_best.pth

    # Treinar no UCF-QNRF (1201 imagens):
    uv run python main.py train-qnrf --epochs 200

    # ── Inferência em imagem avulsa ─────────────────────────────────────────
    uv run python main.py infer --image photo.jpg --checkpoint checkpoints/partA_best.pth
"""

import argparse
import torch


def cmd_train(args):
    from src.train import train
    train(
        data_root=args.root,
        part=args.part,
        epochs=args.epochs,
        lr=args.lr,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        save_every=args.save_every,
    )


def cmd_eval(args):
    from src.evaluate import evaluate
    evaluate(
        data_root=args.root,
        part=args.part,
        checkpoint=args.checkpoint,
    )


def cmd_eval_qnrf(args):
    from src.evaluate import evaluate_qnrf
    evaluate_qnrf(
        data_root=args.root,
        split=args.split,
        checkpoint=args.checkpoint,
    )


def cmd_train_qnrf(args):
    from src.train import train_qnrf
    train_qnrf(
        data_root=args.root,
        epochs=args.epochs,
        lr=args.lr,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        save_every=args.save_every,
    )


def cmd_infer(args):
    from scripts.infer import infer
    device = torch.device(args.device) if args.device else None
    infer(args.image, args.checkpoint, device)


def main():
    parser = argparse.ArgumentParser(description='WAFNet — Crowd Counting')
    sub = parser.add_subparsers(dest='cmd', required=True)

    # ── train ──────────────────────────────────────────────────
    p_train = sub.add_parser('train')
    p_train.add_argument('--root',           default='data/ShanghaiTech')
    p_train.add_argument('--part',           default='A', choices=['A', 'B'])
    p_train.add_argument('--epochs',         type=int,   default=200)
    p_train.add_argument('--lr',             type=float, default=1e-5)
    p_train.add_argument('--checkpoint-dir', default='checkpoints', dest='checkpoint_dir')
    p_train.add_argument('--resume',         default=None)
    p_train.add_argument('--save-every',     type=int,   default=10, dest='save_every')

    # ── eval ───────────────────────────────────────────────────
    p_eval = sub.add_parser('eval')
    p_eval.add_argument('--root',       default='data/ShanghaiTech')
    p_eval.add_argument('--part',       default='A', choices=['A', 'B'])
    p_eval.add_argument('--checkpoint', required=True)

    # ── eval-qnrf ──────────────────────────────────────────────
    p_eval_qnrf = sub.add_parser('eval-qnrf')
    p_eval_qnrf.add_argument('--root',       default='data/UCF-QNRF_ECCV18')
    p_eval_qnrf.add_argument('--split',      default='Test', choices=['Train', 'Test'])
    p_eval_qnrf.add_argument('--checkpoint', required=True)

    # ── train-qnrf ─────────────────────────────────────────────
    p_train_qnrf = sub.add_parser('train-qnrf')
    p_train_qnrf.add_argument('--root',           default='data/UCF-QNRF_ECCV18')
    p_train_qnrf.add_argument('--epochs',         type=int,   default=200)
    p_train_qnrf.add_argument('--lr',             type=float, default=1e-5)
    p_train_qnrf.add_argument('--checkpoint-dir', default='checkpoints', dest='checkpoint_dir')
    p_train_qnrf.add_argument('--resume',         default=None)
    p_train_qnrf.add_argument('--save-every',     type=int,   default=10, dest='save_every')

    # ── infer ──────────────────────────────────────────────────
    p_infer = sub.add_parser('infer')
    p_infer.add_argument('--image',      required=True)
    p_infer.add_argument('--checkpoint', required=True)
    p_infer.add_argument('--device',     default=None)

    args = parser.parse_args()
    {
        'train':      cmd_train,
        'eval':       cmd_eval,
        'eval-qnrf':  cmd_eval_qnrf,
        'train-qnrf': cmd_train_qnrf,
        'infer':      cmd_infer,
    }[args.cmd](args)


if __name__ == '__main__':
    main()
