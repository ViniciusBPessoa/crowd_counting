import torch
import torch.nn as nn
import torch.nn.functional as F


class WAFNetLoss(nn.Module):
    """Perda combinada: L = L1 + λ * L2

    L1: MSE entre o mapa de densidade previsto e o ground-truth
    L2: MSE entre o mapa de peso previsto e o ground-truth
    λ = 0.8 (valor do artigo, seção 3.4)
    """

    def __init__(self, lam=0.8):
        super().__init__()
        self.lam = lam

    def forward(self, pred_density, gt_density, pred_weight, gt_weight):
        # O density map é regredido em 1/8 da resolução original. Interpolar o GT
        # sem corrigir os valores faz a soma (= contagem de cabeças) cair ~64x,
        # então multiplicamos pela razão de área para manter a contagem correta.
        if pred_density.shape[2:] != gt_density.shape[2:]:
            gt_h, gt_w   = gt_density.shape[2], gt_density.shape[3]
            new_h, new_w = pred_density.shape[2], pred_density.shape[3]
            area_ratio = (gt_h * gt_w) / (new_h * new_w)
            gt_density = F.interpolate(
                gt_density, size=(new_h, new_w), mode='bilinear', align_corners=False
            ) * area_ratio

        # O weight map é uma máscara [0,1], interpolar direto está correto.
        if pred_weight.shape[2:] != gt_weight.shape[2:]:
            gt_weight = F.interpolate(
                gt_weight, size=pred_weight.shape[2:], mode='bilinear', align_corners=False
            )

        l1 = F.mse_loss(pred_density, gt_density)
        l2 = F.mse_loss(pred_weight, gt_weight)
        return l1 + self.lam * l2, l1.item(), l2.item()
