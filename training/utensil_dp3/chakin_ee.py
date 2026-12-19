"""scripts/train-vgm-vs runs/chakin-ee-xyz ../utensil_dp3/chakin_ee"""
import torch
from train_xy import train
from eval_xy import evaluate

if __name__ == '__main__':
    torch.set_float32_matmul_precision('high')
    train('chakin', 'ee_xyz')
    torch.set_float32_matmul_precision('highest')
    evaluate('chakin', 'ee_xyz')
