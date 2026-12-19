import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import argparse
import csv
import math
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix

from dataset_ecg_multimodal_dualhead_seg import ECGMultiModalDualHeadSegDataset
from model_resnet50_cam_unet_multimodal_dualhead_seg_v35_cam_aligned_decoder import ResNet50_CAM_UNet_MultiModal_DualHead_Seg_V3

LABEL_NAMES_5 = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
SUB_NAMES = ['MI', 'STTC', 'CD', 'HYP']


def parse_args():
    p = argparse.ArgumentParser(description='Stage3 V35: multimodal dual-head classification + pseudo segmentation with CAM-aligned d2/d3/d4 decoder.')
    p.add_argument('--index_csv', type=str, required=True)
    p.add_argument('--ptbxl_dir', type=str, required=True)
    p.add_argument('--train_pseudo_mask_dir', type=str, required=True)
    p.add_argument('--val_pseudo_mask_dir', type=str, default='')
    p.add_argument('--test_pseudo_mask_dir', type=str, default='')
    p.add_argument('--save_dir', type=str, required=True)
    p.add_argument('--stage2_checkpoint', type=str, required=True)

    p.add_argument('--exp_name', type=str, default='',
                   help='Optional experiment name. If empty and --auto_exp_dir is set, auto build by scriptname_date_version.')
    p.add_argument('--auto_exp_dir', action='store_true',
                   help='If set, create an automatic subdir under save_dir using scriptname_date_version.')

    p.add_argument('--img_h', type=int, default=256)
    p.add_argument('--img_w', type=int, default=192)
    p.add_argument('--signal_length', type=int, default=5000)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--backbone_lr', type=float, default=2e-5)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--copy_cd_mult', type=float, default=1.0)
    p.add_argument('--copy_hyp_mult', type=float, default=1.0)
    p.add_argument('--grad_clip', type=float, default=5.0)
    p.add_argument('--amp', action='store_true')
    p.add_argument('--device', type=str, default='cuda')

    p.add_argument('--cam_mid_channels', type=int, default=512)
    p.add_argument('--cam_dropout_p', type=float, default=0.35)
    p.add_argument('--aux_dropout_p', type=float, default=0.45)
    p.add_argument('--dropout_1d', type=float, default=0.1)
    p.add_argument('--disable_aniso_sa', action='store_true')
    p.add_argument('--disable_bilstm', action='store_true')

    p.add_argument('--binary_loss_weight', type=float, default=0.7)
    p.add_argument('--subclass_loss_weight', type=float, default=1.0)
    p.add_argument('--aux_loss_weight', type=float, default=0.1)
    p.add_argument('--seg_loss_weight', type=float, default=0.10)
    p.add_argument('--seg_dice_weight', type=float, default=0.5)
    p.add_argument('--label_smoothing', type=float, default=0.02)
    p.add_argument('--binary_loss_type', type=str, default='balanced_softmax', choices=['ce', 'balanced_softmax'])
    p.add_argument('--subclass_loss_type', type=str, default='balanced_softmax', choices=['ce', 'balanced_softmax'])

    p.add_argument('--freeze_initial_encoder1', action='store_true')
    p.add_argument('--freeze_bn_stats', action='store_true')
    p.add_argument('--early_stop_patience', type=int, default=5)
    p.add_argument('--lr_min', type=float, default=1e-6)

    p.add_argument('--skip_nan_batch', action='store_true')
    p.add_argument('--normalize_mask_255', action='store_true')
    p.add_argument('--print_bad_batch_detail', action='store_true')
    p.add_argument('--logit_clip', type=float, default=30.0)

    p.add_argument('--binary_abn_threshold', type=float, default=0.5,
                   help='Threshold on P(ABN) used in validation/test prediction gate. Lowering this can reduce abnormal->NORM interception.')
    p.add_argument('--train_binary_abn_threshold', type=float, default=-1.0,
                   help='Optional threshold for train metric reporting. Default -1 means reuse --binary_abn_threshold.')
    p.add_argument('--seg_eval_threshold', type=float, default=0.5,
                   help='Threshold used to compute pseudo Dice/IoU against pseudo masks.')
    return p.parse_args()


def get_script_stem():
    return Path(sys.argv[0]).stem


def get_today_str():
    return datetime.now().strftime('%Y%m%d')


def get_next_version(root_dir: Path, prefix: str):
    root_dir.mkdir(parents=True, exist_ok=True)
    max_ver = 0
    for p in root_dir.iterdir():
        if not p.is_dir():
            continue
        name = p.name
        if name.startswith(prefix):
            tail = name[len(prefix):]
            if tail.startswith('v') and tail[1:].isdigit():
                max_ver = max(max_ver, int(tail[1:]))
    return max_ver + 1


def build_experiment_dir(args):
    base_dir = Path(args.save_dir)
    script_stem = get_script_stem()
    today_str = get_today_str()

    if args.exp_name.strip():
        run_name = args.exp_name.strip()
        run_dir = base_dir / run_name if args.auto_exp_dir else base_dir
    else:
        if args.auto_exp_dir:
            prefix = f'{script_stem}_{today_str}_'
            version = get_next_version(base_dir, prefix)
            run_name = f'{script_stem}_{today_str}_v{version}'
            run_dir = base_dir / run_name
        else:
            run_name = base_dir.name
            run_dir = base_dir

    run_dir.mkdir(parents=True, exist_ok=True)
    return run_name, run_dir


def setup_logger(log_path: Path):
    logger = logging.getLogger('stage3_logger')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(fmt='%(asctime)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    fh = logging.FileHandler(log_path, encoding='utf-8')
    fh.setFormatter(formatter)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def save_args_json(args, save_path: Path):
    with save_path.open('w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=4, ensure_ascii=False)


def plot_and_save_curve(x, ys, labels, title, ylabel, save_path: Path):
    plt.figure(figsize=(10, 6))
    for y, label in zip(ys, labels):
        if len(y) == len(x):
            plt.plot(x, y, marker='o', label=label)
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def append_history(history: list, epoch, train_m: Dict, val_m: Dict, joint_val: float):
    row = {
        'epoch': epoch,
        'train_loss': train_m['loss'],
        'train_acc5': train_m['acc5'],
        'train_macro_recall5': train_m['macro_recall5'],
        'train_macro_f1_5': train_m['macro_f1_5'],
        'train_binary_loss': train_m['binary_loss'],
        'train_subclass_loss': train_m['subclass_loss'],
        'train_aux_loss': train_m['aux_loss'],
        'train_binary_macro_recall': train_m['binary_macro_recall'],
        'train_sub_macro_recall': train_m['sub_macro_recall'],
        'train_seg_loss': train_m['seg_loss'],
        'train_seg_bce': train_m['seg_bce'],
        'train_seg_dice_loss': train_m['seg_dice_loss'],
        'train_pseudo_dice': train_m['pseudo_dice'],
        'train_pseudo_iou': train_m['pseudo_iou'],

        'val_loss': val_m['loss'],
        'val_acc5': val_m['acc5'],
        'val_macro_recall5': val_m['macro_recall5'],
        'val_macro_f1_5': val_m['macro_f1_5'],
        'val_binary_loss': val_m['binary_loss'],
        'val_subclass_loss': val_m['subclass_loss'],
        'val_aux_loss': val_m['aux_loss'],
        'val_binary_f1': val_m['binary_f1'],
        'val_binary_macro_recall': val_m['binary_macro_recall'],
        'val_sub_macro_recall': val_m['sub_macro_recall'],
        'val_sub_macro_f1': val_m['sub_macro_f1'],
        'val_seg_loss': val_m['seg_loss'],
        'val_seg_bce': val_m['seg_bce'],
        'val_seg_dice_loss': val_m['seg_dice_loss'],
        'val_pseudo_dice': val_m['pseudo_dice'],
        'val_pseudo_iou': val_m['pseudo_iou'],
        'joint_val': joint_val,
    }

    per = val_m.get('per_class_recall5', None)
    if per is not None and len(per) == 5:
        for name, value in zip(LABEL_NAMES_5, per):
            row[f'val_recall_{name}'] = float(value)

    history.append(row)


def save_history_curves(history: list, curve_dir: Path):
    if len(history) == 0:
        return

    curve_dir.mkdir(parents=True, exist_ok=True)
    epochs = [r['epoch'] for r in history]

    def col(key):
        return [r[key] for r in history if key in r]

    plot_and_save_curve(epochs, [col('train_loss'), col('val_loss')], ['train_loss', 'val_loss'], 'Total Loss', 'Loss', curve_dir / 'curve_total_loss.png')
    plot_and_save_curve(epochs, [col('train_binary_loss'), col('val_binary_loss')], ['train_binary_loss', 'val_binary_loss'], 'Binary Loss', 'Loss', curve_dir / 'curve_binary_loss.png')
    plot_and_save_curve(epochs, [col('train_subclass_loss'), col('val_subclass_loss')], ['train_subclass_loss', 'val_subclass_loss'], 'Subclass Loss', 'Loss', curve_dir / 'curve_subclass_loss.png')
    plot_and_save_curve(epochs, [col('train_seg_loss'), col('val_seg_loss')], ['train_seg_loss', 'val_seg_loss'], 'Seg Loss', 'Seg Loss', curve_dir / 'curve_seg_loss.png')
    plot_and_save_curve(epochs, [col('train_acc5'), col('val_acc5')], ['train_acc5', 'val_acc5'], 'Acc5', 'Acc5', curve_dir / 'curve_acc5.png')
    plot_and_save_curve(epochs, [col('train_macro_recall5'), col('val_macro_recall5')], ['train_macro_recall5', 'val_macro_recall5'], 'Macro Recall 5', 'Macro Recall', curve_dir / 'curve_macro_recall5.png')
    plot_and_save_curve(epochs, [col('train_macro_f1_5'), col('val_macro_f1_5')], ['train_macro_f1_5', 'val_macro_f1_5'], 'Macro F1 5', 'Macro F1', curve_dir / 'curve_macro_f1_5.png')
    plot_and_save_curve(epochs, [col('joint_val')], ['joint_val'], 'Joint Validation Metric', 'Joint Val', curve_dir / 'curve_joint_val.png')

    for cls_name in LABEL_NAMES_5:
        key = f'val_recall_{cls_name}'
        if key in history[0]:
            plot_and_save_curve(epochs, [col(key)], [key], f'Val Recall - {cls_name}', 'Recall', curve_dir / f'curve_val_recall_{cls_name}.png')


class BalancedSoftmaxLossStable(nn.Module):
    def __init__(self, class_counts: torch.Tensor, label_smoothing: float = 0.0, eps: float = 1e-12, logit_clip: float = 30.0):
        super().__init__()
        counts = class_counts.float().clamp_min(eps)
        self.register_buffer('log_counts', counts.log())
        self.label_smoothing = float(label_smoothing)
        self.logit_clip = float(logit_clip)

    def forward(self, logits, target):
        logits_fp32 = logits.float().clamp(min=-self.logit_clip, max=self.logit_clip)
        logits_bal = logits_fp32 + self.log_counts.to(logits_fp32.device, dtype=torch.float32)
        return F.cross_entropy(logits_bal, target, label_smoothing=self.label_smoothing)


class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing=0.0):
        super().__init__()
        self.smoothing = float(smoothing)

    def forward(self, logits, target):
        return F.cross_entropy(logits.float(), target, label_smoothing=self.smoothing)


def dice_loss_with_logits(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    targets = targets.float()
    dims = (1, 2, 3)
    inter = (probs * targets).sum(dim=dims)
    denom = probs.sum(dim=dims) + targets.sum(dim=dims)
    dice = (2 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def compute_pseudo_seg_metrics(seg_logits, mask, threshold=0.5, eps=1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    prob = torch.sigmoid(seg_logits.float())
    pred = (prob >= threshold).float()
    target = (mask.float() > 0.5).float()
    dims = (1, 2, 3)
    inter = (pred * target).sum(dim=dims)
    pred_sum = pred.sum(dim=dims)
    target_sum = target.sum(dim=dims)
    union = pred_sum + target_sum - inter
    dice = (2 * inter + eps) / (pred_sum + target_sum + eps)
    iou = (inter + eps) / (union + eps)
    return dice.mean(), iou.mean()


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lrs, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = max(1, warmup_epochs)
        self.total_epochs = max(total_epochs, self.warmup_epochs + 1)
        self.base_lrs = base_lrs
        self.min_lr = min_lr

    def step(self, epoch_idx):
        if epoch_idx < self.warmup_epochs:
            factor = float(epoch_idx + 1) / float(self.warmup_epochs)
        else:
            progress = (epoch_idx - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = self.min_lr + (base_lr - self.min_lr) * factor


class MetricTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.loss = 0.0
        self.binary_loss = 0.0
        self.subclass_loss = 0.0
        self.aux_loss = 0.0
        self.seg_loss = 0.0
        self.seg_bce = 0.0
        self.seg_dice_loss = 0.0
        self.pseudo_dice = 0.0
        self.pseudo_iou = 0.0
        self.count = 0
        self.n_seg_batches = 0
        self.skipped_bad_batches = 0
        self.y_true = []
        self.y_pred = []
        self.bin_true = []
        self.bin_pred = []
        self.sub_true = []
        self.sub_pred = []
        self.binary_cm = np.zeros((2, 2), dtype=np.int64)
        self.sub_cm = np.zeros((4, 4), dtype=np.int64)
        self.cm5 = np.zeros((5, 5), dtype=np.int64)
        self.intercept_counts = np.zeros(4, dtype=np.int64)
        self.intercept_total = np.zeros(4, dtype=np.int64)
        self.intercept_subclass_correct = np.zeros(4, dtype=np.int64)

    def update_losses(self, total, binary, subclass, aux, seg, seg_bce, seg_dice_loss, pseudo_dice, pseudo_iou, bs, seg_used):
        self.loss += total * bs
        self.binary_loss += binary * bs
        self.subclass_loss += subclass * bs
        self.aux_loss += aux * bs
        self.seg_loss += seg * bs
        self.seg_bce += seg_bce * bs
        self.seg_dice_loss += seg_dice_loss * bs
        self.pseudo_dice += pseudo_dice * bs
        self.pseudo_iou += pseudo_iou * bs
        self.count += bs
        self.n_seg_batches += int(seg_used)

    def update_preds(self, label5, pred5, binary_y, pred_bin, subclass_y, pred_sub, abnormal_mask):
        y_true = label5.detach().cpu().numpy()
        y_pred = pred5.detach().cpu().numpy()
        b_true = binary_y.detach().cpu().numpy()
        b_pred = pred_bin.detach().cpu().numpy()

        self.y_true.extend(y_true.tolist())
        self.y_pred.extend(y_pred.tolist())
        self.bin_true.extend(b_true.tolist())
        self.bin_pred.extend(b_pred.tolist())

        self.binary_cm += confusion_matrix(b_true, b_pred, labels=[0, 1])
        self.cm5 += confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])

        abn_np = abnormal_mask.detach().cpu().numpy().astype(bool)
        if abn_np.any():
            sub_true = subclass_y[abnormal_mask].detach().cpu().numpy()
            sub_pred = pred_sub[abnormal_mask].detach().cpu().numpy()
            self.sub_true.extend(sub_true.tolist())
            self.sub_pred.extend(sub_pred.tolist())
            self.sub_cm += confusion_matrix(sub_true, sub_pred, labels=[0, 1, 2, 3])

            true_sub_all = subclass_y.detach().cpu().numpy()
            pred_sub_all = pred_sub.detach().cpu().numpy()
            for cls in range(4):
                cls_mask = true_sub_all == cls
                self.intercept_total[cls] += int(cls_mask.sum())
                intercept_mask = cls_mask & (b_pred == 0)
                self.intercept_counts[cls] += int(intercept_mask.sum())
                self.intercept_subclass_correct[cls] += int((intercept_mask & (pred_sub_all == cls)).sum())

    def compute(self):
        out = {}
        denom = max(1, self.count)
        out['loss'] = self.loss / denom
        out['binary_loss'] = self.binary_loss / denom
        out['subclass_loss'] = self.subclass_loss / denom
        out['aux_loss'] = self.aux_loss / denom
        out['seg_loss'] = self.seg_loss / denom
        out['seg_bce'] = self.seg_bce / denom
        out['seg_dice_loss'] = self.seg_dice_loss / denom
        out['pseudo_dice'] = self.pseudo_dice / denom
        out['pseudo_iou'] = self.pseudo_iou / denom
        out['acc5'] = accuracy_score(self.y_true, self.y_pred) if self.y_true else 0.0
        out['macro_recall5'] = recall_score(self.y_true, self.y_pred, average='macro', zero_division=0) if self.y_true else 0.0
        out['macro_f1_5'] = f1_score(self.y_true, self.y_pred, average='macro', zero_division=0) if self.y_true else 0.0
        out['binary_acc'] = accuracy_score(self.bin_true, self.bin_pred) if self.bin_true else 0.0
        out['binary_f1'] = f1_score(self.bin_true, self.bin_pred, average='binary', zero_division=0) if self.bin_true else 0.0
        out['binary_macro_recall'] = recall_score(self.bin_true, self.bin_pred, average='macro', zero_division=0) if self.bin_true else 0.0
        out['sub_macro_recall'] = recall_score(self.sub_true, self.sub_pred, average='macro', zero_division=0) if self.sub_true else 0.0
        out['sub_macro_f1'] = f1_score(self.sub_true, self.sub_pred, average='macro', zero_division=0) if self.sub_true else 0.0
        out['binary_cm'] = self.binary_cm.copy()
        out['sub_cm'] = self.sub_cm.copy()
        out['cm5'] = self.cm5.copy()
        out['per_class_recall5'] = recall_score(self.y_true, self.y_pred, labels=list(range(5)), average=None, zero_division=0) if self.y_true else np.zeros(5)
        out['intercept_counts'] = self.intercept_counts.copy()
        out['intercept_total'] = self.intercept_total.copy()
        out['intercept_rates'] = np.divide(self.intercept_counts, np.maximum(self.intercept_total, 1), dtype=np.float64)
        out['intercept_subclass_correct'] = self.intercept_subclass_correct.copy()
        out['skipped_bad_batches'] = self.skipped_bad_batches
        return out


def make_datasets(args):
    train_ds = ECGMultiModalDualHeadSegDataset(index_csv=args.index_csv, ptbxl_dir=args.ptbxl_dir, split='train', img_h=args.img_h, img_w=args.img_w, signal_length=args.signal_length, verbose=True, copy_cd_mult=args.copy_cd_mult, copy_hyp_mult=args.copy_hyp_mult, pseudo_mask_dir=args.train_pseudo_mask_dir)
    val_ds = ECGMultiModalDualHeadSegDataset(index_csv=args.index_csv, ptbxl_dir=args.ptbxl_dir, split='val', img_h=args.img_h, img_w=args.img_w, signal_length=args.signal_length, verbose=True, copy_cd_mult=1.0, copy_hyp_mult=1.0, pseudo_mask_dir=args.val_pseudo_mask_dir)
    test_ds = ECGMultiModalDualHeadSegDataset(index_csv=args.index_csv, ptbxl_dir=args.ptbxl_dir, split='test', img_h=args.img_h, img_w=args.img_w, signal_length=args.signal_length, verbose=True, copy_cd_mult=1.0, copy_hyp_mult=1.0, pseudo_mask_dir=args.test_pseudo_mask_dir)
    return train_ds, val_ds, test_ds


def build_model(args, device):
    model = ResNet50_CAM_UNet_MultiModal_DualHead_Seg_V3(
        pretrained=False,
        cam_mid_channels=args.cam_mid_channels,
        cam_dropout_p=args.cam_dropout_p,
        aux_dropout_p=args.aux_dropout_p,
        dropout_1d=args.dropout_1d,
        use_aniso_sa=not args.disable_aniso_sa,
        use_bilstm=not args.disable_bilstm
    ).to(device)
    ckpt = torch.load(args.stage2_checkpoint, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)

    # New V35 decoder adds CAM-aligned d2/d3/d4 segmentation modules.
    # Old v31/v32 checkpoints do not contain these new keys, so strict=False is required.
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'[V35 Load] missing new keys: {len(missing)} | unexpected keys: {len(unexpected)}')
    if len(missing) > 0:
        print('[V35 Load] first missing keys:', list(missing)[:10])
    if len(unexpected) > 0:
        print('[V35 Load] first unexpected keys:', list(unexpected)[:10])
    return model


def maybe_freeze(model, args):
    if args.freeze_initial_encoder1:
        for module in [getattr(model, 'initial', None), getattr(model, 'encoder1', None)]:
            if module is not None:
                for p in module.parameters():
                    p.requires_grad = False


def set_bn_eval(module):
    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        module.eval()


def make_optimizer(model, args):
    backbone_params, other_params = [], []
    backbone_keywords = ['initial', 'encoder1', 'encoder2', 'encoder3', 'encoder4']
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in backbone_keywords):
            backbone_params.append(p)
        else:
            other_params.append(p)
    opt = torch.optim.AdamW([{'params': backbone_params, 'lr': args.backbone_lr}, {'params': other_params, 'lr': args.lr}], weight_decay=args.weight_decay)
    return opt


def forward_all(model, image_b, signal_b):
    # Use the model's own forward so the V35 CAM-aligned d2/d3/d4 decoder is actually used.
    out = model(image_b, signal_b)
    return {
        'binary_logits': out['binary_logits'],
        'binary_aux_logits': out['binary_aux_logits'],
        'subclass_logits': out['subclass_logits'],
        'subclass_aux_logits': out['subclass_aux_logits'],
        'seg_logits': out['seg_logits'],
    }


def pred5_from_heads(binary_logits, subclass_logits, binary_abn_threshold=0.5):
    prob_bin = F.softmax(binary_logits.float(), dim=1)
    p_abn = prob_bin[:, 1]
    pred_bin = (p_abn >= binary_abn_threshold).long()
    pred_sub = subclass_logits.float().argmax(dim=1)
    pred5 = torch.where(pred_bin == 0, torch.zeros_like(pred_bin), pred_sub + 1)
    return pred5, pred_bin, pred_sub, p_abn


def sanitize_mask(mask, args):
    mask = mask.float()
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if args.normalize_mask_255 and mask.numel() > 0:
        maxv = float(mask.max().detach().item())
        if maxv > 1.0:
            mask = mask / 255.0
    mask = (mask > 0.5).float()
    return mask


def tensor_has_bad(x):
    return bool((~torch.isfinite(x)).any().item())


def check_outputs_for_bad(outputs):
    for k, v in outputs.items():
        if torch.is_tensor(v) and tensor_has_bad(v):
            return True, k
    return False, ''


def maybe_print_bad_batch_detail(tag, out, batch_idx):
    print(f'[BadBatchDetail] {tag} batch={batch_idx}')
    for k, v in out.items():
        if torch.is_tensor(v):
            vv = v.detach().float()
            finite = torch.isfinite(vv)
            good = vv[finite]
            if good.numel() > 0:
                print(f'  {k}: shape={tuple(vv.shape)} min={good.min().item():.6f} max={good.max().item():.6f}')
            else:
                print(f'  {k}: shape={tuple(vv.shape)} all non-finite')


def run_epoch(model, loader, optimizer, scaler, device, losses, args, train=True):
    tracker = MetricTracker()
    model.train(train)
    if args.freeze_bn_stats:
        model.apply(set_bn_eval)

    pred_thr = args.binary_abn_threshold if not train or args.train_binary_abn_threshold < 0 else args.train_binary_abn_threshold

    bar = tqdm(loader, desc='train' if train else 'eval', leave=False)
    for batch_idx, batch in enumerate(bar):
        image_t, signal_t, binary_y, subclass_y, label5_y, mask, has_mask = batch
        image_t = image_t.to(device, non_blocking=True)
        signal_t = signal_t.to(device, non_blocking=True)
        binary_y = binary_y.to(device, non_blocking=True).long()
        subclass_y = subclass_y.to(device, non_blocking=True).long()
        label5_y = label5_y.to(device, non_blocking=True).long()
        mask = sanitize_mask(mask.to(device, non_blocking=True), args)
        has_mask = has_mask.to(device, non_blocking=True).bool()
        abnormal_mask = binary_y == 1

        with torch.amp.autocast(device_type='cuda', enabled=args.amp and device.type == 'cuda'):
            out = forward_all(model, image_t, signal_t)
            bad_out, bad_name = check_outputs_for_bad(out)
            if bad_out:
                msg = f'[BadBatch] {"Train" if train else "Val"} batch={batch_idx} outputs[{bad_name}] has NaN/Inf'
                print(msg)
                if args.print_bad_batch_detail:
                    maybe_print_bad_batch_detail('outputs', out, batch_idx)
                if train and args.skip_nan_batch:
                    tracker.skipped_bad_batches += 1
                    optimizer.zero_grad(set_to_none=True)
                    continue
                raise RuntimeError(msg)

            binary_loss = losses['binary'](out['binary_logits'], binary_y)
            binary_aux_loss = losses['binary'](out['binary_aux_logits'], binary_y)

            if abnormal_mask.any():
                subclass_loss = losses['subclass'](out['subclass_logits'][abnormal_mask], subclass_y[abnormal_mask])
                subclass_aux_loss = losses['subclass'](out['subclass_aux_logits'][abnormal_mask], subclass_y[abnormal_mask])
            else:
                subclass_loss = out['subclass_logits'].sum() * 0.0
                subclass_aux_loss = out['subclass_aux_logits'].sum() * 0.0

            aux_loss = binary_aux_loss + subclass_aux_loss
            seg_loss = out['seg_logits'].sum() * 0.0
            seg_bce = out['seg_logits'].sum() * 0.0
            seg_dice_loss = out['seg_logits'].sum() * 0.0
            pseudo_dice = out['seg_logits'].sum() * 0.0
            pseudo_iou = out['seg_logits'].sum() * 0.0
            seg_used = False

            seg_supervise_mask = has_mask & abnormal_mask
            if seg_supervise_mask.any():
                seg_used = True
                seg_logits_sel = out['seg_logits'][seg_supervise_mask]
                mask_sel = mask[seg_supervise_mask]
                seg_bce = F.binary_cross_entropy_with_logits(seg_logits_sel.float(), mask_sel.float())
                seg_dice_loss = dice_loss_with_logits(seg_logits_sel, mask_sel)
                seg_loss = (1.0 - args.seg_dice_weight) * seg_bce + args.seg_dice_weight * seg_dice_loss
                pseudo_dice, pseudo_iou = compute_pseudo_seg_metrics(seg_logits_sel, mask_sel, threshold=args.seg_eval_threshold)

            total_loss = args.binary_loss_weight * binary_loss + args.subclass_loss_weight * subclass_loss + args.aux_loss_weight * aux_loss + args.seg_loss_weight * seg_loss

        if not torch.isfinite(total_loss):
            msg = f'[BadBatch] {"Train" if train else "Val"} batch={batch_idx} loss has NaN/Inf | bin={float(binary_loss.detach().float().cpu().item()):.6f} sub={float(subclass_loss.detach().float().cpu().item()):.6f} aux={float(aux_loss.detach().float().cpu().item()):.6f} seg={float(seg_loss.detach().float().cpu().item()):.6f}'
            print(msg)
            if args.print_bad_batch_detail:
                print('  mask_min/max:', float(mask.min().item()), float(mask.max().item()))
                print('  has_mask_sum:', int(has_mask.sum().item()), 'abnormal_sum:', int(abnormal_mask.sum().item()), 'seg_supervise_sum:', int((has_mask & abnormal_mask).sum().item()))
            if train and args.skip_nan_batch:
                tracker.skipped_bad_batches += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            raise RuntimeError(msg)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if args.amp:
                scaler.scale(total_loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    if not torch.isfinite(grad_norm):
                        msg = f'[BadGrad] Train batch={batch_idx} grad_norm has NaN/Inf'
                        print(msg)
                        if train and args.skip_nan_batch:
                            tracker.skipped_bad_batches += 1
                            optimizer.zero_grad(set_to_none=True)
                            continue
                        raise RuntimeError(msg)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                if args.grad_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    if not torch.isfinite(grad_norm):
                        msg = f'[BadGrad] Train batch={batch_idx} grad_norm has NaN/Inf'
                        print(msg)
                        if train and args.skip_nan_batch:
                            tracker.skipped_bad_batches += 1
                            optimizer.zero_grad(set_to_none=True)
                            continue
                        raise RuntimeError(msg)
                optimizer.step()

        pred5, pred_bin, pred_sub, p_abn = pred5_from_heads(out['binary_logits'], out['subclass_logits'], binary_abn_threshold=pred_thr)
        bs = image_t.size(0)
        tracker.update_losses(float(total_loss.detach().float().item()), float(binary_loss.detach().float().item()), float(subclass_loss.detach().float().item()), float(aux_loss.detach().float().item()), float(seg_loss.detach().float().item()), float(seg_bce.detach().float().item()), float(seg_dice_loss.detach().float().item()), float(pseudo_dice.detach().float().item()), float(pseudo_iou.detach().float().item()), bs, seg_used)
        tracker.update_preds(label5_y, pred5, binary_y, pred_bin, subclass_y, pred_sub, abnormal_mask)
        bar.set_postfix(loss=f'{tracker.loss/max(1, tracker.count):.4f}', skipped=tracker.skipped_bad_batches)

    return tracker.compute()


def write_epoch_log(csv_path: Path, row: Dict):
    fieldnames = ['epoch', 'train_loss', 'train_acc5', 'train_macro_recall5', 'train_macro_f1_5', 'train_bin_macro_recall', 'train_sub_macro_recall', 'train_seg_loss', 'train_seg_bce', 'train_seg_dice_loss', 'train_pseudo_dice', 'train_pseudo_iou', 'val_loss', 'val_acc5', 'val_macro_recall5', 'val_macro_f1_5', 'val_binary_f1', 'val_bin_macro_recall', 'val_sub_macro_recall', 'val_sub_macro_f1', 'val_seg_loss', 'val_seg_bce', 'val_seg_dice_loss', 'val_pseudo_dice', 'val_pseudo_iou', 'val_hyp_intercept_rate', 'joint_val', 'test_loss', 'test_acc5', 'test_macro_recall5', 'test_macro_f1_5', 'test_binary_f1', 'test_bin_macro_recall', 'test_sub_macro_recall', 'test_sub_macro_f1', 'test_seg_loss', 'test_seg_bce', 'test_seg_dice_loss', 'test_pseudo_dice', 'test_pseudo_iou', 'test_hyp_intercept_rate']
    full_row = {k: row.get(k, '') for k in fieldnames}
    exists = csv_path.exists()
    with csv_path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(full_row)


def save_checkpoint(save_path: Path, model, optimizer, epoch, best_metric, args):
    torch.save({'epoch': epoch, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), 'best_metric': best_metric, 'args': vars(args)}, save_path)


def save_epoch_confusions(save_dir: Path, epoch: int, prefix: str, metrics: Dict):
    np.save(save_dir / f'{prefix}_binary_cm_epoch{epoch:02d}.npy', metrics['binary_cm'])
    np.save(save_dir / f'{prefix}_subclass_cm_epoch{epoch:02d}.npy', metrics['sub_cm'])
    np.save(save_dir / f'{prefix}_cm5_epoch{epoch:02d}.npy', metrics['cm5'])


def print_intercept_stats(prefix: str, m: Dict, logger=None):
    lines = [prefix + ' Intercept-to-NORM Stats:']
    for i, name in enumerate(SUB_NAMES):
        total = int(m['intercept_total'][i]); cnt = int(m['intercept_counts'][i]); rate = float(m['intercept_rates'][i]); subcorr = int(m['intercept_subclass_correct'][i])
        lines.append(f'  {name}: intercepted={cnt}/{total} ({rate:.4f}) | among_intercepted_subclass_would_be_correct={subcorr}')
    for line in lines:
        if logger is None: print(line)
        else: logger.info(line)


def print_metrics(prefix, m, logger=None):
    lines = []
    lines.append(f"{prefix} Loss: {m['loss']:.4f} | Bin: {m['binary_loss']:.4f} | Sub: {m['subclass_loss']:.4f} | Aux: {m['aux_loss']:.4f} | Seg: {m['seg_loss']:.4f} | SegBCE: {m['seg_bce']:.4f} | SegDiceLoss: {m['seg_dice_loss']:.4f} | PseudoDice: {m['pseudo_dice']:.4f} | PseudoIoU: {m['pseudo_iou']:.4f} | SkippedBad: {m['skipped_bad_batches']}")
    lines.append(f"{prefix} Acc5: {m['acc5']:.4f} | MacroRecall5: {m['macro_recall5']:.4f} | MacroF1_5: {m['macro_f1_5']:.4f}")
    lines.append(f"{prefix} BinAcc: {m['binary_acc']:.4f} | BinF1: {m['binary_f1']:.4f} | BinMacroRecall: {m['binary_macro_recall']:.4f} | SubMacroRecall: {m['sub_macro_recall']:.4f} | SubMacroF1: {m['sub_macro_f1']:.4f}")
    per = m['per_class_recall5']
    if len(per) == 5:
        lines.append(prefix + ' Per-class Recall: ' + ', '.join([f'{name}={float(v):.4f}' for name, v in zip(LABEL_NAMES_5, per)]))
    lines.append(prefix + ' Binary Confusion Matrix:'); lines.append(str(m['binary_cm']))
    lines.append(prefix + ' Subclass Confusion Matrix:'); lines.append(str(m['sub_cm']))
    lines.append(prefix + ' 5-class Confusion Matrix:'); lines.append(str(m['cm5']))
    for line in lines:
        if logger is None: print(line)
        else: logger.info(line)
    print_intercept_stats(prefix, m, logger=logger)


def main():
    args = parse_args()
    run_name, run_dir = build_experiment_dir(args)
    save_dir = run_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    log_path = save_dir / f'{run_name}.log'
    args_json_path = save_dir / f'{run_name}_args.json'
    csv_path = save_dir / f'{run_name}_stage3_log.csv'
    curve_dir = save_dir / 'curves'

    logger = setup_logger(log_path)
    save_args_json(args, args_json_path)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    logger.info(f'Run name: {run_name}')
    logger.info(f'Run dir: {save_dir}')
    logger.info(f'Log file: {log_path}')
    logger.info(f'Args file: {args_json_path}')

    train_ds, val_ds, test_ds = make_datasets(args)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=False)

    model = build_model(args, device)
    maybe_freeze(model, args)
    optimizer = make_optimizer(model, args)
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=max(1, min(3, args.epochs // 4)), total_epochs=args.epochs, base_lrs=[args.backbone_lr, args.lr], min_lr=args.lr_min)
    scaler = GradScaler(enabled=args.amp)

    binary_counts = getattr(train_ds, 'binary_counts', [7254, 5724])
    subclass_counts = getattr(train_ds, 'subclass_counts_4', [2048, 1907, 1353, 416])
    binary_loss = BalancedSoftmaxLossStable(torch.tensor(binary_counts, dtype=torch.float32, device=device), label_smoothing=args.label_smoothing, logit_clip=args.logit_clip) if args.binary_loss_type == 'balanced_softmax' else LabelSmoothingCE(smoothing=args.label_smoothing)
    subclass_loss = BalancedSoftmaxLossStable(torch.tensor(subclass_counts, dtype=torch.float32, device=device), label_smoothing=args.label_smoothing, logit_clip=args.logit_clip) if args.subclass_loss_type == 'balanced_softmax' else LabelSmoothingCE(smoothing=args.label_smoothing)
    losses = {'binary': binary_loss, 'subclass': subclass_loss}

    best_val = -1.0
    best_epoch = -1
    patience = 0
    history = []

    last_ckpt_path = save_dir / f'{run_name}_last_model_stage3.pth'
    best_ckpt_path = save_dir / f'{run_name}_best_model_stage3.pth'

    logger.info('=== Stage3 V35 CAM-aligned decoder: current main seg head + d2/d3/d4 seg head ===')
    logger.info(f'train_pseudo_mask_dir: {args.train_pseudo_mask_dir}')
    logger.info(f'val_pseudo_mask_dir: {args.val_pseudo_mask_dir if args.val_pseudo_mask_dir else "<none>"}')
    logger.info(f'test_pseudo_mask_dir: {args.test_pseudo_mask_dir if args.test_pseudo_mask_dir else "<none>"}')
    logger.info(f'copy_cd_mult={args.copy_cd_mult} | copy_hyp_mult={args.copy_hyp_mult} (train only)')
    logger.info('Segmentation supervision rule: ONLY abnormal samples with has_mask=True will contribute to seg loss.')
    logger.info(f'skip_nan_batch={args.skip_nan_batch} | normalize_mask_255={args.normalize_mask_255} | logit_clip={args.logit_clip}')
    logger.info(f'binary_abn_threshold={args.binary_abn_threshold} | train_binary_abn_threshold={args.train_binary_abn_threshold} | seg_eval_threshold={args.seg_eval_threshold}')

    for epoch in range(args.epochs):
        scheduler.step(epoch)
        lrs = [pg['lr'] for pg in optimizer.param_groups]
        logger.info('')
        logger.info(f'Epoch [{epoch+1}/{args.epochs}] | backbone_lr={lrs[0]:.6e} | head_lr={lrs[1]:.6e}')

        train_m = run_epoch(model, train_loader, optimizer, scaler, device, losses, args, train=True)
        with torch.no_grad():
            val_m = run_epoch(model, val_loader, optimizer, scaler, device, losses, args, train=False)

        print_metrics('Train', train_m, logger=logger)
        print_metrics('Val', val_m, logger=logger)
        save_epoch_confusions(save_dir, epoch + 1, 'train', train_m)
        save_epoch_confusions(save_dir, epoch + 1, 'val', val_m)

        joint_val = 0.5 * val_m['binary_macro_recall'] + 0.5 * val_m['sub_macro_recall']
        append_history(history, epoch + 1, train_m, val_m, joint_val)
        save_history_curves(history, curve_dir)

        write_epoch_log(csv_path, {'epoch': epoch + 1, 'train_loss': train_m['loss'], 'train_acc5': train_m['acc5'], 'train_macro_recall5': train_m['macro_recall5'], 'train_macro_f1_5': train_m['macro_f1_5'], 'train_bin_macro_recall': train_m['binary_macro_recall'], 'train_sub_macro_recall': train_m['sub_macro_recall'], 'train_seg_loss': train_m['seg_loss'], 'train_seg_bce': train_m['seg_bce'], 'train_seg_dice_loss': train_m['seg_dice_loss'], 'train_pseudo_dice': train_m['pseudo_dice'], 'train_pseudo_iou': train_m['pseudo_iou'], 'val_loss': val_m['loss'], 'val_acc5': val_m['acc5'], 'val_macro_recall5': val_m['macro_recall5'], 'val_macro_f1_5': val_m['macro_f1_5'], 'val_binary_f1': val_m['binary_f1'], 'val_bin_macro_recall': val_m['binary_macro_recall'], 'val_sub_macro_recall': val_m['sub_macro_recall'], 'val_sub_macro_f1': val_m['sub_macro_f1'], 'val_seg_loss': val_m['seg_loss'], 'val_seg_bce': val_m['seg_bce'], 'val_seg_dice_loss': val_m['seg_dice_loss'], 'val_pseudo_dice': val_m['pseudo_dice'], 'val_pseudo_iou': val_m['pseudo_iou'], 'val_hyp_intercept_rate': float(val_m['intercept_rates'][3]), 'joint_val': joint_val})

        save_checkpoint(last_ckpt_path, model, optimizer, epoch + 1, best_val, args)
        if joint_val > best_val:
            best_val = joint_val
            best_epoch = epoch + 1
            patience = 0
            save_checkpoint(best_ckpt_path, model, optimizer, epoch + 1, best_val, args)
            logger.info(f'[best] saved {best_ckpt_path.name} with joint_val={best_val:.4f}')
        else:
            patience += 1
            logger.info(f'[early-stop] no improvement count = {patience}/{args.early_stop_patience}')
            if patience >= args.early_stop_patience:
                logger.info('Early stopping triggered.')
                break

    logger.info('')
    logger.info(f'Loading best checkpoint from epoch {best_epoch} for final test evaluation...')
    best_ckpt = torch.load(best_ckpt_path, map_location='cpu')
    model.load_state_dict(best_ckpt['state_dict'], strict=True)
    model.to(device)
    with torch.no_grad():
        test_m = run_epoch(model, test_loader, optimizer, scaler, device, losses, args, train=False)
    print_metrics('Test', test_m, logger=logger)
    write_epoch_log(csv_path, {'epoch': 'final_test', 'joint_val': best_val, 'test_loss': test_m['loss'], 'test_acc5': test_m['acc5'], 'test_macro_recall5': test_m['macro_recall5'], 'test_macro_f1_5': test_m['macro_f1_5'], 'test_binary_f1': test_m['binary_f1'], 'test_bin_macro_recall': test_m['binary_macro_recall'], 'test_sub_macro_recall': test_m['sub_macro_recall'], 'test_sub_macro_f1': test_m['sub_macro_f1'], 'test_seg_loss': test_m['seg_loss'], 'test_seg_bce': test_m['seg_bce'], 'test_seg_dice_loss': test_m['seg_dice_loss'], 'test_pseudo_dice': test_m['pseudo_dice'], 'test_pseudo_iou': test_m['pseudo_iou'], 'test_hyp_intercept_rate': float(test_m['intercept_rates'][3])})

    np.save(save_dir / 'test_binary_cm.npy', test_m['binary_cm'])
    np.save(save_dir / 'test_subclass_cm.npy', test_m['sub_cm'])
    np.save(save_dir / 'test_cm5.npy', test_m['cm5'])
    logger.info(f'Test confusion matrices saved to: {save_dir}')
    logger.info(f'Final test metrics have also been appended to: {csv_path.name}')


if __name__ == '__main__':
    main()
