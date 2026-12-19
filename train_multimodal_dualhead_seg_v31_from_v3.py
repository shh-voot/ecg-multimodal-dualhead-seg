import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import json, math, argparse, random
from datetime import datetime
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader, WeightedRandomSampler
from dataset_ecg_multimodal_dualhead_seg import ECGMultiModalDualHeadSegDataset
from model_resnet50_cam_unet_multimodal_dualhead_seg_v3 import ResNet50_CAM_UNet_MultiModal_DualHead_Seg_V3


def log_print(msg, log_file=None):
    print(msg)
    if log_file is not None:
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(str(msg) + '\n')


class BalancedSoftmaxLossStable(nn.Module):
    """数值更稳的 Balanced Softmax：
    1) log_counts 固定保存为 fp32
    2) 前向时强制用 fp32 计算 CE
    3) 对 logits 做 clamp，减少 AMP/极值下溢出风险
    """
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


class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        prob = torch.sigmoid(logits)
        target = target.float()
        inter = (prob * target).sum(dim=(1, 2, 3))
        union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        return 1 - ((2 * inter + self.eps) / (union + self.eps)).mean()


class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, max_epochs, min_lrs):
        self.optimizer = optimizer
        self.warmup_epochs = max(1, int(warmup_epochs))
        self.max_epochs = max(self.warmup_epochs + 1, int(max_epochs))
        self.min_lrs = min_lrs
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def step_epoch(self, epoch):
        for i, pg in enumerate(self.optimizer.param_groups):
            base_lr = self.base_lrs[i]
            min_lr = self.min_lrs[i]
            if epoch <= self.warmup_epochs:
                lr = base_lr * epoch / self.warmup_epochs
            else:
                progress = min(max((epoch - self.warmup_epochs) / max(1, self.max_epochs - self.warmup_epochs), 0.0), 1.0)
                lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
            pg['lr'] = lr

    def get_last_lrs(self):
        return [pg['lr'] for pg in self.optimizer.param_groups]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--index_csv', type=str, required=True)
    p.add_argument('--ptbxl_dir', type=str, required=True)
    p.add_argument('--pseudo_mask_dir', type=str, default='')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--img_h', type=int, default=256)
    p.add_argument('--img_w', type=int, default=192)
    p.add_argument('--signal_length', type=int, default=5000)
    p.add_argument('--backbone2d_lr', type=float, default=2e-5)
    p.add_argument('--encoder1d_lr', type=float, default=5e-5)
    p.add_argument('--head_lr', type=float, default=1e-4)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--save_dir', type=str, default='runs_multimodal_dualhead_seg_v31_stable')
    p.add_argument('--early_stop_patience', type=int, default=8)
    p.add_argument('--warmup_epochs', type=int, default=4)
    p.add_argument('--min_lr_scale', type=float, default=0.1)
    p.add_argument('--unfreeze_encoder1_epoch', type=int, default=8)
    p.add_argument('--label_smoothing', type=float, default=0.03)
    p.add_argument('--cls_aux_weight', type=float, default=0.1)
    p.add_argument('--binary_loss_weight', type=float, default=0.7)
    p.add_argument('--subclass_loss_weight', type=float, default=1.0)
    p.add_argument('--seg_loss_weight', type=float, default=0.3)
    p.add_argument('--cam_mid_channels', type=int, default=512)
    p.add_argument('--cam_dropout_p', type=float, default=0.35)
    p.add_argument('--aux_dropout_p', type=float, default=0.45)
    p.add_argument('--dropout_1d', type=float, default=0.1)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--random_erasing_p', type=float, default=0.35)
    p.add_argument('--random_erasing_scale_min', type=float, default=0.02)
    p.add_argument('--random_erasing_scale_max', type=float, default=0.08)
    p.add_argument('--random_erasing_ratio_min', type=float, default=0.3)
    p.add_argument('--random_erasing_ratio_max', type=float, default=3.3)
    p.add_argument('--amp', action='store_true')
    p.add_argument('--pretrained', action='store_true')
    p.add_argument('--disable_aniso_sa', action='store_true')
    p.add_argument('--disable_bilstm', action='store_true')
    p.add_argument('--multilabel_pretrain_ckpt', type=str, default='')
    p.add_argument('--copy_cd_mult', type=float, default=1.2)
    p.add_argument('--copy_hyp_mult', type=float, default=2.5)
    p.add_argument('--use_weighted_sampler', action='store_true')
    p.add_argument('--sampler_power', type=float, default=0.5)
    p.add_argument('--binary_loss_type', type=str, default='ce', choices=['ce', 'balanced_softmax'])
    p.add_argument('--subclass_loss_type', type=str, default='balanced_softmax', choices=['ce', 'balanced_softmax'])
    p.add_argument('--grad_clip', type=float, default=5.0)
    p.add_argument('--skip_nan_batch', action='store_true')
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)



def freeze_backbone_bn_stats(module):
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.eval()
            if getattr(m, 'weight', None) is not None:
                m.weight.requires_grad = True
            if getattr(m, 'bias', None) is not None:
                m.bias.requires_grad = True



def freeze_initial_and_encoder1(model):
    for p in model.initial.parameters():
        p.requires_grad = False
    for p in model.encoder1.parameters():
        p.requires_grad = False
    print('已冻结层: initial, encoder1')



def unfreeze_encoder1(model):
    for p in model.encoder1.parameters():
        p.requires_grad = True
    print('已解冻层: encoder1')



def compute_confusion_matrix(preds, labels, num_classes):
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for t, p in zip(labels.view(-1), preds.view(-1)):
        cm[t.long(), p.long()] += 1
    return cm



def compute_recall_from_cm(cm):
    recalls = []
    for i in range(cm.size(0)):
        denom = cm[i, :].sum().item()
        recalls.append(0.0 if denom == 0 else cm[i, i].item() / denom)
    return recalls



def make_ce_weight(counts):
    counts = torch.tensor(counts, dtype=torch.float32)
    w = 1.0 / counts.clamp_min(1.0)
    return w / w.mean()



def build_loss(loss_type, counts, label_smoothing, device):
    if loss_type == 'balanced_softmax':
        return BalancedSoftmaxLossStable(
            torch.tensor(counts, dtype=torch.float32, device=device),
            label_smoothing=label_smoothing
        )
    return nn.CrossEntropyLoss(
        weight=make_ce_weight(counts).to(device),
        label_smoothing=label_smoothing
    )



def get_train_loader(dataset, args):
    g = torch.Generator()
    g.manual_seed(args.seed)
    if args.use_weighted_sampler:
        labels = [int(s['label']) for s in dataset.samples]
        counter = Counter(labels)
        class_weights = [1.0 / (counter[i] ** args.sampler_power) for i in range(5)]
        sample_weights = torch.DoubleTensor([class_weights[y] for y in labels])
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        return DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers,
                          pin_memory=True, worker_init_fn=seed_worker, generator=g)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                      pin_memory=True, worker_init_fn=seed_worker, generator=g)



def get_val_loader(dataset, args):
    g = torch.Generator()
    g.manual_seed(args.seed)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                      pin_memory=True, worker_init_fn=seed_worker, generator=g)



def collect_param_groups(model):
    backbone2d_modules = [model.initial, model.encoder1, model.encoder2, model.encoder3, model.encoder4, model.eca, model.aniso, model.spatial_attn]
    encoder1d_modules = [model.encoder1d]
    head_modules = [
        model.cam_head, model.aux_head_2d, model.fusion,
        model.binary_head_main, model.binary_head_aux,
        model.subclass_head_main, model.subclass_head_aux,
        model.reduce4, model.reduce3, model.reduce2, model.reduce1,
        model.up3, model.up2, model.up1, model.seg_head
    ]
    p2d, p1d, ph = [], [], []
    for m in backbone2d_modules:
        p2d.extend([p for p in m.parameters() if p.requires_grad])
    for m in encoder1d_modules:
        p1d.extend([p for p in m.parameters() if p.requires_grad])
    for m in head_modules:
        ph.extend([p for p in m.parameters() if p.requires_grad])
    return p2d, p1d, ph



def compute_seg_loss(seg_logits, seg_mask):
    if seg_logits.numel() == 0:
        return seg_logits.sum() * 0.0
    bce = F.binary_cross_entropy_with_logits(seg_logits, seg_mask.float())
    dice = DiceLoss()(seg_logits, seg_mask.float())
    return 0.5 * bce + 0.5 * dice



def tensor_has_bad(x):
    return bool((~torch.isfinite(x)).any().item())



def check_outputs_for_bad(outputs):
    for k, v in outputs.items():
        if torch.is_tensor(v) and tensor_has_bad(v):
            return True, k
    return False, ''



def compute_losses(outputs, y_bin, y_sub, seg_mask, has_mask, bin_criterion, sub_criterion, args):
    b_logits = outputs['binary_logits']
    b_aux = outputs['binary_aux_logits']
    s_logits = outputs['subclass_logits']
    s_aux = outputs['subclass_aux_logits']
    seg_logits = outputs['seg_logits']

    loss_bin_main = bin_criterion(b_logits, y_bin)
    loss_bin_aux = bin_criterion(b_aux, y_bin)

    valid = y_sub >= 0
    if valid.any():
        loss_sub_main = sub_criterion(s_logits[valid], y_sub[valid])
        loss_sub_aux = sub_criterion(s_aux[valid], y_sub[valid])
    else:
        zero = b_logits.sum() * 0.0
        loss_sub_main = zero
        loss_sub_aux = zero

    if has_mask.any():
        loss_seg = compute_seg_loss(seg_logits[has_mask.bool()], seg_mask[has_mask.bool()])
    else:
        loss_seg = seg_logits.sum() * 0.0

    loss_bin = loss_bin_main + args.cls_aux_weight * loss_bin_aux
    loss_sub = loss_sub_main + args.cls_aux_weight * loss_sub_aux
    total = args.binary_loss_weight * loss_bin + args.subclass_loss_weight * loss_sub + args.seg_loss_weight * loss_seg
    return total, loss_bin, loss_sub, loss_seg



def run_epoch(model, loader, optimizer, scaler, bin_criterion, sub_criterion, device, args, train=True, log_file=None):
    model.train() if train else model.eval()
    freeze_backbone_bn_stats(model.initial)
    freeze_backbone_bn_stats(model.encoder1)
    freeze_backbone_bn_stats(model.encoder2)
    freeze_backbone_bn_stats(model.encoder3)
    freeze_backbone_bn_stats(model.encoder4)
    freeze_backbone_bn_stats(model.encoder1d)

    total_loss = total_bin = total_sub = total_seg = 0.0
    total = correct_bin = 0
    cm_bin = torch.zeros(2, 2, dtype=torch.int64)
    cm_sub = torch.zeros(4, 4, dtype=torch.int64)
    valid_sub_total = valid_sub_correct = 0
    mixup_batches = 0
    skipped_bad_batches = 0

    iterator = tqdm(loader, desc='Train' if train else 'Val', leave=False)
    for batch_idx, batch in enumerate(iterator):
        images, signals, y_bin, y_sub, y5, seg_mask, has_mask = batch
        images = images.to(device, non_blocking=True)
        signals = signals.to(device, non_blocking=True)
        y_bin = y_bin.to(device, non_blocking=True)
        y_sub = y_sub.to(device, non_blocking=True)
        seg_mask = seg_mask.to(device, non_blocking=True)
        has_mask = has_mask.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=args.amp):
            outputs = model(images, signals)
            bad_out, bad_name = check_outputs_for_bad(outputs)
            if bad_out:
                msg = f'[BadBatch] {"Train" if train else "Val"} batch={batch_idx} outputs[{bad_name}] 出现 NaN/Inf'
                log_print(msg, log_file)
                if train and args.skip_nan_batch:
                    skipped_bad_batches += 1
                    optimizer.zero_grad(set_to_none=True)
                    continue
                raise RuntimeError(msg)

            loss, loss_bin, loss_sub, loss_seg = compute_losses(
                outputs, y_bin, y_sub, seg_mask, has_mask, bin_criterion, sub_criterion, args
            )

        if not torch.isfinite(loss):
            msg = f'[BadBatch] {"Train" if train else "Val"} batch={batch_idx} loss 出现 NaN/Inf | bin={loss_bin.item()} sub={loss_sub.item()} seg={loss_seg.item()}'
            log_print(msg, log_file)
            if train and args.skip_nan_batch:
                skipped_bad_batches += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            raise RuntimeError(msg)

        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if not torch.isfinite(grad_norm):
                msg = f'[BadGrad] Train batch={batch_idx} grad_norm 出现 NaN/Inf'
                log_print(msg, log_file)
                if args.skip_nan_batch:
                    skipped_bad_batches += 1
                    optimizer.zero_grad(set_to_none=True)
                    continue
                raise RuntimeError(msg)
            scaler.step(optimizer)
            scaler.update()

        pred_bin = outputs['binary_logits'].argmax(dim=1)
        pred_sub = outputs['subclass_logits'].argmax(dim=1)

        total_loss += float(loss.item())
        total_bin += float(loss_bin.item())
        total_sub += float(loss_sub.item())
        total_seg += float(loss_seg.item())
        total += images.size(0)
        correct_bin += (pred_bin == y_bin).sum().item()
        cm_bin += compute_confusion_matrix(pred_bin.cpu(), y_bin.cpu(), 2)

        valid = y_sub >= 0
        if valid.any():
            valid_sub_total += valid.sum().item()
            valid_sub_correct += (pred_sub[valid] == y_sub[valid]).sum().item()
            cm_sub += compute_confusion_matrix(pred_sub[valid].cpu(), y_sub[valid].cpu(), 4)

    num_effective_batches = max(1, len(loader) - skipped_bad_batches)
    bin_recalls = compute_recall_from_cm(cm_bin)
    sub_recalls = compute_recall_from_cm(cm_sub)
    return {
        'avg_loss': total_loss / num_effective_batches,
        'avg_bin_loss': total_bin / num_effective_batches,
        'avg_sub_loss': total_sub / num_effective_batches,
        'avg_seg_loss': total_seg / num_effective_batches,
        'binary_acc': correct_bin / max(total, 1),
        'binary_macro_recall': sum(bin_recalls) / len(bin_recalls),
        'binary_cm': cm_bin,
        'subclass_acc': valid_sub_correct / max(valid_sub_total, 1),
        'subclass_macro_recall': sum(sub_recalls) / len(sub_recalls),
        'subclass_cm': cm_sub,
        'mixup_batches': mixup_batches,
        'skipped_bad_batches': skipped_bad_batches,
    }



def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(args.save_dir, f'train_log_{timestamp}.txt')
    args_path = os.path.join(args.save_dir, f'train_args_{timestamp}.json')
    with open(args_path, 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log_print(f'当前使用的设备: {device}', log_path)

    train_dataset = ECGMultiModalDualHeadSegDataset(
        index_csv=args.index_csv, ptbxl_dir=args.ptbxl_dir, pseudo_mask_dir=args.pseudo_mask_dir,
        split='train', img_h=args.img_h, img_w=args.img_w, signal_length=args.signal_length,
        random_erasing_p=args.random_erasing_p,
        random_erasing_scale=(args.random_erasing_scale_min, args.random_erasing_scale_max),
        random_erasing_ratio=(args.random_erasing_ratio_min, args.random_erasing_ratio_max),
        copy_cd_mult=args.copy_cd_mult, copy_hyp_mult=args.copy_hyp_mult
    )
    val_dataset = ECGMultiModalDualHeadSegDataset(
        index_csv=args.index_csv, ptbxl_dir=args.ptbxl_dir, pseudo_mask_dir=args.pseudo_mask_dir,
        split='val', img_h=args.img_h, img_w=args.img_w, signal_length=args.signal_length
    )
    train_loader = get_train_loader(train_dataset, args)
    val_loader = get_val_loader(val_dataset, args)

    model = ResNet50_CAM_UNet_MultiModal_DualHead_Seg_V3(
        pretrained=args.pretrained and (args.multilabel_pretrain_ckpt == ''),
        cam_mid_channels=args.cam_mid_channels,
        cam_dropout_p=args.cam_dropout_p,
        aux_dropout_p=args.aux_dropout_p,
        dropout_1d=args.dropout_1d,
        use_aniso_sa=not args.disable_aniso_sa,
        use_bilstm=not args.disable_bilstm
    ).to(device)

    if args.multilabel_pretrain_ckpt:
        model.load_multilabel_pretrain_backbone(args.multilabel_pretrain_ckpt)

    freeze_initial_and_encoder1(model)

    log_print(f'训练样本数: {len(train_dataset)} | 验证样本数: {len(val_dataset)}', log_path)
    log_print('模型结构: 共享多模态 backbone + 二分类头 + 四分类头 + 原UNet分割头 + 1D多尺度并联池化/BiLSTM增强', log_path)
    log_print(f'5-class counts: {train_dataset.get_class_counts_5()}', log_path)
    log_print(f'binary counts: {train_dataset.get_binary_counts()}', log_path)
    log_print(f'subclass counts: {train_dataset.get_subclass_counts()}', log_path)

    bin_criterion = build_loss(args.binary_loss_type, train_dataset.get_binary_counts(), args.label_smoothing, device)
    sub_criterion = build_loss(args.subclass_loss_type, train_dataset.get_subclass_counts(), args.label_smoothing, device)

    p2d, p1d, ph = collect_param_groups(model)
    optimizer = optim.AdamW(
        [
            {'params': p2d, 'lr': args.backbone2d_lr},
            {'params': p1d, 'lr': args.encoder1d_lr},
            {'params': ph, 'lr': args.head_lr},
        ],
        weight_decay=args.weight_decay
    )
    scheduler = WarmupCosineScheduler(
        optimizer, args.warmup_epochs, args.epochs,
        [
            args.backbone2d_lr * args.min_lr_scale,
            args.encoder1d_lr * args.min_lr_scale,
            args.head_lr * args.min_lr_scale,
        ]
    )
    scaler = GradScaler(enabled=args.amp)

    best_loss = float('inf')
    best_macro = -1.0
    best_epoch_loss = 0
    best_epoch_macro = 0
    early_stop_counter = 0
    encoder1_unfrozen = False

    train_losses, val_losses, val_bin_accs, val_sub_accs, val_macros = [], [], [], [], []

    for epoch in range(1, args.epochs + 1):
        scheduler.step_epoch(epoch)
        lrs = scheduler.get_last_lrs()
        log_print(f'\nEpoch [{epoch}/{args.epochs}] | lr_2d: {lrs[0]:.6e} | lr_1d: {lrs[1]:.6e} | lr_head: {lrs[2]:.6e}', log_path)

        if (not encoder1_unfrozen) and epoch >= args.unfreeze_encoder1_epoch:
            unfreeze_encoder1(model)
            encoder1_unfrozen = True
            p2d, p1d, ph = collect_param_groups(model)
            optimizer = optim.AdamW(
                [
                    {'params': p2d, 'lr': lrs[0]},
                    {'params': p1d, 'lr': lrs[1]},
                    {'params': ph, 'lr': lrs[2]},
                ],
                weight_decay=args.weight_decay
            )
            scheduler.optimizer = optimizer
            log_print(f'到达固定解冻 epoch={args.unfreeze_encoder1_epoch}，已解冻 encoder1', log_path)

        train_metrics = run_epoch(model, train_loader, optimizer, scaler, bin_criterion, sub_criterion, device, args, train=True, log_file=log_path)
        val_metrics = run_epoch(model, val_loader, optimizer, scaler, bin_criterion, sub_criterion, device, args, train=False, log_file=log_path)

        train_losses.append(train_metrics['avg_loss'])
        val_losses.append(val_metrics['avg_loss'])
        val_bin_accs.append(val_metrics['binary_acc'])
        val_sub_accs.append(val_metrics['subclass_acc'])
        macro_joint = 0.5 * val_metrics['binary_macro_recall'] + 0.5 * val_metrics['subclass_macro_recall']
        val_macros.append(macro_joint)

        log_print(
            f"Train Loss: {train_metrics['avg_loss']:.4f} | Bin: {train_metrics['avg_bin_loss']:.4f} | Sub: {train_metrics['avg_sub_loss']:.4f} | Seg: {train_metrics['avg_seg_loss']:.4f} | Binary Acc: {train_metrics['binary_acc']:.4f} | MixUp Batches: {train_metrics['mixup_batches']} | SkippedBad: {train_metrics['skipped_bad_batches']}",
            log_path
        )
        log_print(
            f"Val   Loss: {val_metrics['avg_loss']:.4f} | Bin: {val_metrics['avg_bin_loss']:.4f} | Sub: {val_metrics['avg_sub_loss']:.4f} | Seg: {val_metrics['avg_seg_loss']:.4f} | Binary Acc: {val_metrics['binary_acc']:.4f} | Binary Macro Recall: {val_metrics['binary_macro_recall']:.4f} | Subclass Acc: {val_metrics['subclass_acc']:.4f} | Subclass Macro Recall: {val_metrics['subclass_macro_recall']:.4f} | SkippedBad: {val_metrics['skipped_bad_batches']}",
            log_path
        )
        log_print('Binary Confusion Matrix:', log_path)
        log_print(str(val_metrics['binary_cm']), log_path)
        log_print('Subclass Confusion Matrix:', log_path)
        log_print(str(val_metrics['subclass_cm']), log_path)

        if val_metrics['avg_loss'] < best_loss:
            best_loss = val_metrics['avg_loss']
            best_epoch_loss = epoch
            early_stop_counter = 0
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model_loss_dualhead_seg_v31_stable.pth'))
            log_print(f'[Best Loss] 已保存 epoch {epoch} 的模型.', log_path)
        else:
            early_stop_counter += 1
            log_print(f'EarlyStopping 计数器: {early_stop_counter}/{args.early_stop_patience}', log_path)

        if macro_joint > best_macro:
            best_macro = macro_joint
            best_epoch_macro = epoch
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model_macro_dualhead_seg_v31_stable.pth'))
            log_print(f'[Best Macro] 已保存 epoch {epoch} 的模型.', log_path)

        if early_stop_counter >= args.early_stop_patience:
            log_print(
                f'\n验证集指标连续不改善，在 epoch {epoch} 提前停止训练.\n最佳验证 Loss: {best_loss:.4f}，出自 epoch {best_epoch_loss}\n最佳联合 Macro: {best_macro:.4f}，出自 epoch {best_epoch_macro}',
                log_path
            )
            break

    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.save_dir, 'loss_curve.png'))
    plt.close()

    plt.figure()
    plt.plot(val_bin_accs, label='Val Binary Acc')
    plt.plot(val_sub_accs, label='Val Subclass Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.save_dir, 'acc_curve.png'))
    plt.close()

    plt.figure()
    plt.plot(val_macros, label='Joint Macro')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.save_dir, 'macro_curve.png'))
    plt.close()

    log_print('\n训练过程全部结束.', log_path)
    log_print(f'最佳 Loss 模型 epoch: {best_epoch_loss}, 对应验证 Loss: {best_loss:.4f}', log_path)
    log_print(f'最佳联合 Macro epoch: {best_epoch_macro}, 对应联合 Macro: {best_macro:.4f}', log_path)
    log_print(f'各类曲线图已保存至: {args.save_dir}', log_path)


if __name__ == '__main__':
    main()
