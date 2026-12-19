# -*- coding: utf-8 -*-
"""
Second-round pseudo-mask generation v38.

This script computes LayerCAM on the fly from the same best checkpoint, so it does not need
an existing cam_npy_dir. It keeps the first-round seed mask and only adds regions that satisfy:
segmentation prediction high confidence + ECG black line + on-the-fly LayerCAM mid/high response + near first seed.

Output only:
  <save_dir>/<split>_pseudo_masks/*.png
  <save_dir>/<split>_secondround_summary.csv
No preview images are generated.

Important: put this file in the same project folder as
  generate_secondround_seed_segcam_pseudo_masks_v37_workers3.py
because it reuses the already-tested PTB-XL dataset/model utilities from v37.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Reuse the stable utilities from your previous v37 script.
import generate_secondround_seed_segcam_pseudo_masks_v37_workers3 as v37

LABEL_NAMES_5 = ["NORM", "MI", "STTC", "CD", "HYP"]


def parse_layers_and_weights(target_layers: str, layer_weights: str):
    layers = [x.strip() for x in target_layers.split(',') if x.strip()]
    weights = [float(x.strip()) for x in layer_weights.split(',') if x.strip()]
    if len(layers) != len(weights):
        raise ValueError("target_layers and layer_weights length mismatch")
    s = sum(weights)
    if s <= 0:
        raise ValueError("layer_weights sum must be > 0")
    return layers, [w / s for w in weights]


class ActivationsAndGradients:
    def __init__(self, module):
        self.activations = None
        self.gradients = None
        self.h_fwd = module.register_forward_hook(self._forward_hook)
        self.h_bwd = module.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def clear(self):
        self.activations = None
        self.gradients = None

    def remove(self):
        self.h_fwd.remove()
        self.h_bwd.remove()
        self.clear()


def get_target_module(model, name: str):
    if name == "cam_head":
        return model.cam_head
    if name == "encoder4":
        return model.encoder4
    if name == "encoder3":
        return model.encoder3
    if name == "encoder2":
        return model.encoder2
    if name == "encoder1":
        return model.encoder1
    raise ValueError(f"Unsupported target layer: {name}")


def forward_for_layercam(model, image_b, signal_b):
    # Use the same CAM-friendly classification path as your LayerCAM scripts.
    if hasattr(model, "forward_features_2d"):
        x0, x1, x2, x3, x4 = model.forward_features_2d(image_b)
        cam_feat = model.cam_head(x4)
        if hasattr(model, "pool2d"):
            vec2d = model.pool2d(cam_feat).flatten(1)
        else:
            vec2d = F.adaptive_avg_pool2d(cam_feat, 1).flatten(1)
        vec1d = model.encoder1d(signal_b)
        fused = model.fusion(torch.cat([vec2d, vec1d], dim=1))
        return {
            "binary_logits": model.binary_head_main(fused),
            "subclass_logits": model.subclass_head_main(fused),
        }

    out = v37.forward_model(model, image_b, signal_b)
    if isinstance(out, dict) and "binary_logits" in out and "subclass_logits" in out:
        return {"binary_logits": out["binary_logits"], "subclass_logits": out["subclass_logits"]}
    raise RuntimeError("Cannot compute LayerCAM: model output does not contain binary_logits/subclass_logits.")


def layercam_from_hooks(acts: torch.Tensor, grads: torch.Tensor) -> torch.Tensor:
    weights = F.relu(grads)
    cam = (weights * acts).sum(dim=1, keepdim=False)
    return F.relu(cam)[0]


def compute_layercam_on_the_fly(model, image_b, signal_b, label5: int, layer_names: List[str], layer_weights: List[float], img_h: int, img_w: int):
    hooks = [ActivationsAndGradients(get_target_module(model, n)) for n in layer_names]
    model.zero_grad(set_to_none=True)
    try:
        # BiLSTM backward in eval may trigger cuDNN RNN backward restriction; disable cuDNN for this backward only.
        with torch.backends.cudnn.flags(enabled=False):
            outputs = forward_for_layercam(model, image_b, signal_b)
            score = outputs["binary_logits"][0, 0] if label5 == 0 else outputs["subclass_logits"][0, label5 - 1]
            score.backward(retain_graph=False)

        merged = None
        for hook, w in zip(hooks, layer_weights):
            if hook.activations is None or hook.gradients is None:
                raise RuntimeError("LayerCAM hook did not capture activations/gradients. Check target layer names.")
            acts = hook.activations.detach()
            grads = hook.gradients.detach()
            cam = layercam_from_hooks(acts, grads)
            cam = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=(img_h, img_w), mode="bilinear", align_corners=False)[0, 0]
            cam = cam - cam.min()
            cam = cam / cam.max().clamp_min(1e-8)
            merged = cam * w if merged is None else merged + cam * w
            hook.clear()
            del acts, grads, cam

        merged = merged - merged.min()
        merged = merged / merged.max().clamp_min(1e-8)
        return merged.detach().float().cpu().numpy().astype(np.float32)
    finally:
        for hook in hooks:
            hook.remove()
        model.zero_grad(set_to_none=True)


def parse_args():
    p = argparse.ArgumentParser(description="Second-round pseudo-mask v38: seed + seg prediction + on-the-fly LayerCAM + ECG line.")
    p.add_argument("--project_dir", type=str, default=r"D:\pythonproject")
    p.add_argument("--index_csv", type=str, required=True)
    p.add_argument("--ptbxl_dir", type=str, required=True)
    p.add_argument("--ptbxl_database_csv", type=str, default="")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    p.add_argument("--save_dir", type=str, required=True)
    p.add_argument("--first_seed_mask_dir", type=str, required=True)
    p.add_argument("--image_root", type=str, default="")

    p.add_argument("--model_module", type=str, default="model_resnet50_cam_unet_multimodal_dualhead_seg_v35_cam_aligned_decoder")
    p.add_argument("--model_class", type=str, default="")
    p.add_argument("--cam_mid_channels", type=int, default=512)
    p.add_argument("--cam_dropout_p", type=float, default=0.35)
    p.add_argument("--aux_dropout_p", type=float, default=0.45)
    p.add_argument("--dropout_1d", type=float, default=0.1)
    p.add_argument("--disable_aniso_sa", action="store_true")
    p.add_argument("--disable_bilstm", action="store_true")

    p.add_argument("--img_h", type=int, default=256)
    p.add_argument("--img_w", type=int, default=192)
    p.add_argument("--signal_length", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=3)
    p.add_argument("--prefer_sampling", type=str, default="hr", choices=["hr", "lr"])
    p.add_argument("--imagenet_norm", action="store_true")
    p.add_argument("--amp", action="store_true", help="Only used for segmentation forward; LayerCAM backward uses full precision.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--target_layers", type=str, default="encoder4,encoder3,encoder2")
    p.add_argument("--layer_weights", type=str, default="0.5,0.3,0.2")
    p.add_argument("--save_cam_npy", action="store_true")

    p.add_argument("--pred_thresh", type=float, default=0.65)
    p.add_argument("--cam_quantile", type=float, default=0.55)
    p.add_argument("--cam_thresh", type=float, default=0.20)
    p.add_argument("--line_quantile", type=float, default=0.975)
    p.add_argument("--line_abs_thresh", type=float, default=0.06)
    p.add_argument("--line_dilate_x", type=int, default=5)
    p.add_argument("--line_dilate_y", type=int, default=1)
    p.add_argument("--seed_dilate_x", type=int, default=18)
    p.add_argument("--seed_dilate_y", type=int, default=7)
    p.add_argument("--remove_small_components", type=int, default=8)
    p.add_argument("--min_final_pixels", type=int, default=12)
    p.add_argument("--skip_norm", action="store_true", default=True)
    p.add_argument("--norm_zero_mask", action="store_true")
    p.add_argument("--allow_expand_empty_seed", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    v37.seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Info] device={device}")
    print(f"[Info] split={args.split} | num_workers={args.num_workers} | on-the-fly LayerCAM enabled | no preview images")

    out_mask_dir = Path(args.save_dir) / f"{args.split}_pseudo_masks"
    out_mask_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.save_dir) / f"{args.split}_secondround_summary.csv"
    cam_save_dir = Path(args.save_dir) / f"{args.split}_layercam_npy"
    if args.save_cam_npy:
        cam_save_dir.mkdir(parents=True, exist_ok=True)

    layer_names, layer_weights = parse_layers_and_weights(args.target_layers, args.layer_weights)
    print(f"[Info] LayerCAM target_layers={layer_names}, layer_weights={layer_weights}")

    ds = v37.SecondRoundDataset(args)
    print(f"[Info] split={args.split}, n={len(ds)}")
    print(f"[Info] label_col={ds.label_col}, image_col={ds.image_col}, signal_col={ds.signal_col}, wfdb_col={ds.wfdb_col}, ecg_id_col={ds.ecg_id_col}, meta_wfdb_col={ds.meta_wfdb_col}")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=(device.type == "cuda"), drop_last=False)
    model = v37.load_model(args, device)

    rows = []
    n_saved, n_skip_norm, n_no_seed, n_too_small, n_cam_computed = 0, 0, 0, 0, 0
    use_amp = args.amp and device.type == "cuda"

    for batch in tqdm(loader, desc=f"Second-round {args.split}"):
        image = batch["image"].to(device, non_blocking=True)
        signal = batch["signal"].to(device, non_blocking=True).float()
        labels = batch["label"].cpu().numpy().astype(int)
        stems = list(batch["stem"])
        image_paths = list(batch["image_path"])

        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                out = v37.forward_model(model, image, signal)
                seg_logits = v37.extract_seg_logits(out)
                seg_prob_b = torch.sigmoid(seg_logits.float())
                if seg_prob_b.shape[-2:] != (args.img_h, args.img_w):
                    seg_prob_b = F.interpolate(seg_prob_b, size=(args.img_h, args.img_w), mode="bilinear", align_corners=False)
        seg_prob_np = seg_prob_b.squeeze(1).detach().cpu().numpy()

        for i, stem in enumerate(stems):
            label = int(labels[i])
            image_path = image_paths[i]

            if label == 0 and args.skip_norm and not args.norm_zero_mask:
                n_skip_norm += 1
                rows.append({"stem": stem, "label": label, "label_name": LABEL_NAMES_5[label], "saved": 0, "reason": "skip_norm"})
                continue

            seed_path = v37.find_existing_by_stem(args.first_seed_mask_dir, stem, exts=(".png", ".jpg", ".jpeg", ".bmp"))
            seed_mask = v37.load_png_mask(seed_path, (args.img_h, args.img_w))
            if seed_mask.sum() == 0:
                n_no_seed += 1

            image_i = image[i:i+1].detach().clone().requires_grad_(True)
            signal_i = signal[i:i+1].detach().clone()
            with torch.enable_grad():
                cam = compute_layercam_on_the_fly(
                    model=model,
                    image_b=image_i,
                    signal_b=signal_i,
                    label5=label,
                    layer_names=layer_names,
                    layer_weights=layer_weights,
                    img_h=args.img_h,
                    img_w=args.img_w,
                )
            n_cam_computed += 1
            if args.save_cam_npy:
                np.save(cam_save_dir / f"{stem}.npy", cam.astype(np.float32))

            line = v37.extract_line_support(
                image_path,
                (args.img_h, args.img_w),
                line_quantile=args.line_quantile,
                line_abs_thresh=args.line_abs_thresh,
                line_dilate_x=args.line_dilate_x,
                line_dilate_y=args.line_dilate_y,
            )

            if label == 0 and args.norm_zero_mask:
                final = np.zeros((args.img_h, args.img_w), dtype=bool)
                info = {"seed_pixels": int(seed_mask.sum()), "pred_high_pixels": 0, "cam_mid_pixels": 0, "line_pixels": int(line.sum()), "added_pixels": 0, "final_pixels": 0, "cam_thr_used": -1.0}
            else:
                final, info = v37.build_second_round_mask(seed_mask, seg_prob_np[i], cam, line, args)

            if final.sum() < args.min_final_pixels and label != 0:
                n_too_small += 1
                rows.append({
                    "stem": stem, "label": label, "label_name": LABEL_NAMES_5[label], "saved": 0, "reason": "too_small",
                    "seed_path": seed_path or "", "cam_source": "on_the_fly", **info
                })
                continue

            out_path = out_mask_dir / f"{stem}.png"
            v37.save_png_mask(final, str(out_path))
            n_saved += 1
            rows.append({
                "stem": stem, "label": label, "label_name": LABEL_NAMES_5[label], "saved": 1, "reason": "saved",
                "out_path": str(out_path), "seed_path": seed_path or "", "cam_source": "on_the_fly", **info
            })

        if device.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print("\n========== Second-round pseudo summary ==========")
    print(f"saved={n_saved} | skip_norm={n_skip_norm} | no_seed={n_no_seed} | cam_computed={n_cam_computed} | too_small={n_too_small}")
    print(f"[Saved masks] {out_mask_dir}")
    print(f"[Saved summary] {summary_path}")
    if args.save_cam_npy:
        print(f"[Saved on-the-fly CAM npy] {cam_save_dir}")
    print("[Note] No preview directory was generated.")


if __name__ == "__main__":
    main()
