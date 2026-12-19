import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import argparse
import csv
import gc
from pathlib import Path
from typing import List, Tuple
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat


import numpy as np
from PIL import Image
import torch
from scipy import ndimage as ndi
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset

# 复用你 v35 脚本里已经验证过的模型加载、LayerCAM、ECG 提线和形态学工具
import generate_layercam_core_connected_support_pseudo_masks_v35 as base
from dataset_ecg_multimodal_dualhead_seg import ECGMultiModalDualHeadSegDataset

LABEL_NAMES_5 = ['NORM', 'MI', 'STTC', 'CD', 'HYP']


def parse_args():
    p = argparse.ArgumentParser(
        description='3-level LayerCAM pseudo masks: top+second heat use line-only seeds; third heat uses connected support/grow/fallback.'
    )
    p.add_argument('--index_csv', type=str, required=True)
    p.add_argument('--ptbxl_dir', type=str, required=True)
    p.add_argument('--split', type=str, default='train', choices=['train', 'val', 'test'])
    p.add_argument('--save_dir', type=str, required=True)
    p.add_argument('--img_h', type=int, default=256)
    p.add_argument('--img_w', type=int, default=192)
    p.add_argument('--signal_length', type=int, default=5000)
    p.add_argument('--max_samples', type=int, default=-1)
    p.add_argument('--num_workers', type=int, default=2, help='Parallel workers. In cam_npy mode this uses multiprocessing; in checkpoint mode it preloads data with DataLoader.')
    p.add_argument('--skip_if_exists', action='store_true')

    p.add_argument('--cam_npy_dir', type=str, default='')
    p.add_argument('--checkpoint', type=str, default='')
    p.add_argument('--cam_mid_channels', type=int, default=512)
    p.add_argument('--cam_dropout_p', type=float, default=0.35)
    p.add_argument('--aux_dropout_p', type=float, default=0.45)
    p.add_argument('--dropout_1d', type=float, default=0.1)
    p.add_argument('--disable_aniso_sa', action='store_true')
    p.add_argument('--disable_bilstm', action='store_true')
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--target_layers', type=str, default='encoder4,encoder3,encoder2')
    p.add_argument('--layer_weights', type=str, default='0.5,0.3,0.2')
    p.add_argument('--empty_cache_every', type=int, default=1)
    p.add_argument('--print_mem_every', type=int, default=100)

    # 三档热区阈值：top/second 只取线，third 作为扩展支持区域
    p.add_argument('--cam_sigma', type=float, default=1.0)
    p.add_argument('--cam_top_thresh', type=float, default=0.62)
    p.add_argument('--cam_top_quantile', type=float, default=0.90)
    p.add_argument('--cam_second_thresh', type=float, default=0.48)
    p.add_argument('--cam_second_quantile', type=float, default=0.80)
    p.add_argument('--cam_third_thresh', type=float, default=0.28)
    p.add_argument('--cam_third_quantile', type=float, default=0.62)

    # ECG 条带与黑色波形线提取参数，沿用 v35 默认思路
    p.add_argument('--band_row_quantile', type=float, default=0.72)
    p.add_argument('--band_sigma', type=float, default=2.0)
    p.add_argument('--band_min_strength', type=float, default=0.04)
    p.add_argument('--band_dilate', type=int, default=10)

    p.add_argument('--line_kernel', type=int, default=9)
    p.add_argument('--line_quantile', type=float, default=0.975)
    p.add_argument('--line_abs_thresh', type=float, default=0.06)
    p.add_argument('--line_smooth_sigma', type=float, default=0.6)
    p.add_argument('--line_component_min_area', type=int, default=4)
    p.add_argument('--line_score_floor', type=float, default=0.25)
    p.add_argument('--line_soft_power', type=float, default=0.8)
    p.add_argument('--line_dilate_y', type=int, default=1)
    p.add_argument('--line_dilate_x', type=int, default=5)

    p.add_argument('--support_dilate_y', type=int, default=1)
    p.add_argument('--support_dilate_x', type=int, default=12)
    p.add_argument('--support_min_pixels', type=int, default=20)
    p.add_argument('--grow_on_band_if_line_sparse', action='store_true')

    p.add_argument('--bridge_close', type=int, default=1)
    p.add_argument('--keep_seeded_only', action='store_true', help='Only keep components connected to top/second seed.')

    p.add_argument('--max_thickness', type=int, default=6)
    p.add_argument('--max_component_height', type=int, default=20)
    p.add_argument('--remove_dense_horizontal_blobs', action='store_true')
    p.add_argument('--remove_small_round_blobs', action='store_true')
    p.add_argument('--blob_min_keep_area', type=int, default=12)
    p.add_argument('--blob_min_width_keep', type=int, default=12)
    p.add_argument('--blob_max_height', type=int, default=6)
    p.add_argument('--blob_max_width', type=int, default=10)
    p.add_argument('--blob_min_aspect_keep', type=float, default=2.5)
    p.add_argument('--blob_max_fill_ratio', type=float, default=0.55)

    # fallback 只在第三档热区内做，不直接把整块 CAM 当 mask
    p.add_argument('--fallback_seed_component', action='store_true')
    p.add_argument('--fallback_expand_from_seed', action='store_true')
    p.add_argument('--fallback_topscore', action='store_true')
    p.add_argument('--fallback_to_third_if_empty', action='store_true')

    p.add_argument('--min_seed_pixels', type=int, default=6)
    p.add_argument('--min_area', type=int, default=8)
    p.add_argument('--keep_topk', type=int, default=14)
    p.add_argument('--min_final_pixels', type=int, default=12)
    p.add_argument('--fill_holes', action='store_true')
    p.add_argument('--norm_zero_mask', action='store_true')

    p.add_argument('--save_preview', action='store_true')
    p.add_argument('--save_mask_npy', action='store_true')
    return p.parse_args()


def parse_layers_and_weights(args) -> Tuple[List[str], List[float]]:
    layers = [x.strip() for x in args.target_layers.split(',') if x.strip()]
    weights = [float(x.strip()) for x in args.layer_weights.split(',') if x.strip()]
    if len(layers) != len(weights):
        raise ValueError('target_layers and layer_weights length mismatch')
    s = sum(weights)
    if s <= 0:
        raise ValueError('layer_weights sum must be > 0')
    return layers, [w / s for w in weights]


def build_three_level_cam_regions(cam_norm: np.ndarray, line_score: np.ndarray, band_mask: np.ndarray, args):
    cam = base.normalize_np(cam_norm)
    if args.cam_sigma > 0:
        cam = ndi.gaussian_filter(cam, sigma=args.cam_sigma)
        cam = base.normalize_np(cam)

    vals = cam[band_mask > 0]
    if vals.size == 0:
        z = np.zeros_like(cam, dtype=np.uint8)
        return z, z, z, cam, 0.0, 0.0, 0.0

    top_thr = max(float(args.cam_top_thresh), float(np.quantile(vals, args.cam_top_quantile)))
    second_thr = max(float(args.cam_second_thresh), float(np.quantile(vals, args.cam_second_quantile)))
    third_thr = max(float(args.cam_third_thresh), float(np.quantile(vals, args.cam_third_quantile)))

    # 保证阈值层级：top >= second >= third
    second_thr = min(second_thr, top_thr)
    third_thr = min(third_thr, second_thr)

    cam_top = ((cam >= top_thr) & (band_mask > 0)).astype(np.uint8)
    cam_second = ((cam >= second_thr) & (cam < top_thr) & (band_mask > 0)).astype(np.uint8)

    line_weight = np.clip(line_score, 0.0, 1.0) ** args.line_soft_power
    cam_third = ((cam >= third_thr) & (band_mask > 0) & (line_weight >= args.line_score_floor)).astype(np.uint8)
    return cam_top, cam_second, cam_third, cam, top_thr, second_thr, third_thr


def cam_to_three_level_mask(cam_norm: np.ndarray, rgb: np.ndarray, label5: int, args):
    h, w = cam_norm.shape
    meta = {
        'top_thr': 0.0, 'second_thr': 0.0, 'third_thr': 0.0,
        'band_pixels': 0, 'line_pixels': 0, 'support_pixels': 0,
        'top_pixels': 0, 'second_pixels': 0, 'seed_pixels': 0,
        'third_support_pixels': 0, 'mask_pixels': 0, 'used_fallback': 0,
    }

    if label5 == 0:
        return np.zeros((h, w), dtype=np.uint8), meta, {}

    hard_line, line_support, band_mask, blackhat, skeleton = base.extract_waveform_line_mask(rgb, args)
    meta['band_pixels'] = int(band_mask.sum())
    meta['line_pixels'] = int(hard_line.sum())
    meta['support_pixels'] = int(line_support.sum())

    cam_top, cam_second, cam_third, cam_smooth, top_thr, second_thr, third_thr = build_three_level_cam_regions(
        cam_norm, blackhat, band_mask, args
    )
    meta['top_thr'] = top_thr
    meta['second_thr'] = second_thr
    meta['third_thr'] = third_thr

    # 最高/次高置信区域：只保留热区内 ECG 黑色波形线，不做扩展
    top_line = ((hard_line > 0) & (cam_top > 0)).astype(np.uint8)
    second_line = ((hard_line > 0) & (cam_second > 0)).astype(np.uint8)
    seed = ((top_line > 0) | (second_line > 0)).astype(np.uint8)

    # 第三档热区：只作为 support/grow/fallback 的可扩展范围
    third_support = ((line_support > 0) & (cam_third > 0)).astype(np.uint8)

    meta['top_pixels'] = int(top_line.sum())
    meta['second_pixels'] = int(second_line.sum())
    meta['seed_pixels'] = int(seed.sum())
    meta['third_support_pixels'] = int(third_support.sum())

    final_mask = np.zeros((h, w), dtype=np.uint8)

    if seed.sum() >= args.min_seed_pixels:
        connected_support = base.grow_from_seed_on_support(seed, third_support)
        final_mask = ((seed > 0) | (connected_support > 0)).astype(np.uint8)

    if final_mask.sum() < args.support_min_pixels and args.grow_on_band_if_line_sparse and seed.sum() > 0:
        band_support = ((cam_third > 0) & (band_mask > 0)).astype(np.uint8)
        band_connected = base.grow_from_seed_on_support(seed, band_support)
        final_mask = ((final_mask > 0) | (seed > 0) | (band_connected > 0)).astype(np.uint8)

    if final_mask.sum() < args.min_final_pixels and args.fallback_seed_component and seed.sum() > 0:
        final_mask = ((seed > 0) | (base.grow_from_seed_on_support(seed, hard_line if hard_line.sum() > 0 else line_support) > 0)).astype(np.uint8)
        meta['used_fallback'] = 1

    if final_mask.sum() < args.min_final_pixels and args.fallback_expand_from_seed and seed.sum() > 0:
        expanded_seed = base.expand_mask(seed, 0, args.support_dilate_x)
        final_mask = ((seed > 0) | ((expanded_seed > 0) & (line_support > 0))).astype(np.uint8)
        meta['used_fallback'] = 1

    if final_mask.sum() < args.min_final_pixels and args.fallback_topscore:
        masked_score = cam_smooth * np.clip(blackhat, 0.0, 1.0) * third_support.astype(np.float32)
        flat = masked_score.reshape(-1)
        if float(flat.max()) > 0:
            k = max(args.min_final_pixels, 8)
            idx = np.argpartition(flat, -k)[-k:]
            tmp = np.zeros_like(flat, dtype=np.uint8)
            tmp[idx] = 1
            extra = ((tmp.reshape(h, w) > 0) & (line_support > 0)).astype(np.uint8)
            final_mask = ((seed > 0) | (extra > 0)).astype(np.uint8)
            meta['used_fallback'] = 1

    if final_mask.sum() < args.min_final_pixels and args.fallback_to_third_if_empty:
        final_mask = ((seed > 0) | ((cam_third > 0) & (line_support > 0))).astype(np.uint8)
        meta['used_fallback'] = 1

    if args.keep_seeded_only and seed.sum() > 0:
        final_mask = ((seed > 0) | (base.grow_from_seed_on_support(seed, final_mask) > 0)).astype(np.uint8)

    if args.bridge_close > 0:
        k = args.bridge_close * 2 + 1
        final_mask = ndi.binary_closing(final_mask > 0, structure=np.ones((3, k), dtype=bool)).astype(np.uint8)

    final_mask = ((final_mask > 0) & (line_support > 0)).astype(np.uint8)
    final_mask = base.thin_by_distance(final_mask, skeleton if skeleton.sum() > 0 else hard_line, args.max_thickness)
    final_mask = base.component_height_filter(final_mask, args.max_component_height)

    if args.remove_dense_horizontal_blobs:
        final_mask = base.remove_dense_horizontal_blobs(final_mask)

    if args.remove_small_round_blobs:
        final_mask = base.remove_small_round_blobs(
            final_mask,
            min_keep_area=args.blob_min_keep_area,
            min_width_keep=args.blob_min_width_keep,
            max_blob_height=args.blob_max_height,
            max_blob_width=args.blob_max_width,
            min_aspect_keep=args.blob_min_aspect_keep,
            max_fill_ratio_blob=args.blob_max_fill_ratio,
        )

    if args.fill_holes:
        final_mask = ndi.binary_fill_holes(final_mask)

    final_mask = base.keep_topk_components(final_mask.astype(np.uint8), min_area=args.min_area, keep_topk=args.keep_topk)
    final_mask = ((final_mask > 0) & (line_support > 0)).astype(np.uint8)
    meta['mask_pixels'] = int(final_mask.sum())

    debug = {
        'cam_smooth': cam_smooth, 'blackhat': blackhat,
        'hard_line': hard_line, 'line_support': line_support,
        'cam_top': cam_top, 'cam_second': cam_second, 'cam_third': cam_third,
        'top_line': top_line, 'second_line': second_line,
        'seed': seed, 'third_support': third_support,
        'skeleton': skeleton, 'band_mask': band_mask,
    }
    return final_mask.astype(np.uint8), meta, debug



SUMMARY_HEADER = [
    'idx', 'stem', 'label5', 'label_name', 'cam_source',
    'top_thr', 'second_thr', 'third_thr',
    'band_pixels', 'line_pixels', 'support_pixels',
    'top_pixels', 'second_pixels', 'seed_pixels', 'third_support_pixels',
    'mask_pixels', 'used_fallback', 'saved_mask'
]


def _empty_summary_row(idx, stem, label5, label_name, cam_source, saved_mask=''):
    return [idx, stem, label5, label_name, cam_source, '', '', '', '', '', '', '', '', '', '', '', '', saved_mask]


def process_one_from_npy(idx, row, args, cam_npy_dir_str, mask_dir_str, preview_dir_str, npy_dir_str):
    """Worker used only when CAM .npy files already exist.

    It avoids ECG signal loading, so it is usually much faster than using Dataset.__getitem__
    for pseudo-mask generation.
    """
    cam_npy_dir = Path(cam_npy_dir_str)
    mask_dir = Path(mask_dir_str)
    preview_dir = Path(preview_dir_str) if preview_dir_str else None
    npy_dir = Path(npy_dir_str) if npy_dir_str else None

    image_path = row['image_path']
    stem = Path(image_path).stem
    label5 = int(row['label'])
    label_name = LABEL_NAMES_5[label5]
    save_path = mask_dir / f'{stem}.png'

    if args.skip_if_exists and save_path.exists():
        return [idx, stem, label5, label_name, 'skip_exists', '', '', '', '', '', '', '', '', '', '', '', '', str(save_path)]

    npy_path = cam_npy_dir / f'{stem}.npy'
    if not npy_path.exists():
        return _empty_summary_row(idx, stem, label5, label_name, 'missing')

    cam = np.load(npy_path).astype(np.float32)
    cam_source = 'npy'

    if label5 == 0 and not args.norm_zero_mask:
        return [idx, stem, label5, label_name, cam_source, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, '']

    rgb = base.load_raw_rgb(image_path, (args.img_h, args.img_w))
    mask01, meta, debug = cam_to_three_level_mask(cam, rgb, label5, args)
    base.save_png_mask(mask01, save_path)

    if args.save_mask_npy and npy_dir is not None:
        np.save(npy_dir / f'{stem}.npy', mask01.astype(np.uint8))

    if args.save_preview and debug and preview_dir is not None:
        Image.fromarray((base.normalize_np(cam) * 255.0).astype(np.uint8)).save(preview_dir / f'{idx:05d}_{stem}_cam_gray.png')
        for k in ['cam_smooth', 'blackhat']:
            arr = debug[k]
            Image.fromarray((base.normalize_np(arr) * 255.0).astype(np.uint8)).save(preview_dir / f'{idx:05d}_{stem}_{k}.png')
        for k in ['hard_line', 'line_support', 'cam_top', 'cam_second', 'cam_third', 'top_line', 'second_line', 'seed', 'third_support', 'skeleton', 'band_mask']:
            arr = debug[k]
            Image.fromarray((arr.astype(np.uint8) * 255)).save(preview_dir / f'{idx:05d}_{stem}_{k}.png')
        overlay = base.overlay_mask_on_image(rgb, mask01, color=(255, 0, 0), alpha=0.40)
        Image.fromarray(overlay).save(preview_dir / f'{idx:05d}_{stem}_mask_overlay.png')

    return [
        idx, stem, label5, label_name, cam_source,
        f"{meta['top_thr']:.6f}", f"{meta['second_thr']:.6f}", f"{meta['third_thr']:.6f}",
        meta['band_pixels'], meta['line_pixels'], meta['support_pixels'],
        meta['top_pixels'], meta['second_pixels'], meta['seed_pixels'], meta['third_support_pixels'],
        meta['mask_pixels'], meta['used_fallback'], str(save_path)
    ]


def process_one_with_model(idx, batch, row, args, device, model, layer_names, layer_weights, cam_npy_dir, mask_dir, preview_dir, npy_dir):
    image_t, signal_t, binary_y, subclass_y, label5_y, mask, has_mask = batch
    image_path = row['image_path']
    stem = Path(image_path).stem
    label5 = int(label5_y.item())
    label_name = LABEL_NAMES_5[label5]
    save_path = mask_dir / f'{stem}.png'

    if args.skip_if_exists and save_path.exists():
        return [idx, stem, label5, label_name, 'skip_exists', '', '', '', '', '', '', '', '', '', '', '', '', str(save_path)]

    rgb = base.load_raw_rgb(image_path, (args.img_h, args.img_w))
    cam = None
    cam_source = 'none'

    if cam_npy_dir is not None:
        npy_path = cam_npy_dir / f'{stem}.npy'
        if npy_path.exists():
            cam = np.load(npy_path).astype(np.float32)
            cam_source = 'npy'

    if cam is None:
        if model is None:
            return _empty_summary_row(idx, stem, label5, label_name, 'missing')
        image_b = image_t.to(device, non_blocking=True)
        signal_b = signal_t.to(device, non_blocking=True)
        with torch.enable_grad():
            cam = base.compute_layercam(
                model=model,
                image_b=image_b,
                signal_b=signal_b,
                label5=label5,
                layer_names=layer_names,
                layer_weights=layer_weights,
                img_h=args.img_h,
                img_w=args.img_w,
            )
        cam_source = 'on_the_fly'
        del image_b, signal_b

    if label5 == 0 and not args.norm_zero_mask:
        return [idx, stem, label5, label_name, cam_source, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, '']

    mask01, meta, debug = cam_to_three_level_mask(cam, rgb, label5, args)
    base.save_png_mask(mask01, save_path)

    if args.save_mask_npy:
        np.save(npy_dir / f'{stem}.npy', mask01.astype(np.uint8))

    if args.save_preview and debug:
        Image.fromarray((base.normalize_np(cam) * 255.0).astype(np.uint8)).save(preview_dir / f'{idx:05d}_{stem}_cam_gray.png')
        for k in ['cam_smooth', 'blackhat']:
            arr = debug[k]
            Image.fromarray((base.normalize_np(arr) * 255.0).astype(np.uint8)).save(preview_dir / f'{idx:05d}_{stem}_{k}.png')
        for k in ['hard_line', 'line_support', 'cam_top', 'cam_second', 'cam_third', 'top_line', 'second_line', 'seed', 'third_support', 'skeleton', 'band_mask']:
            arr = debug[k]
            Image.fromarray((arr.astype(np.uint8) * 255)).save(preview_dir / f'{idx:05d}_{stem}_{k}.png')
        overlay = base.overlay_mask_on_image(rgb, mask01, color=(255, 0, 0), alpha=0.40)
        Image.fromarray(overlay).save(preview_dir / f'{idx:05d}_{stem}_mask_overlay.png')
        del overlay

    if (idx + 1) % max(1, args.print_mem_every) == 0:
        base.maybe_print_mem(device, idx, args.print_mem_every)

    del rgb, cam, mask01
    gc.collect()
    if device.type == 'cuda' and args.empty_cache_every > 0 and ((idx + 1) % args.empty_cache_every == 0):
        torch.cuda.empty_cache()

    return [
        idx, stem, label5, label_name, cam_source,
        f"{meta['top_thr']:.6f}", f"{meta['second_thr']:.6f}", f"{meta['third_thr']:.6f}",
        meta['band_pixels'], meta['line_pixels'], meta['support_pixels'],
        meta['top_pixels'], meta['second_pixels'], meta['seed_pixels'], meta['third_support_pixels'],
        meta['mask_pixels'], meta['used_fallback'], str(save_path)
    ]


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    layer_names, layer_weights = parse_layers_and_weights(args)

    cam_npy_dir = Path(args.cam_npy_dir) if args.cam_npy_dir else None
    save_root = Path(args.save_dir)
    mask_dir = save_root / f'{args.split}_pseudo_masks'
    preview_dir = save_root / f'{args.split}_previews'
    npy_dir = save_root / f'{args.split}_mask_npy'
    base.ensure_dir(mask_dir)
    if args.save_preview:
        base.ensure_dir(preview_dir)
    if args.save_mask_npy:
        base.ensure_dir(npy_dir)

    dataset = ECGMultiModalDualHeadSegDataset(
        index_csv=args.index_csv,
        ptbxl_dir=args.ptbxl_dir,
        split=args.split,
        img_h=args.img_h,
        img_w=args.img_w,
        signal_length=args.signal_length,
        verbose=True,
        copy_cd_mult=1.0,
        copy_hyp_mult=1.0,
        pseudo_mask_dir='',
    )

    model = None
    if args.checkpoint:
        model = base.load_or_build_model(args, device)
    elif cam_npy_dir is None:
        raise ValueError('Either --cam_npy_dir or --checkpoint must be provided.')

    n = len(dataset) if args.max_samples < 0 else min(len(dataset), args.max_samples)
    summary_csv = save_root / f'{args.split}_pseudo_mask_summary.csv'

    use_parallel_npy = (model is None) and (cam_npy_dir is not None) and (args.num_workers > 0)
    if use_parallel_npy:
        print(f'[FastMode] Using CAM npy only. Parallel pseudo-mask generation with num_workers={args.num_workers}.')
    elif model is not None:
        print(f'[ModelMode] On-the-fly CAM enabled. DataLoader num_workers={args.num_workers}; CUDA LayerCAM itself remains serial.')
    else:
        print('[SerialMode] num_workers=0.')

    with open(summary_csv, 'w', newline='', encoding='utf-8') as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(SUMMARY_HEADER)

        if use_parallel_npy:
            rows = dataset.samples[:n]
            with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
                iterator = ex.map(
                    process_one_from_npy,
                    range(n),
                    rows,
                    repeat(args),
                    repeat(str(cam_npy_dir)),
                    repeat(str(mask_dir)),
                    repeat(str(preview_dir) if args.save_preview else ''),
                    repeat(str(npy_dir) if args.save_mask_npy else ''),
                    chunksize=8,
                )
                for summary_row in tqdm(iterator, total=n, desc=f'Generate {args.split} pseudo masks', ncols=100):
                    writer.writerow(summary_row)
        else:
            if model is not None:
                subset = Subset(dataset, range(n))
                loader = DataLoader(
                    subset,
                    batch_size=1,
                    shuffle=False,
                    num_workers=max(0, args.num_workers),
                    pin_memory=(device.type == 'cuda'),
                )
                iterator = enumerate(loader)
            else:
                iterator = ((idx, dataset[idx]) for idx in range(n))

            for idx, batch in tqdm(iterator, total=n, desc=f'Generate {args.split} pseudo masks', ncols=100):
                row = dataset.samples[idx]
                summary_row = process_one_with_model(
                    idx, batch, row, args, device, model, layer_names, layer_weights,
                    cam_npy_dir, mask_dir, preview_dir, npy_dir
                )
                writer.writerow(summary_row)

    print(f'Pseudo masks saved to: {mask_dir}')
    print(f'Summary csv saved to: {summary_csv}')
    if args.save_preview:
        print(f'Preview files saved to: {preview_dir}')
    if args.save_mask_npy:
        print(f'Mask npy saved to: {npy_dir}')


if __name__ == '__main__':
    main()
