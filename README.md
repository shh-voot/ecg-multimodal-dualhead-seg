# Multimodal ECG Classification & Weakly-Supervised Dual-Head Segmentation

A PyTorch deep learning framework for **multimodal electrocardiogram (ECG) classification and weakly-supervised segmentation**, combining **2D/1D multimodal alignment**, **AFF (Attentional Feature Fusion)**, **LayerCAM pseudo-mask generation**, and a **CAM-aligned U-Net dual-head decoder**.

## Key Features
- **Multimodal Dual-Head Architecture** (`model_resnet50_cam_unet_multimodal_dualhead_seg_v35_cam_aligned_decoder.py`):
  - Jointly models 2D ECG visual representations (`ResNet50` + U-Net decoder) and 1D temporal ECG signals with multimodal feature alignment and attentional feature fusion (AFF).
  - Dual-head design for simultaneous multi-class ECG classification and CAM-aligned weakly-supervised segmentation.
- **Multi-Stage Pseudo-Mask Generation**:
  - `generate_layercam_3level_line_seed_support_pseudo_masks_v36_tqdm_workers2.py`: Generates 3-level LayerCAM line-seed support pseudo-masks.
  - `generate_secondround_onfly_layercam_seed_segcam_pseudo_masks_v38_workers3.py`: Second-round on-the-fly LayerCAM + SegCAM pseudo-mask refinement.
- **Staged Training Pipeline**:
  - `dataset_ecg_multimodal_dualhead_seg.py`: Multimodal ECG dataset loader with paired pseudo-mask support.
  - `train_multimodal_dualhead_seg_v31_from_v3.py` & `train_stage_3_multimodal_dualhead_seg_pseudo_v35_cam_aligned_decoder.py`: Multi-stage training scripts with classification and weakly-supervised segmentation objectives.

## Repository Structure
```text
├── dataset_ecg_multimodal_dualhead_seg.py
├── model_resnet50_cam_unet_multimodal_dualhead_seg_v35_cam_aligned_decoder.py
├── generate_layercam_3level_line_seed_support_pseudo_masks_v36_tqdm_workers2.py
├── generate_secondround_onfly_layercam_seed_segcam_pseudo_masks_v38_workers3.py
├── train_multimodal_dualhead_seg_v31_from_v3.py
└── train_stage_3_multimodal_dualhead_seg_pseudo_v35_cam_aligned_decoder.py
```

## Notes
- Model checkpoints (`.pth`) and raw ECG datasets (`.npy`) are excluded from this repository.
- Requires Python 3.9+ and PyTorch (with CUDA recommended).
