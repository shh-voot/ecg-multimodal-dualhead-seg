import os
import math
import wfdb
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


class RandomApply:
    def __init__(self, transform, p: float):
        self.transform = transform
        self.p = p

    def __call__(self, x):
        if torch.rand(1).item() < self.p:
            return self.transform(x)
        return x


class AddGaussianNoise:
    def __init__(self, std=0.006):
        self.std = std

    def __call__(self, x):
        noise = torch.randn_like(x) * self.std
        return torch.clamp(x + noise, 0.0, 1.0)


class AddBaselineWander:
    def __init__(self, strength=0.03):
        self.strength = strength

    def __call__(self, x):
        _, h, _ = x.shape
        drift = torch.linspace(-1, 1, h, device=x.device) * self.strength
        drift = drift.view(1, h, 1).expand_as(x)
        return torch.clamp(x + drift, 0.0, 1.0)


class ECGMultiModalDualHeadSegDataset(Dataset):
    CLASS_MAP = {'NORM': 0, 'MI': 1, 'STTC': 2, 'CD': 3, 'HYP': 4}

    def __init__(self, index_csv: str, ptbxl_dir: str, split: str = 'train', img_h: int = 256, img_w: int = 192,
                 signal_length: int = 5000, random_erasing_p: float = 0.25, random_erasing_scale=(0.02, 0.08),
                 random_erasing_ratio=(0.3, 3.3), normalize_signal: bool = True, verbose: bool = True,
                 copy_cd_mult: float = 1.0, copy_hyp_mult: float = 1.0, pseudo_mask_dir: str = ''):
        assert split in ['train', 'val', 'test']
        self.ptbxl_dir = ptbxl_dir
        self.split = split
        self.img_h = img_h
        self.img_w = img_w
        self.signal_length = signal_length
        self.random_erasing_p = random_erasing_p
        self.random_erasing_scale = random_erasing_scale
        self.random_erasing_ratio = random_erasing_ratio
        self.normalize_signal = normalize_signal
        self.copy_cd_mult = float(copy_cd_mult)
        self.copy_hyp_mult = float(copy_hyp_mult)
        self.pseudo_mask_dir = pseudo_mask_dir.strip()

        df = pd.read_csv(index_csv)
        df = df[df['split'] == split].reset_index(drop=True)
        if 'image_exists' in df.columns:
            df = df[df['image_exists'] == 1].reset_index(drop=True)
        self.samples = df.to_dict('records')
        if split == 'train':
            self.samples = self._apply_light_copy(self.samples)

        self.transform = self._build_transform()
        self.class_counts_5 = self._count_labels_5(self.samples)
        self.binary_counts = self._count_binary(self.samples)
        self.subclass_counts_4 = self._count_subclass(self.samples)
        if verbose:
            print(f'[Dataset] {split}: {len(self.samples)} samples loaded.')
            print(f'[Dataset] 5-class counts: {self.class_counts_5}')
            print(f'[Dataset] binary counts [NORM,ABN]: {self.binary_counts}')
            print(f'[Dataset] subclass counts [MI,STTC,CD,HYP]: {self.subclass_counts_4}')
            print(f'[Dataset] pseudo_mask_dir: {self.pseudo_mask_dir if self.pseudo_mask_dir else "<none>"}')

    def _replicate_rows(self, rows, mult: float):
        if mult <= 1.0 or len(rows) == 0:
            return list(rows)
        int_part = int(math.floor(mult))
        frac_part = mult - int_part
        out = []
        for _ in range(int_part):
            out.extend(rows)
        extra = int(round(len(rows) * frac_part))
        if extra > 0:
            idx = np.random.choice(len(rows), size=extra, replace=True)
            out.extend([rows[i] for i in idx])
        return out

    def _apply_light_copy(self, samples):
        by_class = {i: [] for i in range(5)}
        for row in samples:
            by_class[int(row['label'])].append(row)
        new_samples = []
        for cls_id in range(5):
            rows = by_class[cls_id]
            if cls_id == 3:
                rows = self._replicate_rows(rows, self.copy_cd_mult)
            elif cls_id == 4:
                rows = self._replicate_rows(rows, self.copy_hyp_mult)
            new_samples.extend(rows)
        np.random.shuffle(new_samples)
        return new_samples

    def _count_labels_5(self, samples):
        counts = [0] * 5
        for row in samples:
            counts[int(row['label'])] += 1
        return counts

    def _count_binary(self, samples):
        counts = [0, 0]
        for row in samples:
            y = int(row['label'])
            counts[0 if y == 0 else 1] += 1
        return counts

    def _count_subclass(self, samples):
        counts = [0] * 4
        for row in samples:
            y = int(row['label'])
            if y > 0:
                counts[y - 1] += 1
        return counts

    def get_class_counts_5(self):
        return self.class_counts_5

    def get_binary_counts(self):
        return self.binary_counts

    def get_subclass_counts(self):
        return self.subclass_counts_4

    def _build_transform(self):
        if self.split == 'train':
            return transforms.Compose([
                transforms.Resize((self.img_h, self.img_w)),
                transforms.RandomAffine(degrees=2, translate=(0.02, 0.02)),
                transforms.ToTensor(),
                RandomApply(AddGaussianNoise(std=0.006), p=0.2),
                RandomApply(AddBaselineWander(strength=0.03), p=0.3),
                transforms.RandomErasing(p=self.random_erasing_p, scale=self.random_erasing_scale,
                                         ratio=self.random_erasing_ratio, value='random', inplace=False),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        return transforms.Compose([
            transforms.Resize((self.img_h, self.img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _fix_signal_length(self, signal: np.ndarray) -> np.ndarray:
        length = signal.shape[1]
        if length > self.signal_length:
            signal = signal[:, :self.signal_length]
        elif length < self.signal_length:
            pad = np.zeros((signal.shape[0], self.signal_length - length), dtype=signal.dtype)
            signal = np.concatenate([signal, pad], axis=1)
        return signal

    def _load_signal(self, filename_signal: str) -> np.ndarray:
        full_record_path = os.path.join(self.ptbxl_dir, filename_signal)
        signal, _ = wfdb.rdsamp(full_record_path)
        signal = signal.T.astype(np.float32)
        if self.normalize_signal:
            mean = signal.mean(axis=1, keepdims=True)
            std = signal.std(axis=1, keepdims=True) + 1e-6
            signal = (signal - mean) / std
        return self._fix_signal_length(signal)

    def _resolve_mask_path(self, row):
        if not self.pseudo_mask_dir:
            return ''
        if 'mask_path' in row and isinstance(row['mask_path'], str) and row['mask_path']:
            if os.path.exists(row['mask_path']):
                return row['mask_path']
        image_path = row['image_path']
        stem = os.path.splitext(os.path.basename(image_path))[0]
        for ext in ['.png', '.jpg', '.jpeg', '.npy']:
            cand = os.path.join(self.pseudo_mask_dir, stem + ext)
            if os.path.exists(cand):
                return cand
        return ''

    def _load_mask(self, row):
        mask_path = self._resolve_mask_path(row)
        if not mask_path:
            return torch.zeros(1, self.img_h, self.img_w, dtype=torch.float32), torch.tensor(0, dtype=torch.float32)
        if mask_path.endswith('.npy'):
            arr = np.load(mask_path).astype(np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            arr = np.clip(arr, 0.0, 1.0)
            mask = torch.from_numpy(arr).unsqueeze(0)
        else:
            mask = Image.open(mask_path).convert('L')
            mask = transforms.Resize((self.img_h, self.img_w))(mask)
            mask = transforms.ToTensor()(mask)
            mask = (mask > 0.5).float()
        return mask, torch.tensor(1, dtype=torch.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        image = self.transform(Image.open(row['image_path']).convert('RGB'))
        signal = torch.tensor(self._load_signal(row['filename_signal']), dtype=torch.float32)
        label5 = int(row['label'])
        binary_label = 0 if label5 == 0 else 1
        subclass_label = -1 if label5 == 0 else (label5 - 1)
        mask, has_mask = self._load_mask(row)
        return image, signal, torch.tensor(binary_label, dtype=torch.long), torch.tensor(subclass_label, dtype=torch.long), torch.tensor(label5, dtype=torch.long), mask, has_mask
