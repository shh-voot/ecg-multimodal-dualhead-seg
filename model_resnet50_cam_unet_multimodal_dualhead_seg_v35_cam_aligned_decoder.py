
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class ResidualECA(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1)//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        y = self.sigmoid(y).transpose(-1, -2).unsqueeze(-1)
        return x + x * y.expand_as(x)

class AnisoBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch_h = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1,7), padding=(0,3), groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
        self.branch_v = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(7,1), padding=(3,0), groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(channels*2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
    def forward(self, x):
        return self.fuse(torch.cat([self.branch_h(x), self.branch_v(x)], dim=1))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1)//2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * attn

class SE1D(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, channels), nn.Sigmoid())
    def forward(self, x):
        w = x.mean(dim=-1)
        w = self.fc(w).unsqueeze(-1)
        return x * w

class TemporalBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.dw = nn.Conv1d(channels, channels, kernel_size=5, padding=2*dilation, dilation=dilation, groups=channels, bias=False)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        out = self.act(self.bn(self.pw(self.dw(x))))
        return out + x

class ECG1DEncoderLiteV3(nn.Module):
    def __init__(self, in_ch=12, dropout_p=0.1, use_bilstm=True):
        super().__init__()
        self.use_bilstm = use_bilstm
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 64, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
        )
        self.ms1 = nn.Sequential(nn.Conv1d(128, 128, 3, padding=1, bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True))
        self.ms2 = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2, bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True))
        self.ms3 = nn.Sequential(nn.Conv1d(128, 128, 7, padding=3, bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True))
        self.ms_fuse = nn.Sequential(nn.Conv1d(384, 256, 1, bias=False), nn.BatchNorm1d(256), nn.ReLU(inplace=True))
        self.temporal = nn.Sequential(TemporalBlock(256, 1), TemporalBlock(256, 2), TemporalBlock(256, 4))
        self.se = SE1D(256)
        self.bilstm = nn.LSTM(256, 128, num_layers=1, batch_first=True, bidirectional=True) if use_bilstm else None
        self.out_proj = nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Dropout(dropout_p))
    def forward(self, x):
        x = self.stem(x)
        x = self.ms_fuse(torch.cat([self.ms1(x), self.ms2(x), self.ms3(x)], dim=1))
        x = self.se(self.temporal(x))
        if self.use_bilstm:
            seq = x.transpose(1, 2)
            seq, _ = self.bilstm(seq)
            x = seq.transpose(1, 2)
        avg_feat = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        max_feat = F.adaptive_max_pool1d(x, 1).squeeze(-1)
        return self.out_proj(torch.cat([avg_feat, max_feat], dim=1))

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)

class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))

class ResNet50_CAM_UNet_MultiModal_DualHead_Seg_V35_CAMAlignedDecoder(nn.Module):
    def __init__(self, pretrained=False, cam_mid_channels=512, cam_dropout_p=0.35, aux_dropout_p=0.45, dropout_1d=0.1, use_aniso_sa=True, use_bilstm=True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.initial = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.encoder1 = backbone.layer1
        self.encoder2 = backbone.layer2
        self.encoder3 = backbone.layer3
        self.encoder4 = backbone.layer4
        self.eca = ResidualECA(2048)
        self.aniso = AnisoBlock(2048) if use_aniso_sa else nn.Identity()
        self.spatial_attn = SpatialAttention() if use_aniso_sa else nn.Identity()
        self.encoder1d = ECG1DEncoderLiteV3(in_ch=12, dropout_p=dropout_1d, use_bilstm=use_bilstm)
        self.cam_head = nn.Sequential(nn.Conv2d(2048, cam_mid_channels, 1, bias=False), nn.BatchNorm2d(cam_mid_channels), nn.ReLU(inplace=True), nn.Dropout2d(cam_dropout_p))
        self.pool2d = nn.AdaptiveAvgPool2d(1)
        self.aux_head_2d = nn.Sequential(nn.Linear(cam_mid_channels, 256), nn.ReLU(inplace=True), nn.Dropout(aux_dropout_p))
        self.fusion = nn.Sequential(nn.Linear(cam_mid_channels + 512, 512), nn.ReLU(inplace=True), nn.Dropout(aux_dropout_p))
        self.binary_head_main = nn.Linear(512, 2)
        self.binary_head_aux = nn.Linear(256, 2)
        self.subclass_head_main = nn.Linear(512, 4)
        self.subclass_head_aux = nn.Linear(256, 4)
        self.reduce4 = nn.Conv2d(2048, 512, 1, bias=False)
        self.reduce3 = nn.Conv2d(1024, 256, 1, bias=False)
        self.reduce2 = nn.Conv2d(512, 128, 1, bias=False)
        self.reduce1 = nn.Conv2d(256, 64, 1, bias=False)
        # Decoder stages:
        # d4: from encoder4/x4
        # d3: from encoder4 + encoder3
        # d2: from encoder4 + encoder3 + encoder2
        # d1: current original UNet output using encoder1 skip
        self.up3 = UpBlock(512, 256, 256)   # d3
        self.up2 = UpBlock(256, 128, 128)   # d2
        self.up1 = UpBlock(128, 64, 64)     # d1, original main seg path

        # Original main segmentation head, kept for comparison and stability.
        self.seg_head = nn.Conv2d(64, 1, 1)

        # CAM-aligned segmentation head: uses decoder features corresponding to e4/e3/e2.
        # It intentionally does NOT use d1/x1, because LayerCAM pseudo labels are generated
        # from encoder2/3/4 or encoder3/4, so this branch matches the pseudo-label source better.
        self.seg_proj_d4 = nn.Sequential(nn.Conv2d(512, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.seg_proj_d3 = nn.Sequential(nn.Conv2d(256, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.seg_proj_d2 = nn.Sequential(nn.Conv2d(128, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.seg_fuse_d234 = nn.Sequential(
            DoubleConv(64 * 3, 64),
            nn.Conv2d(64, 1, 1)
        )

        # Fuse original main seg logit and CAM-aligned logit.
        # Initialized as average: final = 0.5 * old_main + 0.5 * cam_aligned.
        self.seg_logit_fuse = nn.Conv2d(2, 1, 1)
        nn.init.constant_(self.seg_logit_fuse.weight, 0.5)
        nn.init.constant_(self.seg_logit_fuse.bias, 0.0)
    def forward_features_2d(self, x):
        x0 = self.initial(x); x = self.maxpool(x0); x1 = self.encoder1(x); x2 = self.encoder2(x1); x3 = self.encoder3(x2); x4 = self.encoder4(x3)
        x4 = self.spatial_attn(self.aniso(self.eca(x4)))
        return x0, x1, x2, x3, x4
    def forward(self, image, signal):
        x0, x1, x2, x3, x4 = self.forward_features_2d(image)
        cam_feat = self.cam_head(x4)
        vec2d = self.pool2d(cam_feat).flatten(1)
        aux2d = self.aux_head_2d(vec2d)
        vec1d = self.encoder1d(signal)
        fused = self.fusion(torch.cat([vec2d, vec1d], dim=1))
        binary_logits = self.binary_head_main(fused)
        binary_aux_logits = self.binary_head_aux(aux2d)
        subclass_logits = self.subclass_head_main(fused)
        subclass_aux_logits = self.subclass_head_aux(aux2d)
        d4 = self.reduce4(x4)
        d3 = self.up3(d4, self.reduce3(x3))
        d2 = self.up2(d3, self.reduce2(x2))

        # Current original main segmentation path: d2 -> d1 -> seg_head
        d1 = self.up1(d2, self.reduce1(x1))
        seg_logits_main = self.seg_head(d1)
        seg_logits_main = F.interpolate(seg_logits_main, size=image.shape[-2:], mode='bilinear', align_corners=False)

        # CAM-aligned segmentation path: d4/d3/d2 -> fuse at d2 resolution -> upsample
        p4 = F.interpolate(self.seg_proj_d4(d4), size=d2.shape[-2:], mode='bilinear', align_corners=False)
        p3 = F.interpolate(self.seg_proj_d3(d3), size=d2.shape[-2:], mode='bilinear', align_corners=False)
        p2 = self.seg_proj_d2(d2)
        seg_logits_cam_aligned = self.seg_fuse_d234(torch.cat([p4, p3, p2], dim=1))
        seg_logits_cam_aligned = F.interpolate(seg_logits_cam_aligned, size=image.shape[-2:], mode='bilinear', align_corners=False)

        # Final segmentation logit combines current main head and CAM-aligned d2/d3/d4 head.
        seg_logits = self.seg_logit_fuse(torch.cat([seg_logits_main, seg_logits_cam_aligned], dim=1))

        return {
            'binary_logits': binary_logits,
            'binary_aux_logits': binary_aux_logits,
            'subclass_logits': subclass_logits,
            'subclass_aux_logits': subclass_aux_logits,
            'seg_logits': seg_logits,
            'seg_logits_main': seg_logits_main,
            'seg_logits_cam_aligned': seg_logits_cam_aligned,
            'cam_feat': cam_feat,
            'fused_feat': fused,
            'feat2d_vec': vec2d,
            'feat1d_vec': vec1d,
            'decoder_d4': d4,
            'decoder_d3': d3,
            'decoder_d2': d2,
            'decoder_d1': d1,
        }
    @torch.no_grad()
    def get_cam_maps(self, image, signal):
        outputs = self.forward(image, signal)
        cam_feat = outputs['cam_feat']
        w_bin = self.binary_head_main.weight[:, :cam_feat.shape[1]]
        w_sub = self.subclass_head_main.weight[:, :cam_feat.shape[1]]
        return {'binary_cam': torch.einsum('oc,bchw->bohw', w_bin, cam_feat), 'subclass_cam': torch.einsum('oc,bchw->bohw', w_sub, cam_feat)}
    def load_multilabel_pretrain_backbone(self, ckpt_path: str):
        ckpt = torch.load(ckpt_path, map_location='cpu')
        state = ckpt.get('state_dict', ckpt)
        own = self.state_dict()
        loaded = 0
        for k, v in state.items():
            nk = k[7:] if k.startswith('module.') else k
            if nk in own and own[nk].shape == v.shape:
                own[nk].copy_(v)
                loaded += 1
        print(f'[Pretrain] loaded {loaded} tensors from {ckpt_path}')


# Backward-compatible alias: old training code can still import the old class name.
ResNet50_CAM_UNet_MultiModal_DualHead_Seg_V3 = ResNet50_CAM_UNet_MultiModal_DualHead_Seg_V35_CAMAlignedDecoder
