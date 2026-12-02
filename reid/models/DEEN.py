import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from .resnet2 import resnet50


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_out')
        if m.bias is not None:
            init.zeros_(m.bias.data)
    elif classname.find('BatchNorm1d') != -1:
        init.normal_(m.weight.data, 1.0, 0.01)
        init.zeros_(m.bias.data)
    elif classname.find('BatchNorm2d') != -1:
        init.normal_(m.weight.data, 1.0, 0.01)
        init.zeros_(m.bias.data)


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        init.normal_(m.weight.data, 0, 0.001)
        if m.bias is not None:
            init.zeros_(m.bias.data)


class DEE_module(nn.Module):
    """Diverse Embedding Expansion module from DEEN (Zhang & Wang, CVPR 2023)."""

    def __init__(self, channel, reduction=16):
        super(DEE_module, self).__init__()
        mid = max(channel // reduction, 8)

        self.FC11 = nn.Conv2d(channel, channel // 4, kernel_size=3, stride=1, padding=1, bias=False, dilation=1)
        self.FC11.apply(weights_init_kaiming)
        self.FC12 = nn.Conv2d(channel, channel // 4, kernel_size=3, stride=1, padding=2, bias=False, dilation=2)
        self.FC12.apply(weights_init_kaiming)
        self.FC13 = nn.Conv2d(channel, channel // 4, kernel_size=3, stride=1, padding=3, bias=False, dilation=3)
        self.FC13.apply(weights_init_kaiming)
        self.FC1 = nn.Conv2d(channel // 4, channel, kernel_size=1)
        self.FC1.apply(weights_init_kaiming)

        self.FC21 = nn.Conv2d(channel, channel // 4, kernel_size=3, stride=1, padding=1, bias=False, dilation=1)
        self.FC21.apply(weights_init_kaiming)
        self.FC22 = nn.Conv2d(channel, channel // 4, kernel_size=3, stride=1, padding=2, bias=False, dilation=2)
        self.FC22.apply(weights_init_kaiming)
        self.FC23 = nn.Conv2d(channel, channel // 4, kernel_size=3, stride=1, padding=3, bias=False, dilation=3)
        self.FC23.apply(weights_init_kaiming)
        self.FC2 = nn.Conv2d(channel // 4, channel, kernel_size=1)
        self.FC2.apply(weights_init_kaiming)

        self.mask1 = nn.Sequential(
            nn.Conv2d(channel, mid, kernel_size=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channel, kernel_size=1),
            nn.Sigmoid(),
        )
        self.mask2 = nn.Sequential(
            nn.Conv2d(channel, mid, kernel_size=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channel, kernel_size=1),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(p=0.01)

    def forward(self, x):
        x1 = (self.FC11(x) + self.FC12(x) + self.FC13(x)) / 3.0
        x1 = self.FC1(F.relu(x1))
        out1 = x * self.mask1(x) + self.dropout(x1)

        x2 = (self.FC21(x) + self.FC22(x) + self.FC23(x)) / 3.0
        x2 = self.FC2(F.relu(x2))
        out2 = x * self.mask2(x) + self.dropout(x2)

        # Fuse original and expanded diverse feature maps while preserving batch dimension B
        return (x + out1 + out2) / 3.0


class visible_module(nn.Module):
    def __init__(self, arch='resnet50', pretrained=True):
        super(visible_module, self).__init__()
        self.visible = resnet50(
            pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1
        )

    def forward(self, x):
        x = self.visible.conv1(x)
        x = self.visible.bn1(x)
        x = self.visible.relu(x)
        x = self.visible.maxpool(x)
        return x


class thermal_module(nn.Module):
    def __init__(self, arch='resnet50', pretrained=True):
        super(thermal_module, self).__init__()
        self.thermal = resnet50(
            pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1
        )

    def forward(self, x):
        x = self.thermal.conv1(x)
        x = self.thermal.bn1(x)
        x = self.thermal.relu(x)
        x = self.thermal.maxpool(x)
        return x


class base_resnet_deen(nn.Module):
    def __init__(self, arch='resnet50', pretrained=True):
        super(base_resnet_deen, self).__init__()
        model_base = resnet50(
            pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1
        )
        model_base.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.base = model_base
        self.DEE1 = DEE_module(512)
        self.DEE2 = DEE_module(1024)

    def forward(self, x):
        x = self.base.layer1(x)
        x = self.base.layer2(x)
        x = self.DEE1(x)
        x = self.base.layer3(x)
        x = self.DEE2(x)
        x = self.base.layer4(x)
        return x


class embed_net_deen(nn.Module):
    """Diverse Embedding Expansion Network (DEEN) for Cross-Modality ReID."""

    def __init__(self, arch='resnet50', pretrained=True, num_classes=0, gm_pool='on'):
        super(embed_net_deen, self).__init__()
        self.thermal_module = thermal_module(arch=arch, pretrained=pretrained)
        self.visible_module = visible_module(arch=arch, pretrained=pretrained)
        self.base_resnet = base_resnet_deen(arch=arch, pretrained=pretrained)

        pool_dim = 2048
        self.gm_pool = gm_pool
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.bottleneck = nn.BatchNorm1d(pool_dim)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

        self.classifier = (
            nn.Linear(pool_dim, num_classes, bias=False) if num_classes > 0 else nn.Identity()
        )
        if isinstance(self.classifier, nn.Linear):
            self.classifier.apply(weights_init_classifier)

    def forward(self, x1, x2=None, modal=1):
        if modal == 0:
            x_vis = self.visible_module(x1)
            x_ir = self.thermal_module(x2)
            x = torch.cat((x_vis, x_ir), 0)
        elif modal == 1:
            x = self.visible_module(x1)
        elif modal == 2:
            x = self.thermal_module(x1 if x2 is None else x2)
        elif modal == 3:
            x = 0.5 * (self.visible_module(x1) + self.thermal_module(x1))
        else:
            raise ValueError(f"Unsupported modal={modal}")

        x = self.base_resnet(x)
        if self.gm_pool == 'on':
            b, c, _, _ = x.shape
            x_flat = x.view(b, c, -1)
            p = 3.0
            x_pool = (torch.mean(x_flat.clamp(min=1e-12) ** p, dim=-1) + 1e-12) ** (1.0 / p)
        else:
            x_pool = self.avgpool(x).view(x.size(0), -1)

        feat = self.bottleneck(x_pool)
        if self.training:
            return x_pool, self.classifier(feat)
        return feat, x_pool
