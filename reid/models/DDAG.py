import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from .resnet2 import resnet50
from .attention import GraphAttentionLayer, IWPA


class Normalize(nn.Module):
    def __init__(self, power=2):
        super(Normalize, self).__init__()
        self.power = power

    def forward(self, x):
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1.0 / self.power).clamp(min=1e-12)
        return x.div(norm)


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


def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        init.normal_(m.weight.data, 0, 0.001)
        if m.bias is not None:
            init.zeros_(m.bias.data)


class FeatureBlock(nn.Module):
    def __init__(self, input_dim, low_dim, dropout=0.5, relu=True):
        super(FeatureBlock, self).__init__()
        feat_block = [nn.Linear(input_dim, low_dim), nn.BatchNorm1d(low_dim)]
        self.feat_block = nn.Sequential(*feat_block)
        self.feat_block.apply(weights_init_kaiming)

    def forward(self, x):
        return self.feat_block(x)


class ClassBlock(nn.Module):
    def __init__(self, input_dim, class_num, dropout=0.5, relu=True):
        super(ClassBlock, self).__init__()
        classifier = []
        if relu:
            classifier += [nn.LeakyReLU(0.1)]
        if dropout:
            classifier += [nn.Dropout(p=dropout)]
        classifier += [nn.Linear(input_dim, class_num)]
        self.classifier = nn.Sequential(*classifier)
        self.classifier.apply(weights_init_classifier)

    def forward(self, x):
        return self.classifier(x)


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


class base_resnet(nn.Module):
    def __init__(self, arch='resnet50', pretrained=True):
        super(base_resnet, self).__init__()
        model_base = resnet50(
            pretrained=pretrained, last_conv_stride=1, last_conv_dilation=1
        )
        model_base.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.base = model_base

    def forward(self, x):
        x = self.base.layer1(x)
        x = self.base.layer2(x)
        x = self.base.layer3(x)
        x = self.base.layer4(x)
        return x


class embed_net2(nn.Module):
    def __init__(
        self,
        low_dim=512,
        drop=0.2,
        part=3,
        alpha=0.2,
        nheads=4,
        arch='resnet50',
        wpa=False,
        pretrained=True,
        num_classes=0,
    ):
        super(embed_net2, self).__init__()

        self.thermal_module = thermal_module(arch=arch, pretrained=pretrained)
        self.visible_module = visible_module(arch=arch, pretrained=pretrained)
        self.base_resnet = base_resnet(arch=arch, pretrained=pretrained)
        pool_dim = 2048
        self.dropout = drop
        self.part = part
        self.lpa = wpa

        self.l2norm = Normalize(2)
        self.bottleneck = nn.BatchNorm1d(pool_dim)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)

        num_cls = max(num_classes, 1)
        self.classifier = nn.Linear(pool_dim, num_cls, bias=False)
        self.classifier1 = nn.Linear(pool_dim, num_cls, bias=False)
        self.classifier2 = nn.Linear(pool_dim, num_cls, bias=False)

        self.classifier.apply(weights_init_classifier)
        self.classifier1.apply(weights_init_classifier)
        self.classifier2.apply(weights_init_classifier)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.wpa = IWPA(pool_dim, part)

        self.attentions = [
            GraphAttentionLayer(pool_dim, low_dim, dropout=drop, alpha=alpha, concat=True)
            for _ in range(nheads)
        ]
        for i, attention in enumerate(self.attentions):
            self.add_module(f'attention_{i}', attention)

        self.out_att = GraphAttentionLayer(
            low_dim * nheads, num_cls, dropout=drop, alpha=alpha, concat=False
        )

    def forward(self, x1, x2=None, adj=0, modal=1, cpa=False):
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
        x_pool = self.avgpool(x)
        x_pool = x_pool.view(x_pool.size(0), x_pool.size(1))
        feat = self.bottleneck(x_pool)

        if self.lpa:
            feat_att = self.wpa(x, feat, 1, self.part)
        else:
            feat_att = feat

        if self.training:
            x_g = F.dropout(x_pool, self.dropout, training=self.training)
            x_g = torch.cat([att(x_g, adj) for att in self.attentions], dim=1)
            x_g = F.dropout(x_g, self.dropout, training=self.training)
            _ = F.elu(self.out_att(x_g, adj))
            return x_pool, self.classifier(feat)
        return feat_att, x_pool
