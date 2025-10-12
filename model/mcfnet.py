import torch
import torch.nn as nn
import torch.nn.functional as F
from . import HFS
from . import SGC

class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, groups=32, width_per_group=4, downsample=None):
        super(Bottleneck, self).__init__()
        width = int(out_channels * (width_per_group / 64.)) * groups
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, out_channels * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class Stage12Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, groups=32, width_per_group=4):
        super(Stage12Block, self).__init__()
        width = int(out_channels * (width_per_group / 64.)) * groups

        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width)

        self.sgc = SGC.FourierUnit_modified(width, width, groups=groups)

        self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, groups=groups, bias=False)
        self.bn2 = nn.BatchNorm2d(width)

        self.conv3 = nn.Conv2d(width, out_channels * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * 4)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channels * 4:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * 4, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * 4),
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.sgc(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class Stage34Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, groups=32, width_per_group=4,
                 hfs_scale_branches=2, hfs_freq_branches=16, hfs_freq_selection='top'):
        super(Stage34Block, self).__init__()
        C_out = out_channels * 4

        def make_bottleneck():
            downsample = None
            if stride != 1 or in_channels != C_out:
                downsample = nn.Sequential(
                    nn.Conv2d(in_channels, C_out, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(C_out),
                )
            return Bottleneck(in_channels, out_channels, stride=stride, groups=groups, width_per_group=width_per_group, downsample=downsample)

        self.branch1 = make_bottleneck()
        self.branch2 = make_bottleneck()
        self.branch3 = make_bottleneck()
        hfs_channels = 512
        self.pre_hfs1 = nn.Conv2d(C_out, hfs_channels, kernel_size=1, bias=False)
        self.pre_hfs2 = nn.Conv2d(C_out, hfs_channels, kernel_size=1, bias=False)
        self.hfs1 = HFS.MFMSAttentionBlock(
            in_channels=hfs_channels,
            scale_branches=hfs_scale_branches,
            frequency_branches=hfs_freq_branches,
            frequency_selection=hfs_freq_selection,
            groups=groups,
        )
        self.hfs2 = HFS.MFMSAttentionBlock(
            in_channels=hfs_channels,
            scale_branches=hfs_scale_branches,
            frequency_branches=hfs_freq_branches,
            frequency_selection=hfs_freq_selection,
            groups=groups,
        )
        self.post_hfs1 = nn.Conv2d(hfs_channels, C_out, kernel_size=1, bias=False)
        self.post_hfs2 = nn.Conv2d(hfs_channels, C_out, kernel_size=1, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * C_out, C_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(C_out),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        b1 = self.branch1(x)
        b1 = self.post_hfs1(self.hfs1(self.pre_hfs1(b1)))
        b2 = self.branch2(x)
        b2 = self.post_hfs2(self.hfs2(self.pre_hfs2(b2)))
        b3 = self.branch3(x) 
        cat = torch.cat([b1, b2], dim=1)
        fused = self.fuse(cat)
        out = self.relu(fused + b3)
        return out

class ResNeXt(nn.Module):
    def __init__(self, num_classes=1000, groups=32, width_per_group=4):
        super(ResNeXt, self).__init__()
        self.in_channels = 64
        self.groups = groups
        self.width_per_group = width_per_group
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer_stage12(64, blocks=3, stride=1)
        self.layer2 = self._make_layer_stage12(128, blocks=4, stride=2)
        self.layer3 = self._make_layer_stage34(256, blocks=6, stride=2)
        self.layer4 = self._make_layer_stage34(512, blocks=3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * 4, num_classes)

    def _make_layer_stage12(self, out_channels, blocks, stride=1):
        layers = []
        layers.append(Stage12Block(self.in_channels, out_channels, stride, self.groups, self.width_per_group))
        self.in_channels = out_channels * 4
        for _ in range(1, blocks):
            layers.append(Stage12Block(self.in_channels, out_channels, 1, self.groups, self.width_per_group))
        return nn.Sequential(*layers)

    def _make_layer_stage34(self, out_channels, blocks, stride=1):
        layers = []
        layers.append(Stage34Block(self.in_channels, out_channels, stride, self.groups, self.width_per_group))
        self.in_channels = out_channels * 4
        for _ in range(1, blocks):
            layers.append(Stage34Block(self.in_channels, out_channels, 1, self.groups, self.width_per_group))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def resnext50(num_classes=1000):
    """Factory for MCFNet-ResNeXt50 backbone with stage-specific blocks."""
    return ResNeXt(num_classes=num_classes)