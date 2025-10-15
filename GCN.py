import math
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter

# ---------------- ECA-Net (Efficient Channel Attention) ----------------
class ECAAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.gap(x)
        y = y.squeeze(-1).permute(0, 2, 1)
        y = self.conv(y)
        y = self.sigmoid(y)
        y = y.permute(0, 2, 1).unsqueeze(-1)
        return x * y.expand_as(x)

# ---------------- Channel Attention Module ----------------
class ChannelAttentionModule(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1)
        self.fc2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=(2, 3), keepdim=True)
        # 先对维度3求最大值，保持维度
        max_pool, _ = torch.max(x, dim=3, keepdim=True)
        # 再对维度2求最大值，保持维度
        max_pool, _ = torch.max(max_pool, dim=2, keepdim=True)

        avg_out = self.fc2(self.relu(self.fc1(avg_pool)))
        max_out = self.fc2(self.relu(self.fc1(max_pool)))
        return self.sigmoid(avg_out + max_out)

# ---------------- Spatial Attention Module ----------------
class SpatialAttentionModule(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if x.size(2) == 1 and x.size(3) == 1:
            return torch.ones((x.size(0), 1, 1, 1), device=x.device, dtype=x.dtype)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_attn = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x_attn))

# ---------------- FusionConv Module (used in MSAA) ----------------
class FusionConv(nn.Module):
    def __init__(self, in_channels, out_channels, factor=4.0):
        super().__init__()
        self.dim = int(out_channels // factor)
        self.down = nn.Conv2d(in_channels, self.dim, kernel_size=1)
        self.conv_3x3 = nn.Conv2d(self.dim, self.dim, kernel_size=3, padding=1)
        self.conv_5x5 = nn.Conv2d(self.dim, self.dim, kernel_size=5, padding=2)
        self.conv_7x7 = nn.Conv2d(self.dim, self.dim, kernel_size=7, padding=3)
        self.channel_attention = ChannelAttentionModule(self.dim, reduction=4)
        self.spatial_attention = SpatialAttentionModule(kernel_size=7)
        self.up = nn.Conv2d(self.dim, out_channels, kernel_size=1)

    def forward(self, x1, x2, x4):
        H, W = x1.size(2), x1.size(3)
        x_fused = torch.cat([x1, x2, x4], dim=1)
        x_fused = self.down(x_fused)
        x_ca = self.channel_attention(x_fused)
        x_fused_c = x_fused * x_ca
        if H == 1 and W == 1:
            x_fused_s = x_fused
        else:
            x_3 = self.conv_3x3(x_fused)
            x_5 = self.conv_5x5(x_fused)
            x_7 = self.conv_7x7(x_fused)
            x_fused_s = x_3 + x_5 + x_7
            attn_map = self.spatial_attention(x_fused_s)
            x_fused_s = x_fused_s * attn_map
        x_out = self.up(x_fused_s + x_fused_c)
        return x_out

# ---------------- MSAA Module ----------------
class MSAA(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.fusion_conv = FusionConv(in_channels * 3, out_channels)

    def forward(self, x1, x2, x4):
        return self.fusion_conv(x1, x2, x4)

# ---------------- GCN with ECAAttention + MSAA ----------------
class GCN(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.empty([in_features, out_features], dtype=torch.float), requires_grad=True)
        if bias:
            self.bias = Parameter(torch.empty([out_features], dtype=torch.float))
        else:
            self.register_parameter('bias', None)

        self.eca_attention = ECAAttention(kernel_size=3)
        self.msaa = MSAA(in_channels=out_features, out_channels=out_features)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, adj, inputs, identity=False):
        if identity:
            eye = torch.eye(inputs.size(0), device=inputs.device)
            eye_sparse = eye.to_sparse()
            inputs = inputs + eye_sparse

        gcn_out = torch.sparse.mm(adj, inputs)
        gcn_out = torch.matmul(gcn_out, self.weight)
        if self.bias is not None:
            gcn_out += self.bias

        gcn_out = gcn_out.unsqueeze(2).unsqueeze(3)  # (B, C) -> (B, C, 1, 1)
        eca_out = self.eca_attention(gcn_out)

        # Prepare inputs for MSAA: replicate gcn_out as x1, x2, x4 for demonstration
        # 多尺度增强
        x1, x2, x4 = eca_out, eca_out, eca_out
        msaa_out = self.msaa(x1, x2, x4)

        # 可学习融合（Conv 1x1 或 alpha 加权）
        self.fuse_weight = nn.Parameter(torch.Tensor([0.5]))
        gcn_out = self.fuse_weight * eca_out + (1 - self.fuse_weight) * msaa_out

        return gcn_out.squeeze(3).squeeze(2)  # Back to (B, C)
