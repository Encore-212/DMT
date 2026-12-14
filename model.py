"""Dual-branch segment-level synthetic speech detector."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class DilatedCovModule(nn.Module):
    """Four parallel dilated convolutions followed by channel concatenation."""
    def __init__(self, channels_in, channels_out):
        super().__init__()

        channels_out = int(channels_out / 4)
        self.cv1 = nn.Conv1d(in_channels=channels_in, out_channels=channels_out, bias=False, kernel_size=3, dilation=1,
                             padding=1)
        self.cv2 = nn.Conv1d(in_channels=channels_in, out_channels=channels_out, bias=False, kernel_size=3, dilation=2,
                             padding=2)
        self.cv4 = nn.Conv1d(in_channels=channels_in, out_channels=channels_out, bias=False, kernel_size=3, dilation=4,
                             padding=4)
        self.cv8 = nn.Conv1d(in_channels=channels_in, out_channels=channels_out, bias=False, kernel_size=3, dilation=8,
                             padding=8)
        self.bn1 = nn.BatchNorm1d(channels_out)
        self.bn2 = nn.BatchNorm1d(channels_out)
        self.bn4 = nn.BatchNorm1d(channels_out)
        self.bn8 = nn.BatchNorm1d(channels_out)

    def forward(self, xx):
        xx1 = F.relu(self.bn1(self.cv1(xx)))
        xx2 = F.relu(self.bn2(self.cv2(xx)))
        xx4 = F.relu(self.bn4(self.cv4(xx)))
        xx8 = F.relu(self.bn8(self.cv8(xx)))
        yy = torch.cat((xx1, xx2, xx4, xx8), dim=1)
        return yy


def window_partition(x, window_size):
    B, L, C = x.shape
    x = x.view(B, L // window_size, window_size, C)
    windows = x.permute(0, 1, 2, 3).contiguous().view(-1, window_size, C)
    return windows


def window_reverse(windows, window_size, L):
    B = int(windows.shape[0] / (L / window_size))
    x = windows.view(B, L // window_size, window_size, -1)
    x = x.permute(0, 1, 2, 3).contiguous().view(B, L, -1)
    return x


def get_relative_positions(window_size):
    coords = torch.arange(window_size)
    relative_positions = coords[:, None] - coords[None, :]

    relative_positions_log = torch.sign(relative_positions) * torch.log(1. + relative_positions.abs())

    return relative_positions_log


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        relative_positions = get_relative_positions(self.window_size)
        self.register_buffer("relative_positions", relative_positions)

        self.meta = nn.Sequential(
            nn.Linear(1, 256, bias=True),
            nn.ReLU(True),
            nn.Linear(256, num_heads, bias=True)
        )

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv):
        B_, N, _ = qkv.shape

        qkv = qkv.reshape(B_, N, 3, self.num_heads, self.dim // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.meta(self.relative_positions.unsqueeze(-1))
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, self.dim)
        return x


class Attention(nn.Module):
    def __init__(self, network_depth, dim, num_heads, window_size, shift_size, use_attn=False, conv_type=None):
        super().__init__()
        self.dim = dim
        self.head_dim = int(dim // num_heads)
        self.num_heads = num_heads

        self.window_size = window_size
        self.shift_size = shift_size

        self.network_depth = network_depth
        self.use_attn = use_attn
        self.conv_type = conv_type

        if self.conv_type == 'Conv':
            self.conv = nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=3, padding=1, padding_mode='reflect'),
                nn.ReLU(True),
                nn.Conv1d(dim, dim, kernel_size=3, padding=1, padding_mode='reflect')
            )

        elif self.conv_type == 'DWConv':
            self.conv = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim, padding_mode='reflect')

        if self.conv_type == 'DWConv' or self.use_attn:
            self.V = nn.Conv1d(dim, dim, 1)
            self.proj = nn.Conv1d(dim, dim, 1)

        if self.use_attn:
            self.QK = nn.Conv1d(dim, dim * 2, 1)
            self.attn = WindowAttention(dim, window_size, num_heads)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            gain = (8 * self.network_depth) ** (-1 / 4)
            fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(m.weight)
            std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
            nn.init.trunc_normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def check_size(self, x, shift=False):
        B, C, L = x.size()
        mod_pad_L = (self.window_size - L % self.window_size) % self.window_size

        if shift:
            x = F.pad(x, (self.shift_size, (self.window_size - self.shift_size + mod_pad_L) % self.window_size),
                      mode='reflect')
        else:
            x = F.pad(x, (0, mod_pad_L), 'reflect')
        return x

    def forward(self, X):
        B, C, L = X.shape

        if self.conv_type == 'DWConv' or self.use_attn:
            V = self.V(X)

        if self.use_attn:
            QK = self.QK(X)
            QKV = torch.cat([QK, V], dim=1)

            shifted_QKV = self.check_size(QKV, self.shift_size > 0)
            Lt = shifted_QKV.shape[2]

            shifted_QKV = shifted_QKV.permute(0, 2, 1)
            qkv = window_partition(shifted_QKV, self.window_size)

            attn_windows = self.attn(qkv)

            shifted_out = window_reverse(attn_windows, self.window_size, Lt)

            out = shifted_out[:, self.shift_size:(self.shift_size + L), :]
            attn_out = out.permute(0, 2, 1)

            if self.conv_type in ['Conv', 'DWConv']:
                conv_out = self.conv(V)
                out = self.proj(conv_out + attn_out)
            else:
                out = self.proj(attn_out)

        else:
            if self.conv_type == 'Conv':
                out = self.conv(X)
            elif self.conv_type == 'DWConv':
                out = self.proj(self.conv(V))

        return out


class Mlp(nn.Module):
    def __init__(self, network_depth, in_features, hidden_features=None, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.network_depth = network_depth

        self.mlp = nn.Sequential(
            nn.Conv1d(in_features, hidden_features, 1),
            nn.ReLU(True),
            nn.Conv1d(hidden_features, out_features, 1)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            gain = (8 * self.network_depth) ** (-1 / 4)
            fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(m.weight)
            std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
            nn.init.trunc_normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.mlp(x)


class TransformerBlock(nn.Module):
    def __init__(self, network_depth, dim, num_heads, mlp_ratio=4.,
                 norm_layer=nn.LayerNorm, mlp_norm=False,
                 window_size=8, shift_size=0, use_attn=True, conv_type=None):
        super().__init__()

        self.use_attn = use_attn
        self.mlp_norm = mlp_norm

        self.norm1 = norm_layer(dim) if use_attn else nn.Identity()
        self.attn = Attention(network_depth, dim, num_heads=num_heads, window_size=window_size,
                              shift_size=shift_size, use_attn=use_attn, conv_type=conv_type)

        self.norm2 = norm_layer(dim) if use_attn and mlp_norm else nn.Identity()
        self.mlp = Mlp(network_depth, dim, hidden_features=int(dim * mlp_ratio))

        self.fc_1 = nn.Linear(1050, 256)
        self.fc_2 = nn.Linear(256, 1050)

    def forward(self, x):
        identity = x
        if self.use_attn:
            x = self.fc_1(x)
            x = self.norm1(x)
        x = self.attn(x)
        x = self.fc_2(x)

        x = identity + x

        identity = x
        if self.use_attn and self.mlp_norm:
            x = self.norm2(x)
        x = self.mlp(x)
        if self.use_attn and self.mlp_norm:
            x = self.norm2(x)
        x = identity + x
        return x


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_ratio, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_value = self.avg_pool(x).view(x.size(0), -1)
        max_value = self.max_pool(x).view(x.size(0), -1)
        channel_attention = self.fc(avg_value + max_value).view(x.size(0), x.size(1), 1)

        return channel_attention


class PixelAttention(nn.Module):
    def __init__(self):
        super(PixelAttention, self).__init__()

        self.conv1 = nn.Conv1d(2, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_pool, max_pool], dim=1)

        pixel_attention = self.conv1(combined)
        pixel_attention = self.sigmoid(pixel_attention)

        return pixel_attention


class ChannelPixelAttention(nn.Module):
    def __init__(self, in_channels):
        super(ChannelPixelAttention, self).__init__()

        self.channel_attention = ChannelAttention(in_channels)
        self.pixel_attention = PixelAttention()

    def forward(self, x):
        channel_att = self.channel_attention(x)
        pixel_att = self.pixel_attention(x)
        return channel_att * pixel_att * x


class DualBranchDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=256, out_channels=256, kernel_size=7, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(256)
        self.cnn1 = DilatedCovModule(channels_in=256, channels_out=256)
        self.cnn2 = DilatedCovModule(channels_in=256, channels_out=128)
        self.cnn3 = DilatedCovModule(channels_in=128, channels_out=64)
        self.cnn4 = DilatedCovModule(channels_in=64, channels_out=32)

        self.trans1 = TransformerBlock(network_depth=512, dim=256, num_heads=2, mlp_ratio=4.,
                                       norm_layer=nn.LayerNorm, mlp_norm=False,
                                       window_size=8, shift_size=0, use_attn=True, conv_type=None)

        self.trans2 = TransformerBlock(network_depth=256, dim=256, num_heads=4, mlp_ratio=4.,
                                       norm_layer=nn.LayerNorm, mlp_norm=False,
                                       window_size=8, shift_size=0, use_attn=True, conv_type=None)

        self.trans3 = TransformerBlock(network_depth=128, dim=256, num_heads=4, mlp_ratio=4.,
                                       norm_layer=nn.LayerNorm, mlp_norm=False,
                                       window_size=8, shift_size=0, use_attn=True, conv_type=None)

        self.trans4 = TransformerBlock(network_depth=64, dim=256, num_heads=1, mlp_ratio=4.,
                                       norm_layer=nn.LayerNorm, mlp_norm=False,
                                       window_size=8, shift_size=0, use_attn=True, conv_type=None)

        self.att1 = ChannelPixelAttention(in_channels=256)
        self.att2 = ChannelPixelAttention(in_channels=128)
        self.att3 = ChannelPixelAttention(in_channels=64)
        self.att4 = ChannelPixelAttention(in_channels=32)

        self.fc = nn.Linear(in_features=4192, out_features=1024)
        self.fc2 = nn.Linear(in_features=1024, out_features=512)
        self.out = nn.Linear(in_features=512, out_features=132)

        self.sig = nn.Sigmoid()

        self.nin1 = nn.Conv1d(256, 128, 3, padding=1)
        self.nin2 = nn.Conv1d(256, 64, 3, padding=1)
        self.nin3 = nn.Conv1d(256, 32, 3, padding=1)


    def forward(self, xx):
        xx = F.relu(self.bn1(self.conv1(xx)))

        # The Transformer blocks run in sequence at a fixed width.
        xx1 = self.cnn1(xx)

        yy1 = self.trans1(xx)
        yy2 = self.trans2(yy1)
        yy3 = self.trans3(yy2)
        yy4 = self.trans4(yy3)

        # At each stage, the Transformer guides the input to the next MSFE stage.
        zz1 = xx1 + yy1
        zz1 = self.att1(zz1)
        zz1 = xx1 * zz1
        xx2 = self.cnn2(zz1)

        yy2 = self.nin1(yy2)
        zz2 = xx2 + yy2
        zz2 = self.att2(zz2)
        zz2 = xx2 * zz2
        xx3 = self.cnn3(zz2)

        yy3 = self.nin2(yy3)
        zz3 = xx3 + yy3
        zz3 = self.att3(zz3)
        zz3 = xx3 * zz3
        xx4 = self.cnn4(zz3)

        yy4 = self.nin3(yy4)
        zz4 = xx4 + yy4
        zz4 = self.att4(zz4)
        zz4 = xx4 * zz4

        # Add the final projected Transformer features before classification.
        zz4 = zz4 + yy4
        zz4 = F.avg_pool1d(zz4, kernel_size=8)

        zz = torch.flatten(zz4, 1)
        zz = self.fc(zz)
        zz = self.fc2(zz)
        zz = self.out(zz)
        zz = self.sig(zz)

        return zz


class EmbeddingModule(nn.Module):
    def __init__(self):
        super(EmbeddingModule, self).__init__()
        self.conv_1 = nn.Conv1d(in_channels=1024, out_channels=512, kernel_size=3, stride=1, padding=1)
        self.conv_2 = nn.Conv1d(in_channels=512, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.conv_3 = nn.Conv1d(in_channels=512, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.drop_out = nn.Dropout(0.7)

    def forward(self, x):
        out1 = self.relu(self.conv_1(x))
        out2 = self.relu(self.conv_2(out1))
        feature = self.drop_out(out2)

        embedding = self.relu(self.conv_3(out1))
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding, feature


class DMT(nn.Module):
    """Return bona fide probabilities [B, 132] and embeddings [B, 32, 1050]."""

    def __init__(self):
        super().__init__()
        self.res = DualBranchDetector()
        self.embedding_module = EmbeddingModule()

    def forward(self, features):
        if features.ndim != 3 or features.shape[1:] != (1024, 1050):
            raise ValueError(f"Expected input [B, 1024, 1050], got {tuple(features.shape)}")
        embeddings, shared_features = self.embedding_module(features)
        return self.res(shared_features), embeddings
