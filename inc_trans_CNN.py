import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.autograd import Function
import os
from torch import Tensor
import numpy as np
from torch.utils import data
from collections import OrderedDict
from torch.nn.parameter import Parameter
# from pytorch_model_summary import summary
import math
from torch.nn.init import _calculate_fan_in_and_fan_out
from timm.layers import to_2tuple, trunc_normal_


# ResNet-style module
class RSM1D(nn.Module):
    """
    这段代码的目的是定义一个神经网络模型，该模型由多个卷积层和批归一化层组成，可以用于一维数据的特征提取和转换
    具体的模型结构和功能取决于输入参数 channels_in 和 channels_out 的设置，以及模型的后续使用方式
    这个模型的架构看起来适用于处理一维序列数据的特征提取任务
    """

    def __init__(self, channels_in=None, channels_out=None):
        super().__init__()
        self.channels_in = channels_in  # 输入通道数
        self.channels_out = channels_out  # 输出通道数

        # 一维卷积层：用于从输入中提取特征，每个卷积层都具有不同的输入通道和输出通道数，并且使用3*3大小的卷积核进行卷积操作
        # kernel_size:指定了卷积核的大小，padding:指定了边界填充的大小，不使用偏置项
        self.conv1 = nn.Conv1d(in_channels=channels_in, out_channels=channels_out, bias=False, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=channels_out, out_channels=channels_out, bias=False, kernel_size=3,padding=1)
        self.conv3 = nn.Conv1d(in_channels=channels_out, out_channels=channels_out, bias=False, kernel_size=3,padding=1)

        # 一维批归一化层:用于规范化卷积层的输出，以加速训练并提高模型的稳定性，分别于conv1,conv2,conv3对应
        self.bn1 = nn.BatchNorm1d(channels_out)
        self.bn2 = nn.BatchNorm1d(channels_out)
        self.bn3 = nn.BatchNorm1d(channels_out)

        # 一维卷积层：用于执行一个1*1卷积操作。通常，这种操作用于减少特征图的通道数量
        self.nin = nn.Conv1d(in_channels=channels_in, out_channels=channels_out, bias=False, kernel_size=1)

    def forward(self, xx):
        # print('xx:', xx.shape)
        """
        总的来说，这段代码描述了一个包含卷积层、批归一化层和激活函数的神经网络的前向传播过程。
        这个网络接受输入数据 xx，经过多层卷积和激活操作后，生成最终的输出 xx。
        这种设计允许模型从输入数据中提取特征，并通过残差连接共享信息，以更好地捕捉数据中的模式。
        """
        # 输入数据xx经过第一个卷积层'self.conv1'进行卷积操作，然后通过批归一化层'self.bn1'进行归一化
        # 最后使用relu激活函数对卷积结果进行非线性激活。这一步的目的是提取输入数据的特征，并引入非线性性质
        # 得到中间变量yy
        yy = F.relu(self.bn1(self.conv1(xx)))
        # 这一步继续对特征进行提取和非线性激活
        # 更新中间变量yy
        yy = F.relu(self.bn2(self.conv2(yy)))
        # 经过第三个卷积层进行卷积操作，但在这一步没有应用激活函数，这可能表示这一层是用于生成一些未经非线性激活的特征
        # 得到最终的输出张量yy
        yy = self.conv3(yy)
        # 进行1*1卷积，这种操作通常用于降低通道数或进行特征的线性变换
        # 得到中间变量xx
        xx = self.nin(xx)

        # 将之前的结果yy与经过1*1卷积后的xx相加，并通过归一化层进行归一化
        # 这种残差连接的方式允许模型在不同层次之间共享信息，以提高模型性能和梯度流动
        xx = self.bn3(xx + yy)
        # 对相加后的结果应用relu激活函数，以引入非线性性质
        xx = F.relu(xx)
        # 函数返回处理后的结果，这通常是模型的最终输出
        return xx


class SSDNet1D(nn.Module):  # Res-TSSDNet
    def __init__(self):
        super().__init__()
        # 一维卷积层，用于从输入数据中提取特征，包括1个输入通道，16个输出通道，卷积核大小为 7，填充为3
        # 这个卷积可能用于提取输入的特征信息
        self.conv1 = nn.Conv1d(in_channels=256, out_channels=256, kernel_size=7, padding=3, bias=False)
        # self.bn1是一个一维批量归一化层，对输入张量进行归一化处理，加速训练过程并提高模型的泛化能力
        self.bn1 = nn.BatchNorm1d(256)

        # 看哪个解释对：
        # 四个残差块，它们分别对输入特征图进行不同尺度的下采样和上采样操作，以增强网络的表达能力，每个残差块由两个卷积层和一个跳跃连接组成
        # 每个 RSM2D 模块似乎用于在不同的通道上应用二维卷积和批归一化操作，以提取和处理特征。这些模块在网络中的堆叠可能用于多层次的特征提取和转换
        self.RSM1 = RSM1D(channels_in=256, channels_out=256)
        self.RSM2 = RSM1D(channels_in=256, channels_out=128)
        self.RSM3 = RSM1D(channels_in=128, channels_out=64)
        self.RSM4 = RSM1D(channels_in=64, channels_out=32)

        # self.fc1和self.fc2是两个全连接层，用于将残差块的输出特征映射到最终的输出结果
        # fc1和fc2是具有不同输入和输出特征数量的两个全连接层
        self.fc1 = nn.Linear(in_features=32, out_features=64)
        self.fc2 = nn.Linear(in_features=64, out_features=128)
        # self.out是一个线性层，用于将全连接层的输出映射到目标标签的概率分布
        self.out = nn.Linear(in_features=128, out_features=132)
        self.sig = nn.Sigmoid()

        self.conv2 = nn.Conv1d(in_channels=32, out_channels=128, kernel_size=1, padding=1)
        self.bn2 = nn.BatchNorm1d(128)

        self.fc = nn.Linear(33792, 132)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        # 通过第一个卷积层 self.conv1 对输入进行卷积操作，然后使用批量归一化层 self.bn1 对结果进行归一化处理
        # 再通过 ReLU 激活函数进行非线性变换，得到中间变量 x
        # print("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:",x.dtype) # torch.float64
        # x = x.type(torch.cuda.FloatTensor)
        # print("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", x.dtype)
        x = F.relu(self.bn1(self.conv1(x)))

        # 对特征图进行一维最大池化操作，通过 F.max_pool1d 函数实现。这将特征图中的每个 4 个连续值中的最大值保留下来，从而降低特征图的大小
        # 这个步骤有助于减少计算复杂性并提取更高级别的特征
        x = F.max_pool1d(x, kernel_size=4)

        # stacked ResNet-Style Modules
        # 将中间变量 x 作为输入，通过四个堆叠的残差块（Residual Block）进行处理。每个残差块由两个卷积层和一个跳跃连接组成
        # 在每个残差块之后，还使用最大池化层 F.max_pool1d 对特征图进行下采样操作，以减少特征图的空间维度
        # 这些模块的目的是进行多层次的特征提取和转换
        # print(x.shape)
        x = self.RSM1(x)
        # x = F.max_pool1d(x, kernel_size=4)
        x = self.RSM2(x)
        # x = F.max_pool1d(x, kernel_size=4)
        x = self.RSM3(x)
        # x = F.max_pool1d(x, kernel_size=4)
        x = self.RSM4(x)
        # x = F.max_pool1d(x, kernel_size=x.shape[-1])
        # x = F.max_pool1d(x, kernel_size=375)

        x = self.conv2(x)
        # print('x_conv2:', x.shape)
        x = self.bn2(x)
        # print('x_bn:', x.shape)

        # print(x.shape)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.sig(x)
        # print('*********', x.shape)

        return x


# 用于进行一维卷积操作，但采用不同的空洞卷积（Dilated Convolution）设置
# 用于处理输入信号并提取特征
class DilatedCovModule(nn.Module):
    """
    这个 DilatedCovModule 类定义了一组卷积层，每个卷积层采用不同的空洞卷积设置
    这种设置允许卷积层在感受野内跨越更远的输入数据，以捕捉不同尺度的特征
    这种模块通常用于卷积神经网络中，以提高模型对特征的感知能力。在训练深度学习模型时，可以根据具体任务和数据特点来选择合适的空洞卷积设置
    """
    def __init__(self, channels_in, channels_out):
        super().__init__()

        # 计算输出通道的缩放比例，将输出通道除以4取整
        channels_out = int(channels_out / 4)
        # 定义了四个不同的卷积层和相应的批归一化层，每个卷积层都使用了不同的空洞卷积设置（不同的 dilation 值）
        # 一维卷积层，执行普通的卷积操作
        self.cv1 = nn.Conv1d(in_channels=channels_in, out_channels=channels_out, bias=False, kernel_size=3, dilation=1,
                             padding=1)
        # 一维卷积层，执行2倍空洞卷积，相当于在输入之间插入一个零值
        self.cv2 = nn.Conv1d(in_channels=channels_in, out_channels=channels_out, bias=False, kernel_size=3, dilation=2,
                             padding=2)
        # 执行4倍空洞卷积的一维卷积层
        self.cv4 = nn.Conv1d(in_channels=channels_in, out_channels=channels_out, bias=False, kernel_size=3, dilation=4,
                             padding=4)
        # 执行8倍空洞卷积的一维卷积层
        self.cv8 = nn.Conv1d(in_channels=channels_in, out_channels=channels_out, bias=False, kernel_size=3, dilation=8,
                             padding=8)
        # 每个卷积层后面都有一个对应的批归一化层，用于规范化卷积层的输出，以提高模型的训练稳定性
        self.bn1 = nn.BatchNorm1d(channels_out)
        self.bn2 = nn.BatchNorm1d(channels_out)
        self.bn4 = nn.BatchNorm1d(channels_out)
        self.bn8 = nn.BatchNorm1d(channels_out)

    def forward(self, xx):
        # 输入数据 xx 经过第一个卷积层 self.cv1 执行卷积操作，然后通过批归一化层 self.bn1 进行归一化，最后应用 ReLU 激活函数 F.relu
        # 这一步的目的是提取和非线性处理输入数据的特征，并生成特征图 xx1
        xx1 = F.relu(self.bn1(self.cv1(xx)))
        # 输入数据 xx 经过第二个卷积层 self.cv2 执行卷积操作，然后通过批归一化层 self.bn2 进行归一化，最后应用 ReLU 激活函数
        # 这一步生成特征图 xx2
        xx2 = F.relu(self.bn2(self.cv2(xx)))
        # 入数据 xx 分别经过第三个和第四个卷积层执行卷积操作，然后通过相应的批归一化层进行归一化并应用 ReLU 激活函数
        # 这两步分别生成特征图 xx4 和 xx8
        xx4 = F.relu(self.bn4(self.cv4(xx)))
        xx8 = F.relu(self.bn8(self.cv8(xx)))
        # 将四个特征图 xx1、xx2、xx4 和 xx8 沿着维度 1（通道维度）进行拼接，以将这些不同尺度的特征合并成一个更大的特征张量 yy
        # 这种多尺度特征的组合通常有助于模型捕获更全面的信息
        yy = torch.cat((xx1, xx2, xx4, xx8), dim=1)
        # 函数返回合并后的特征张量 yy，这个张量包含了经过不同空洞卷积设置处理后的特征，可用于后续的任务，例如分类或回归
        # 这个模块的设计允许网络有效地捕捉不同感受野的特征，以提高模型的性能
        return yy


# 该模型基于Inc-TSSD算法，使用了扩张卷积模块（Dilated Convolutional Module）来提取特征
class DilatedNet(nn.Module):  # Inc-TSSDNet
    def __init__(self):
        super().__init__()
        # 一维卷积层，用于提取输入数据的特征
        self.conv1 = nn.Conv1d(in_channels=256, out_channels=16, kernel_size=7, padding=3, bias=False)
        # 批归一化层，用于规范化卷积层的输出
        self.bn1 = nn.BatchNorm1d(16)

        # 个扩张卷积模块DCM1、DCM2、DCM3和DCM4，每个扩张卷积模块都包含多个卷积层和一个批量归一化层
        # 每个扩张卷积模块的输入通道数和输出通道数不同，通过调整这些参数可以控制模型的深度
        self.DCM1 = DilatedCovModule(channels_in=16, channels_out=32)
        self.DCM2 = DilatedCovModule(channels_in=32, channels_out=64)
        self.DCM3 = DilatedCovModule(channels_in=64, channels_out=128)
        self.DCM4 = DilatedCovModule(channels_in=128, channels_out=256)

        # 两个全连接层，用于对特征进行线性变换和非线性处理
        # 用于将特征映射到不同的空间维度上。其中，fc1将输入特征从128维映射到64维，fc2将输入特征从64维映射到32维
        self.fc1 = nn.Linear(in_features=8192, out_features=2048)
        self.fc2 = nn.Linear(in_features=2048, out_features=128)
        # 一个全连接层，用于生成最终的输出。根据模型的任务，这个输出可以是用于分类问题的类别分数或用于回归问题的值
        # out将输入特征从32维映射到2维，表示文本框的位置和类别预测
        self.out = nn.Linear(in_features=128, out_features=132)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        """
        这个前向传播方法描述了一个深度神经网络模型的信息流程，包括特征提取、降维、多层次特征处理和最终输出
        这种结构通常用于处理一维序列数据的任务
        """
        # 输入数据 x 首先经过第一层，包括一维卷积层 self.conv1、批归一化层 self.bn1 和 ReLU 激活函数 F.relu
        # 这一步的目的是提取输入数据的特征，并引入非线性性质
        x = F.relu(self.bn1(self.conv1(x)))
        # 对特征图进行一维最大池化操作，使用大小为 4 的池化核，以降低特征图的大小，这个步骤有助于减少计算复杂性并提取更高级别的特征
        x = F.max_pool1d(x, kernel_size=4)

        # 执行了一系列的空洞卷积模块（self.DCM1、self.DCM2 和 self.DCM3）的处理，每个模块的输出都经过一维最大池化操作
        # 这些模块通过堆叠的方式处理输入数据 x，每个模块都包含了多层卷积操作和批归一化。这些操作用于进一步提取和转换特征
        x = self.DCM1(x)
        x = self.DCM2(x)
        x = self.DCM3(x)
        # print('DCM3:', x.shape)
        x = self.DCM4(x)
        # print('DCM4:', x.shape)
        # x = F.max_pool1d(self.DCM4(x), kernel_size=x.shape[-1])
        # 对经过最后一个空洞卷积模块 self.DCM4 处理后的特征图执行一维最大池化操作，使用一个非常大的池化核，大小为 375
        # 这个操作可能用于全局平均池化，以捕捉整个输入序列的信息
        x = F.max_pool1d(x, kernel_size=8)

        # 将池化后的特征图展平为一维向量，以便将其输入到全连接层
        x = torch.flatten(x, start_dim=1)
        # print('flatten:', x.shape)
        # 特征向量经过两个全连接层，分别是 self.fc1 和 self.fc2，并在每个全连接层后应用 ReLU 激活函数
        # 这些全连接层用于进一步处理特征并引入非线性性质
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        # 特征向量经过最后一个全连接层 self.out，该层用于生成最终的输出。
        # 根据模型的任务，这个输出可以是用于分类问题的类别分数或用于回归问题的值
        x = self.out(x)
        x = self.sig(x)
        return x



def window_partition(x, window_size):
    B, L, C = x.shape  # 假设 x 为一维数据，形状为 (B, L, C)
    x = x.view(B, L // window_size, window_size, C)
    windows = x.permute(0, 1, 2, 3).contiguous().view(-1, window_size, C)
    return windows


def window_reverse(windows, window_size, L):
    B = int(windows.shape[0] / (L / window_size))
    x = windows.view(B, L // window_size, window_size, -1)
    x = x.permute(0, 1, 2, 3).contiguous().view(B, L, -1)
    return x


def get_relative_positions(window_size):
    coords = torch.arange(window_size)  # 一维特征的坐标
    relative_positions = coords[:, None] - coords[None, :]  # 计算相对位置，形状为 (window_size, window_size)

    # 计算相对位置的对数缩放
    relative_positions_log = torch.sign(relative_positions) * torch.log(1. + relative_positions.abs())

    return relative_positions_log


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # 适应一维特征时，window_size 为单一尺寸
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # 使用一维相对位置
        relative_positions = get_relative_positions(self.window_size)
        self.register_buffer("relative_positions", relative_positions)  # window_size x window_size

        self.meta = nn.Sequential(
            nn.Linear(1, 256, bias=True),
            nn.ReLU(True),
            nn.Linear(256, num_heads, bias=True)
        )

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv):
        B_, N, _ = qkv.shape

        # 重塑为多头的 Q, K, V
        qkv = qkv.reshape(B_, N, 3, self.num_heads, self.dim // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Q 与 K 的点积并缩放
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        # 计算并添加相对位置偏差
        relative_position_bias = self.meta(self.relative_positions.unsqueeze(-1))
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, window_size, window_size
        attn = attn + relative_position_bias.unsqueeze(0)

        # Softmax 和计算输出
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

        # 定义卷积层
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
        if isinstance(m, nn.Conv1d):  # 适用于 1D 卷积
            gain = (8 * self.network_depth) ** (-1 / 4)
            fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(m.weight)
            std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
            nn.init.trunc_normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def check_size(self, x, shift=False):
        B, C, L = x.size()  # 适用于 1D 输入
        mod_pad_L = (self.window_size - L % self.window_size) % self.window_size

        if shift:
            x = F.pad(x, (self.shift_size, (self.window_size - self.shift_size + mod_pad_L) % self.window_size),
                      mode='reflect')
        else:
            x = F.pad(x, (0, mod_pad_L), 'reflect')
        return x

    def forward(self, X):
        B, C, L = X.shape  # 修改输入形状为 1D

        if self.conv_type == 'DWConv' or self.use_attn:
            # print('V:', X.shape)
            V = self.V(X)

        if self.use_attn:
            QK = self.QK(X)
            QKV = torch.cat([QK, V], dim=1)

            # shift
            shifted_QKV = self.check_size(QKV, self.shift_size > 0)
            Lt = shifted_QKV.shape[2]

            # partition windows
            shifted_QKV = shifted_QKV.permute(0, 2, 1)  # 调整维度适应 1D
            qkv = window_partition(shifted_QKV, self.window_size)  # nW*B, window_size, C

            attn_windows = self.attn(qkv)

            # merge windows
            shifted_out = window_reverse(attn_windows, self.window_size, Lt)

            # reverse cyclic shift
            out = shifted_out[:, self.shift_size:(self.shift_size + L), :]
            attn_out = out.permute(0, 2, 1)

            if self.conv_type in ['Conv', 'DWConv']:
                conv_out = self.conv(V)
                out = self.proj(conv_out + attn_out)
            else:
                out = self.proj(attn_out)

        else:
            if self.conv_type == 'Conv':
                out = self.conv(X)  # 不使用注意力时，仅使用卷积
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
        if isinstance(m, nn.Conv1d):  # 将 nn.Conv2d 改为 nn.Conv1d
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

        # 线性层用于维度调整
        # self.fc_1 = nn.Linear(dim, 256)  # 确保输入维度符合
        # self.fc_2 = nn.Linear(256, 1050)  # 将输出调整到1050维度
        # self.fc_identity = nn.Linear(1050, dim)  # 调整identity的维度回到原始dim
        # 线性层用于维度调整
        self.fc_1 = nn.Linear(1050, 256)  # 调整输入维度
        self.fc_2 = nn.Linear(256, 1050)  # 调整输出维度回到 dim

    def forward(self, x):
        identity = x
        if self.use_attn:
            x = self.fc_1(x)  # 将 x 的维度从512调整为256
            x = self.norm1(x)
        x = self.attn(x)
        x = self.fc_2(x)

        # 调整 identity 的维度以匹配 x
        # identity = self.fc_identity(identity)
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
        # print('x:', x.shape)
        avg_value = self.avg_pool(x).view(x.size(0), -1)
        # print('avg_value:', avg_value.shape)
        max_value = self.max_pool(x).view(x.size(0), -1)
        # print('max_value:', max_value.shape)
        channel_attention = self.fc(avg_value + max_value).view(x.size(0), x.size(1), 1)

        return channel_attention


class PixelAttention(nn.Module):
    def __init__(self):
        super(PixelAttention, self).__init__()

        self.conv1 = nn.Conv1d(2, 1, kernel_size=1)  # 使用 Conv1d
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
       # print('x:', x.shape)
        avg_pool = torch.mean(x, dim=1, keepdim=True)
       # print('avg_pool:', avg_pool.shape)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
       # print('max_pool:', max_pool.shape)
        combined = torch.cat([avg_pool, max_pool], dim=1)
       # print('combined:', combined.shape)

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
        return channel_att * pixel_att * x  # 直接进行逐元素相乘



class myBlock(nn.Module):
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

        self.conv2 = nn.Conv1d(in_channels=32, out_channels=128, kernel_size=1, padding=1)
        self.bn2 = nn.BatchNorm1d(128)

        # self.fc = nn.Linear(1050, 132)
        self.sig = nn.Sigmoid()

        self.max_pool = nn.AdaptiveMaxPool1d(256)

        self.nin1 = nn.Conv1d(256, 128, 3, padding=1)
        self.nin2 = nn.Conv1d(256, 64, 3, padding=1)
        self.nin3 = nn.Conv1d(256, 32, 3, padding=1)

        # Removed redundant linear layers
        # These layers are moved inside TransformerBlock

    def forward(self, xx):
        xx = F.relu(self.bn1(self.conv1(xx)))


        # CNN
        xx1 = self.cnn1(xx)

        # trans
        # print('xx:', xx.shape)
        yy1 = self.trans1(xx)
        # yy1 = self.fc1(yy1)  # After trans1, apply the first linear layer
        # print('yy1', yy1.shape)
        yy2 = self.trans2(yy1)  # The output of this should match the expected input for trans2
        # print('yy2', yy2.shape)
        # yy2 = self.fc2(yy2)
        yy3 = self.trans3(yy2)
        # yy3 = self.fc3(yy3)
        yy4 = self.trans4(yy3)

        # att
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

        # Output after the last attention and final transformations
        zz4 = zz4 + yy4
        # print('zz4:', zz4.shape)
        zz4 = F.avg_pool1d(zz4, kernel_size=8)
        # zz4 = F.avg_pool1d(zz4, kernel_size=6)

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
        self.relu = nn.ReLU()
        self.drop_out = nn.Dropout(0.7)

    def forward(self, x):
        out1 = self.relu(self.conv_1(x))
        out2 = self.relu(self.conv_2(out1))
        feature = self.drop_out(out2)

        embedding = self.relu(self.conv_3(out1))
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding, feature


class TDL(nn.Module):
    def __init__(self):
        super(TDL, self).__init__()
        self.res = myBlock()
        self.softmax = nn.Softmax(dim=1)
        self.embedding_module = EmbeddingModule()
        self.sig = nn.Sigmoid()

    def forward(self, x):
        # weights = self.filter_module(x)
        # x = weights * x
        embedding, feature2 = self.embedding_module(x)
        # feature1, feature2 = self.base_module(x)
        feature2 = self.res(feature2)
        # feature2 = self.classifier_module(feature2)
        return feature2, embedding
    # feature2 是二分类   embedding 是个特征


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "7"
    # print(summary(Network(), torch.randn((16, 1024, 1050)), show_input=False))

    Res_TSSDNet_2D = TDL()

    num_params_2D = sum(i.numel() for i in Res_TSSDNet_2D.parameters() if i.requires_grad)  # 0.97M

    print('Number of learnable params: 2D {}'.format(num_params_2D))

    x1 = torch.randn(2, 1024, 1050)
    x2 = torch.randn(2, 1, 432, 400)

    y2 = Res_TSSDNet_2D(x1)

    print('End of Program.')
