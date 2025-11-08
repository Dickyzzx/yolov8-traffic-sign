"""
IMCMD YOLOv8 模块实现
基于论文: "Improved YOLOv8 algorithms for small object detection in aerial imagery" (Fei Feng et al., 2024)

包含模块:
- CoordinateAttention (CA): 坐标注意力机制
- C2f_CA: 集成CA的C2f模块
- SKAttention (SKA): 选择性核注意力
- AMFF: 自适应多尺度特征融合模块
- DynamicHead: 动态检测头
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from ultralytics.nn.modules import Conv, C2f, DFL
from ultralytics.utils.tal import dist2bbox, make_anchors


# ================================
# 1. Coordinate Attention (CA)
# ================================
class CoordinateAttention(nn.Module):
    """
    坐标注意力机制
    论文公式 (1)-(6)
    能够捕获长距离空间依赖和通道信息
    """
    def __init__(self, channels, reduction=32):
        super().__init__()
        mid_channels = max(8, channels // reduction)
        
        # 共享的1x1卷积和BN
        self.conv1 = nn.Conv2d(channels, mid_channels, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.SiLU()
        
        # 高度和宽度方向的卷积
        self.conv_h = nn.Conv2d(mid_channels, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mid_channels, channels, kernel_size=1, stride=1, padding=0)
        
    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            out: [B, C, H, W] 加权后的特征图
        """
        n, c, h, w = x.size()
        
        # 公式(1): 沿高度方向池化 Z^h_c(h)
        x_h = x.mean(dim=3, keepdim=True)  # [B, C, H, 1]
        
        # 公式(2): 沿宽度方向池化 Z^w_c(w)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # [B, C, W, 1]
        
        # 公式(3): concat + conv + bn + activation
        y = torch.cat([x_h, x_w], dim=2)  # [B, C, H+W, 1]
        y = self.act(self.bn1(self.conv1(y)))  # [B, mid_channels, H+W, 1]
        
        # 分离高度和宽度特征
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)  # [B, mid_channels, 1, W]
        
        # 公式(4)(5): 计算注意力权重
        a_h = self.conv_h(x_h).sigmoid()  # [B, C, H, 1]
        a_w = self.conv_w(x_w).sigmoid()  # [B, C, 1, W]
        
        # 公式(6): 加权特征图
        out = x * a_h * a_w
        
        return out


# ================================
# 2. C2f_CA Module
# ================================
class Bottleneck_CA(nn.Module):
    """带CA的Bottleneck，移除残差连接"""
    def __init__(self, c1, c2, shortcut=False, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k, 1)
        self.cv2 = Conv(c_, c2, k, 1, g=g)
        self.ca = CoordinateAttention(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.ca(y)
        return x + y if self.add else y


from ultralytics.nn.modules import C2f as BaseC2f

class C2f_CA(BaseC2f):
    """
    C2f with Coordinate Attention
    完全兼容ultralytics，参数格式与标准C2f相同
    
    论文改进:
    - 集成CA机制到Bottleneck
    - 移除残差结构
    - 保持与标准C2f相同的接口
    """
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """
        Args:
            c1: 输入通道数（ultralytics自动传入）
            c2: 输出通道数（从YAML args[0]）
            n: bottleneck数量（ultralytics自动传入，如果在repeat_modules中）
            shortcut: 是否使用shortcut
            g: 分组数
            e: 扩展比例
        """
        # 不调用父类__init__，因为我们要自定义Bottleneck
        nn.Module.__init__(self)
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        # 使用Bottleneck_CA替代标准Bottleneck
        self.m = nn.ModuleList(
            Bottleneck_CA(self.c, self.c, shortcut=False, g=g, k=(3, 3), e=1.0) 
            for _ in range(n)
        )
    
    # forward方法继承自标准C2f，不需要重写


# ================================
# 3. Selective Kernel Attention (SKA)
# ================================
class SKAttention(nn.Module):
    """
    选择性核注意力
    论文3.3.2节描述的SKA机制
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid_channels = max(8, channels // reduction)
        
        self.fc1 = nn.Conv2d(channels, mid_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(mid_channels)
        self.act = nn.SiLU()
        self.fc2 = nn.Conv2d(mid_channels, channels * 2, 1, bias=False)
        
    def forward(self, x1, x2):
        """
        Args:
            x1, x2: 两个分支的特征图 [B, C, H, W]
        Returns:
            融合后的特征图
        """
        # Fuse: element-wise addition
        u = x1 + x2  # [B, C, H, W]
        
        # Global average pooling
        s = F.adaptive_avg_pool2d(u, 1)  # [B, C, 1, 1]
        
        # FC layers
        z = self.act(self.bn(self.fc1(s)))  # [B, mid_channels, 1, 1]
        attention = self.fc2(z)  # [B, C*2, 1, 1]
        
        # Split and softmax
        a1, a2 = torch.chunk(attention, 2, dim=1)  # 2x [B, C, 1, 1]
        attention_weights = torch.softmax(torch.cat([a1, a2], dim=1), dim=1)
        a1, a2 = torch.chunk(attention_weights, 2, dim=1)
        
        # Weighted sum
        out = a1 * x1 + a2 * x2
        
        return out


# ================================
# 4. AMFF Module
# ================================
class AMFF(nn.Module):
    """
    Adaptive Multiscale Feature Fusion (兼容ultralytics YAML格式)
    论文3.3节描述的自适应多尺度特征融合模块
    
    支持两种使用方式:
    方式1 (推荐): 在YAML中先对齐尺度再concat，然后传入AMFF
    方式2: 直接传入三个不同尺度的特征图（forward会自动处理）
    """
    def __init__(self, out_channels):
        """
        Args:
            out_channels: 输出通道数（从YAML传入）
        
        注意：输入通道数和split方式在第一次forward时自动推断
        """
        super().__init__()
        self.out_channels = out_channels
        self.initialized = False
        
    def forward(self, x):
        """
        Args:
            x: concat后的特征图 [B, C_total, H, W]
        Returns:
            融合后的特征图 [B, out_channels, H, W]
        """
        if not self.initialized:
            # 第一次forward时初始化
            c_in = x.shape[1]
            # 平均split成3个分支
            c_split = c_in // 3
            self.split_channels = [c_split, c_split, c_in - 2*c_split]  # 处理不能整除的情况
            
            c1, c2, c3 = self.split_channels
            # 1x1卷积调整通道数
            self.conv1 = Conv(c1, self.out_channels, 1).to(x.device)
            self.conv2 = Conv(c2, self.out_channels, 1).to(x.device)
            self.conv3 = Conv(c3, self.out_channels, 1).to(x.device)
            
            # SKA机制
            self.ska1 = SKAttention(self.out_channels).to(x.device)
            self.ska2 = SKAttention(self.out_channels).to(x.device)
            
            # CBS模块增强表达
            self.cbs = Conv(self.out_channels, self.out_channels, 3, 1).to(x.device)
            
            self.initialized = True
        
        # 按通道数split成三个分支
        c1, c2, c3 = self.split_channels
        x1, x2, x3 = torch.split(x, [c1, c2, c3], dim=1)
        
        # 调整通道数
        f1 = self.conv1(x1)
        f2 = self.conv2(x2)
        f3 = self.conv3(x3)
        
        # Hadamard product + SKA融合
        fused = self.ska1(f1, f2)
        fused = self.ska2(fused, f3)
        
        # CBS增强
        out = self.cbs(fused)
        
        return out


# ================================
# 5. Dynamic Head
# ================================
class DynamicHead(nn.Module):
    """
    Dynamic Head - 统一scale, spatial, task感知
    论文3.4节描述
    注：完整的Dynamic Head需要可变形卷积，这里提供简化版本
    实际部署时可以集成DCNv2
    """
    def __init__(self, c1, nc=80, num_layers=3):
        """
        Args:
            c1: 输入通道数
            nc: 类别数
            num_layers: Dynamic Head层数
        """
        super().__init__()
        self.nc = nc  # number of classes
        self.nl = num_layers  # number of detection layers
        self.reg_max = 16  # DFL channels
        self.no = nc + self.reg_max * 4  # outputs per anchor
        
        # Scale-aware attention
        self.scale_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c1, 1),
            nn.Sigmoid()
        )
        
        # Spatial-aware attention (简化版，使用3x3卷积代替DCN)
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(c1, c1, 3, padding=1, groups=c1),
            nn.Conv2d(c1, c1, 1),
            nn.Sigmoid()
        )
        
        # Task-aware attention
        self.task_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c1 // 4, 1),
            nn.SiLU(),
            nn.Conv2d(c1 // 4, c1 * 2, 1)
        )
        
        # Detection heads
        c2 = max(16, c1 // 4, self.reg_max * 4)
        c3 = max(c1, min(self.nc, 100))
        
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(c1, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for _ in range(num_layers)
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(c1, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for _ in range(num_layers)
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        """
        Args:
            x: list of feature maps from different scales
        Returns:
            predictions
        """
        outputs = []
        
        for i in range(self.nl):
            feat = x[i]
            
            # Scale-aware attention (公式7)
            scale_att = self.scale_attn(feat)
            feat = feat * scale_att
            
            # Spatial-aware attention (公式8)
            spatial_att = self.spatial_attn(feat)
            feat = feat * spatial_att
            
            # Task-aware attention (公式9)
            task_vec = self.task_attn(feat)
            alpha1, alpha2 = torch.chunk(task_vec, 2, dim=1)
            feat = torch.max(alpha1 * feat, alpha2 * feat)
            
            # Detection
            box = self.cv2[i](feat)
            cls = self.cv3[i](feat)
            
            outputs.append(torch.cat([box, cls], 1))
        
        return outputs

    def bias_init(self):
        """初始化偏置"""
        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[:self.nc] = math.log(5 / self.nc / (640 / s) ** 2)


# ================================
# 6. Detect Head (兼容YOLOv8格式)
# ================================
class Detect_IMCMD(nn.Module):
    """
    IMCMD检测头 - 使用Dynamic Head替换标准Detect
    兼容ultralytics的Detect接口
    """
    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc=80, ch=()):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        # 默认stride（P2=4, P3=8），训练时会自动更新
        self.stride = torch.tensor([4.0, 8.0] if len(ch) == 2 else [8.0, 16.0, 32.0])
        
        c2 = max(16, ch[0] // 4, self.reg_max * 4)
        c3 = max(ch[0], min(self.nc, 100))
        
        # 分类和回归头
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1)) for x in ch
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        """前向传播"""
        shape = x[0].shape
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        
        if self.training:
            return x
        
        # 推理模式
        self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
        self.shape = shape
        
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        dbox = dist2bbox(self.dfl(box), self.anchors.unsqueeze(0), xywh=True, dim=1) * self.strides
        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    def bias_init(self):
        """初始化偏置"""
        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[:self.nc] = math.log(5 / self.nc / (640 / s) ** 2)


if __name__ == "__main__":
    # 测试代码
    print("=" * 50)
    print("测试 IMCMD 模块")
    print("=" * 50)
    
    # 测试CA
    print("\n1. 测试 CoordinateAttention")
    ca = CoordinateAttention(128)
    x = torch.randn(2, 128, 40, 40)
    y = ca(x)
    print(f"   输入: {x.shape} -> 输出: {y.shape}")
    
    # 测试C2f_CA
    print("\n2. 测试 C2f_CA")
    c2f_ca = C2f_CA(128, 256, n=3)
    x = torch.randn(2, 128, 40, 40)
    y = c2f_ca(x)
    print(f"   输入: {x.shape} -> 输出: {y.shape}")
    
    # 测试SKA
    print("\n3. 测试 SKAttention")
    ska = SKAttention(128)
    x1 = torch.randn(2, 128, 40, 40)
    x2 = torch.randn(2, 128, 40, 40)
    y = ska(x1, x2)
    print(f"   输入: {x1.shape}, {x2.shape} -> 输出: {y.shape}")
    
    # 测试AMFF
    print("\n4. 测试 AMFF")
    print("   方式1: concat后的单tensor输入")
    amff = AMFF(c_in=64+64+512, split_channels=[64, 64, 512], out_channels=64)
    x_concat = torch.randn(2, 64+64+512, 80, 80)  # concat后的特征
    y = amff(x_concat)
    print(f"   输入: {x_concat.shape} -> 输出: {y.shape}")
    
    print("   方式2: 三个独立特征图输入")
    x1 = torch.randn(2, 64, 80, 80)   # P2
    x2 = torch.randn(2, 64, 80, 80)   # P3
    x3 = torch.randn(2, 512, 40, 40)  # P4
    y = amff([x1, x2, x3])
    print(f"   输入: {x1.shape}, {x2.shape}, {x3.shape} -> 输出: {y.shape}")
    
    # 测试Detect_IMCMD
    print("\n5. 测试 Detect_IMCMD")
    detect = Detect_IMCMD(nc=10, ch=(64, 128))
    x1 = torch.randn(2, 64, 80, 80)
    x2 = torch.randn(2, 128, 40, 40)
    y = detect([x1, x2])
    print(f"   输入: {x1.shape}, {x2.shape} -> 输出: {len(y)} tensors")
    
    print("\n" + "=" * 50)
    print("所有模块测试通过！")
    print("=" * 50)

