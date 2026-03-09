import torch
import torch.nn.functional as F
import tensorflow as tf
import numpy as np
from torch import nn
from ecg_model import SparseFocalLoss, SparseFocalLoss_previous


def tf_same_maxpool1d(x, kernel_size=3, stride=2):
    """
    模拟 TensorFlow MaxPooling1D(pool_size=3, strides=2, padding='same') 的行为。

    TF 'same' padding 计算规则：
        pad_total = max(kernel_size - stride, 0) = max(3-2, 0) = 1
        pad_left  = pad_total // 2 = 0
        pad_right = pad_total - pad_left = 1
    即：仅在右侧补一个 -inf（最大池化用 -inf 填充）。

    PyTorch 的 MaxPool1d(padding=1) 是对称补零（左右各1），与 TF 不同！
    """
    # F.pad 格式：(左, 右)，最大池化填充 -inf
    x = F.pad(x, (0, 1), value=float('-inf'))
    return F.max_pool1d(x, kernel_size=kernel_size, stride=stride, padding=0)


def tf_same_avgpool1d(x, kernel_size=3, stride=2):
    """
    模拟 TensorFlow AveragePooling1D(pool_size=3, strides=2, padding='same') 的行为。

    TF 'same' padding 计算规则（输入长度 75）：
        output    = ceil(75 / 2) = 38
        pad_total = max((38-1)*2 + 3 - 75, 0) = 2
        pad_left  = pad_total // 2 = 1
        pad_right = pad_total - pad_left = 1   ← 对称！与 maxpool 不同

    平均池化填充 0，count_include_pad=False 确保不把 padding 0 计入均值分母。
    """
    # ⚠️  必须用内置 padding 参数，不能用 F.pad 手动补零！
    # 原因：F.pad 补的 0 对 avg_pool1d 是"真实数据"，count_include_pad=False 对它无效；
    #       内置 padding 补的位置 PyTorch 能识别，才能正确从分母中排除。
    # 验证：input=75, kernel=3, stride=2, padding=1 → output=floor((75+2-3)/2)+1=38 ✓
    return F.avg_pool1d(x, kernel_size=kernel_size, stride=stride,
                        padding=1, count_include_pad=False)


class ECGCNN(nn.Module):
    """
    与 TensorFlow 原始模型结构完全对齐的 PyTorch 实现。

    修复要点：
        不在 MaxPool1d / AvgPool1d 构造时传入 padding，
        而是在 forward() 中用 tf_same_maxpool1d / tf_same_avgpool1d
        复现 TF 的非对称右补 padding，避免系统性偏移。
    """
    def __init__(self, num_classes=5):
        super(ECGCNN, self).__init__()

        # 卷积层（padding='same' 对 Conv1D 是对称的，PyTorch padding=kernel//2 即可）
        self.conv1 = nn.Conv1d(1,  4,  kernel_size=21, stride=1, padding=10)
        self.conv2 = nn.Conv1d(4,  16, kernel_size=23, stride=1, padding=11)
        self.conv3 = nn.Conv1d(16, 32, kernel_size=25, stride=1, padding=12)
        self.conv4 = nn.Conv1d(32, 64, kernel_size=27, stride=1, padding=13)

        # 全连接层：Flatten(64*38=2432) → Dense(128) → Dropout → Dense(5)
        self.fc1     = nn.Linear(64 * 38, 128)
        self.dropout = nn.Dropout(p=0.2)
        self.fc2     = nn.Linear(128, num_classes)
        self.relu    = nn.ReLU()

    def forward(self, x):
        # x: (batch, 1, 300)
        x = self.relu(self.conv1(x))          # (batch,  4, 300)
        x = tf_same_maxpool1d(x, 3, 2)        # (batch,  4, 150)  ← TF 非对称 padding

        x = self.relu(self.conv2(x))          # (batch, 16, 150)
        x = tf_same_maxpool1d(x, 3, 2)        # (batch, 16,  75)

        x = self.relu(self.conv3(x))          # (batch, 32,  75)
        x = tf_same_avgpool1d(x, 3, 2)        # (batch, 32,  38)

        x = self.relu(self.conv4(x))          # (batch, 64,  38)

        x = x.flatten(start_dim=1)            # (batch, 2432)
        x = self.relu(self.fc1(x))            # (batch, 128)
        x = self.dropout(x)
        x = self.fc2(x)                       # (batch,   5)  ← 原始 logits
        return x


def convert_h5_to_pth(h5_path, pth_path):
    # 1. 加载 TensorFlow 模型
    tf_model = tf.keras.models.load_model(
        filepath=h5_path,
        custom_objects={
            'SparseFocalLoss':          SparseFocalLoss,
            'SparseFocalLoss_previous': SparseFocalLoss_previous,
        }
    )

    # 2. 初始化 PyTorch 模型
    pt_model = ECGCNN()

    # 3. 提取并转换权重
    #    TF Conv1D 权重: (kernel_size, in_channels, out_channels)
    #    PT Conv1d 权重: (out_channels, in_channels, kernel_size)
    tf_layers = [l for l in tf_model.layers
                 if 'conv1d' in l.name or 'dense' in l.name]
    pt_layers = [pt_model.conv1, pt_model.conv2, pt_model.conv3,
                 pt_model.conv4, pt_model.fc1, pt_model.fc2]

    for tf_layer, pt_layer in zip(tf_layers, pt_layers):
        weights = tf_layer.get_weights()
        if not weights:
            continue
        w, b = weights

        if isinstance(pt_layer, nn.Conv1d):
            # (H, I, O) → (O, I, H)
            w = np.transpose(w, (2, 1, 0))

        elif isinstance(pt_layer, nn.Linear):
            if pt_layer is pt_model.fc1:
                # TF Flatten 顺序：(时间, 通道) → 按时间优先展开
                # PT Flatten 顺序：(通道, 时间) → 按通道优先展开
                # 需手动重排使两者对齐：
                #   1. 还原 TF 原始维度  (2432, 128) → (38, 64, 128)
                #   2. 调换时间/通道轴   (38, 64, 128) → (64, 38, 128)
                #   3. 重新展平          (64, 38, 128) → (2432, 128)
                w = w.reshape(38, 64, 128)
                w = np.transpose(w, (1, 0, 2))
                w = w.reshape(-1, 128)

            # 全连接层通用转置 (I, O) → (O, I)
            w = np.transpose(w, (1, 0))

        pt_layer.weight.data = torch.from_numpy(w).float()
        pt_layer.bias.data   = torch.from_numpy(b).float()

    # 4. 保存，字典方式
    torch.save(pt_model.state_dict(), pth_path)
    print(f"转换完成！权重已保存至: {pth_path}")


if __name__ == "__main__":
    convert_h5_to_pth('best_ecg_model.h5', 'best_ecg_model.pth')