# -*- coding: utf-8 -*-
"""
ecg_model.py  ——  PyTorch 版
原 TensorFlow 实现的完整替换，对外接口与原版保持一致：
  - ECGCNN          ← build_model()
  - SparseFocalLoss   ← SparseFocalLoss（带 alpha 权重）
  - train_one_epoch / evaluate / predict_labels  ← model.fit / evaluate / predict
  - main()            ← 原 main()，训练入口不变
"""

import datetime
import os
import time

import joblib
import numpy as np
import seaborn
import torch
import torch.nn as nn
import torch.optim as optim
import wfdb
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
from tqdm import tqdm

from ecg_reader import denoise


# ─────────────────────────────────────────────
#  全局设备配置（后续改成配置指定的GPU或多块GPU）
# ─────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    print(f"将使用GPU训练或预测: {torch.cuda.get_device_name(0)}")
else:
    print("未检测到GPU，将使用CPU训练或预测")


# ─────────────────────────────────────────────
#  数据加载（逻辑与原版完全一致）
# ─────────────────────────────────────────────

def get_data_set(number, X_data, Y_data):
    """
    读取心电数据和对应标签，并对数据进行小波去噪
    load the ecg data and the corresponding labels, then denoise the data using wavelet transform
    """
    ecg_class_set = ['N', 'A', 'V', 'L', 'R']

    file_path = './mit-bih-arrhythmia-database-1.0.0/' + number
    if not os.path.exists(file_path + '.dat'):
        print(f"警告: 文件 {file_path}.dat 不存在，跳过...")
        return
    else:
        print("loading the ecg data of No." + number)

    # load the ecg data record（读取心电数据记录）
    DL = wfdb.rdrecord(file_path)
    print(DL.sig_name)
    record = wfdb.rdrecord(file_path, channel_names=['III'])
    # INCART数据集的channel_names为: ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    if record is None:
        print(f"警告: {number}.dat的数据读取失败, 跳过...")
        return

    data = record.p_signal.flatten()
    # 小波去噪
    rdata = denoise(data)

    # get the positions of R-wave and the corresponding labels
    annotation = wfdb.rdann(file_path, 'atr')
    r_location = annotation.sample
    r_class = annotation.symbol

    # remove the unstable data at the beginning and the end
    start = 10
    end = 5
    i = start
    j = len(annotation.symbol) - end

    """
    the data with specific labels (N/A/V/L/R) required in this record are selected, and the others are discarded
    X_data: data points of length 300 around the R-wave
    Y_data: convert N/A/V/L/R to 0/1/2/3/4 in order
    因为只选择NAVLR五种心电类型,所以要选出该条记录中所需要的那些带有特定标签的数据,舍弃其余标签的点
    X_data在R波前后截取长度为300的数据点
    Y_data将NAVLR按顺序转换为01234
    """
    while i < j:
        try:
            label = ecg_class_set.index(r_class[i])
            x_train = rdata[r_location[i] - 99:r_location[i] + 201]
            # 长度校验：R波位置靠近边缘时截取长度不足300，需跳过
            if len(x_train) != 300:
                i += 1
                continue
            X_data.append(x_train)
            Y_data.append(label)
            i += 1
        except ValueError:
            i += 1
    return


def load_data(ratio, random_seed):
    """
    load dataset and preprocess / 加载数据集并进行预处理
    返回: X_train, X_test, y_train, y_test (numpy array), scaler
    """
    # # INCART数据集
    # numberSet = ['I01', 'I02', 'I03', 'I04', 'I05', 'I06', 'I07', 'I08', 'I09']
    # for i in range(10, 76):
    #     numberSet.append('I' + str(i))

    # MIT-BIH数据集
    numberSet = ['100', '101', '103', '105', '106', '107', '108', '109', '111', '112', '113', '114', '115',
                 '116', '117', '119', '121', '122', '123', '124', '200', '201', '202', '203', '205', '208',
                 '210', '212', '213', '214', '215', '217', '219', '220', '221', '222', '223', '228', '230',
                 '231', '232', '233', '234']

    data_set = []
    label_set = []
    for n in numberSet:
        get_data_set(n, data_set, label_set)

    print('data_set length ', len(data_set))
    print('label_set length ', len(label_set))
    print('all label class:', wfdb.show_ann_labels())

    data_set = np.array(data_set).reshape(-1, 300)
    label_set = np.array(label_set).reshape(-1)

    print('data_set shape ', data_set.shape)
    print('label_set shape ', label_set.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        data_set, label_set,
        test_size=ratio,
        random_state=random_seed,
        stratify=label_set
    )

    # Z-score 归一化（先 fit 训练集，再 transform 测试集，避免数据泄露）.
    # ECG 信号通道间幅值差异较大，代码在小波去噪后没有归一化，因此在代码中加标准化处理（Z-score 或 min-max）
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler


# ─────────────────────────────────────────────
#  DataLoader 封装
# ─────────────────────────────────────────────

def make_dataloader(X, y, batch_size, shuffle=True):
    """
    numpy array → PyTorch DataLoader
    X: (N, 300)  →  tensor (N, 1, 300)   [PyTorch Conv1d 格式]
    y: (N,)      →  LongTensor
    """
    X_tensor = torch.FloatTensor(X).unsqueeze(1)       # (N, 1, 300)
    y_tensor = torch.LongTensor(y.astype(np.int64))    # (N,)
    dataset = TensorDataset(X_tensor, y_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# ─────────────────────────────────────────────
#  模型定义（对应原版 build_model()）
#
#  各层输出尺寸（省略 batch 维）：
#    输入:         (1, 300)
#    Conv1(k=21):  (4,  300)  MaxPool → (4,  150)
#    Conv2(k=23):  (16, 150)  MaxPool → (16,  75)
#    Conv3(k=25):  (32,  75)  AvgPool → (32,  38)
#    Conv4(k=27):  (64,  38)
#    Flatten:      (2432,)
#    Dense→128, Dropout→Dense→5
# ─────────────────────────────────────────────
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
    # 必须用内置 padding 参数，不能用 F.pad 手动补零！
    # 原因：F.pad 补的 0 对 avg_pool1d 是"真实数据"，count_include_pad=False 对它无效；
    #       内置 padding 补的位置 PyTorch 能识别，才能正确从分母中排除。
    # 验证：input=75, kernel=3, stride=2, padding=1 → output=floor((75+2-3)/2)+1=38 ✓
    return F.avg_pool1d(x, kernel_size=kernel_size, stride=stride,
                        padding=1, count_include_pad=False)


class ECGCNN(nn.Module):
    """
    与 TensorFlow 原始模型结构完全对齐的 PyTorch 实现。

    要点：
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
        """ 
        为什么此处输出原始的logits即可？
        训练的时候：在损失函数里面就做了softmax
        预测的时候：
        Y_test = logits.argmax(dim=1)，只关心哪个位置最大，softmax是单调递增变换，不改变各位置的大小关系，加不加结果完全一样

        只有当需要拿到真实的概率值（比如显示"该心拍有 92.3% 的概率是正常"）时，才需要在推理时手动加：
        with torch.no_grad():
            logits = self.model(X_tensor)
            probs  = F.softmax(logits, dim=-1)   # 这时才需要
            confidence, Y_test = probs.max(dim=1)
            print(f"预测类别: {Y_test}, 置信度: {confidence:.2%}")
        """
        return x




# ─────────────────────────────────────────────
#  Focal Loss（对应原版 SparseFocalLoss）
# ─────────────────────────────────────────────

class SparseFocalLoss(nn.Module):
    """
    多分类 Focal Loss，支持类别权重 alpha。
    对应原版 SparseFocalLoss（带权重版本）。

    参数:
        alpha (list | None): 各类别权重，如 [0.5, 10.0, 1.0, 1.0, 1.0]
        gamma (float):       聚焦参数，默认 2.0
    """

    def __init__(self, alpha=None, gamma=2.0, reduction = 'mean'):
        super(SparseFocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction =  reduction
        if alpha is not None:
            self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits, y_true):
        """
        logits : (batch, num_classes)  未经 softmax 的原始输出
        y_true : (batch,)              整数类别标签
        """

        y_pred = F.softmax(logits, dim=-1) # 损失函数中做了softmax，模型内部就不允许再做softmax了
        epsilon = 1e-7
        y_pred = torch.clamp(y_pred, epsilon, 1.0 - epsilon)

        # 取出每个样本对应真实类别的预测概率 p_t
        p_t = y_pred[torch.arange(len(y_true), device=logits.device), y_true]
        # p_t = y_pred[torch.arange(len(y_true), device=logits.device), y_true.long()]

        ce_loss    = -torch.log(p_t)
        focal_loss = ce_loss * ((1.0 - p_t) ** self.gamma)

        # 应用类别权重 alpha
        if self.alpha is not None:
            alpha_t = self.alpha[y_true]
            # alpha_t = self.alpha[y_true.long()]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
"""

逐点对比如下：

操作         tensorflow                                  pytorch

Softmax:     tf.nn.softmax(y_pred, axis=-1)              F.softmax(logits, dim=-1)
Clip:        tf.clip_by_value(..., ε, 1-ε)               torch.clamp(..., ε, 1-ε)
取p_t:       tf.gather(y_pred, y_true, batch_dims=1)     y_pred[arange(...), y_true]
CE Loss:     -tf.math.log(p_t)                           -torch.log(p_t)
Focal调制:   ce_loss * (1 - p_t) ** gamma                ce_loss * (1 - p_t) ** gamma
Alpha权重:   tf.gather(alpha, y_true)                    self.alpha[y_true]
唯一需要注意的差异：
TF 版本通过 reduction=AUTO 由框架统一做 reduce（通常是 mean），PyTorch 版本显式写了 .mean()——两者效果等价，改写合理。
另外，register_buffer 的使用也很规范，能确保 alpha 随模型一起移到 GPU，这是 TF tf.convert_to_tensor 对应的正确 PyTorch 写法。

"""


# ─────────────────────────────────────────────────
#  训练 / 评估 / 预测辅助函数(哪些需要统一放到GPU上？)
# ─────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个 epoch，返回 (avg_loss, accuracy)"""
    time_start = time.time()
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    # pbar = tqdm(loader, desc="Training", leave=False)

    for X_batch, y_batch in loader:
        # 保证训练流程中所有张量在同一设备（GPU/CPU）上...【输入、标签、模型参数、输出（自动放）、损失（自动放）】
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        correct    += (logits.argmax(dim=1) == y_batch).sum().item()
        total      += len(y_batch)

        # 动态更新进度条右侧的状态信息
        # pbar.set_postfix({
        #     'loss': f"{loss.item():.4f}",
        #     'acc': f"{correct / total:.4f}"
        # })
    time_end = time.time()
    print("本轮训练用时(秒)： ", time_end - time_start)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    """在验证/测试集上评估，返回 (avg_loss, accuracy)"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    # pbar = tqdm(loader, desc="Evaluating", leave=False)

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits  = model(X_batch)
            loss    = criterion(logits, y_batch)

            total_loss += loss.item() * len(y_batch)
            correct    += (logits.argmax(dim=1) == y_batch).sum().item()
            total      += len(y_batch)

    # pbar.set_postfix({'val_loss': f"{loss.item():.4f}"})

    return total_loss / total, correct / total


def predict_labels(model, loader, device):
    """
    返回预测标签 numpy array
    对应原版: np.argmax(model.predict(X_test), axis=-1)
    """
    model.eval()
    all_preds = []
    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device)
            preds   = model(X_batch).argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
    return np.concatenate(all_preds)



def plot_heat_map(y_test, y_pred):
    """混淆矩阵热力图"""
    con_mat = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 6))
    seaborn.heatmap(con_mat, annot=True, fmt='.20g', cmap='Blues')
    plt.ylim(0, 5)
    plt.xlabel('Predicted labels')
    plt.ylabel('True labels')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    plt.show()


def plot_history(train_losses, val_losses, train_accs, val_accs):
    """训练与验证过程的损失曲线与准确率acc"""
    plt.figure(figsize=(12, 6))
    plt.plot(train_accs, label='Train')
    plt.plot(val_accs,   label='Val')
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(loc='upper left')
    plt.savefig('accuracy.png')
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses,   label='Val')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(loc='upper left')
    plt.savefig('loss.png')
    plt.show()


# ─────────────────────────────────────────────
#  主函数（训练入口）
# ─────────────────────────────────────────────

def main():
    project_path    = os.path.dirname(os.path.abspath(__file__))
    current_time    = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir         = os.path.join(project_path, 'logs', current_time)
    last_model_path      = os.path.join(project_path, 'ecg_model.pth')       # 原 ecg_model.h5
    best_model_path = os.path.join(project_path, 'best_ecg_model.pth')  # 原 best_ecg_model.h5
    scaler_path     = os.path.join(project_path, 'ecg_scaler.pkl')

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # ── 训练参数 ──
    NUM_OF_CLASS      = 5
    RATIO_OF_TESTSET  = 0.3  # 测试集占比
    RANDOM_SEED       = 42
    BATCH_SIZE        = 128
    NUM_EPOCHS        = 50
    LR                = 0.00001   # 与原版 Adam learning_rate 一致

    TRAIN_MODE        = False   # 模式设置： True-训练，False-验证
    PRE_TRAIN         = True

    # ── 加载数据 ──
    X_train, X_test, y_train, y_test, scaler = load_data(RATIO_OF_TESTSET, RANDOM_SEED)

    print('X_train shape ', X_train.shape)
    print('X_test shape  ', X_test.shape)
    print('y_train shape ', y_train.shape)
    print('y_test shape  ', y_test.shape)

    # 保存 scaler，供 main.py 推理时加载
    joblib.dump(scaler, scaler_path)
    print(f"Scaler 已保存至: {scaler_path}")

    train_loader = make_dataloader(X_train, y_train, BATCH_SIZE, shuffle=True)
    test_loader  = make_dataloader(X_test,  y_test,  BATCH_SIZE, shuffle=False)
 
    # ── Focal Loss（对应原版 class_weights + SparseFocalLoss 实例化）──
    class_weights = [0.5, 10.0, 1.0, 1.0, 1.0]
    criterion = SparseFocalLoss(alpha=class_weights, gamma=2.0).to(DEVICE)

    # ── 预测模式（选用最优模型）──
    if os.path.exists(best_model_path) and not TRAIN_MODE:
        print('Test mode, import the best trained model and predict....')
        model = ECGCNN(num_classes=NUM_OF_CLASS).to(DEVICE)
        checkpoint = torch.load(best_model_path, map_location=DEVICE)
        # model.load_state_dict(checkpoint['model_state_dict'])
        model.load_state_dict(checkpoint)
        print(f"模型已从 {best_model_path} 加载")

    # ── 训练模式──
    else:
        model = ECGCNN(num_classes=NUM_OF_CLASS).to(DEVICE)

        if os.path.exists(best_model_path) and PRE_TRAIN:
            checkpoint = torch.load(best_model_path, map_location=DEVICE)
            # model.load_state_dict(checkpoint['model_state_dict'])
            model.load_state_dict(checkpoint)
            print(f"已加载预训练权重: {best_model_path}")

        # 打印模型结构（对应原版 model.summary()）
        print(model)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"可训练参数总量: {total_params:,}")

        # 优化器（对应原版 tf.keras.optimizers.Adam）
        optimizer = optim.Adam(model.parameters(), lr=LR)

        # TensorBoard（对应原版 TensorBoard callback）
        writer = SummaryWriter(log_dir=log_dir)

        # ── 训练循环（对应原版 model.fit）──
        train_losses, val_losses = [], []
        train_accs,   val_accs   = [], []
        best_val_loss = float('inf')

        for epoch in range(1, NUM_EPOCHS + 1):
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
            vl_loss, vl_acc = evaluate(model, test_loader, criterion, DEVICE)

            train_losses.append(tr_loss);  val_losses.append(vl_loss)
            train_accs.append(tr_acc);     val_accs.append(vl_acc)

            writer.add_scalars('Loss',     {'train': tr_loss, 'val': vl_loss}, epoch)
            writer.add_scalars('Accuracy', {'train': tr_acc,  'val': vl_acc},  epoch)

            print(f"Epoch {epoch:02d}/{NUM_EPOCHS} "
                  f"| train_loss: {tr_loss:.4f}  train_acc: {tr_acc:.4f} "
                  f"| val_loss: {vl_loss:.4f}  val_acc: {vl_acc:.4f}")

            # 保存最优模型（对应原版 ModelCheckpoint save_best_only=True）
            if vl_loss < best_val_loss:
                best_val_loss = vl_loss
                # torch.save({'model_state_dict': model.state_dict(),
                #             'epoch': epoch,
                #             'val_loss': vl_loss}, best_model_path)

                torch.save(model.state_dict(), best_model_path)
                print(f"  ✓ 最优模型已更新 → {best_model_path}  (val_loss={vl_loss:.4f})")

        writer.close()

        # 保存最后一轮模型（对应原版 model.save）
        # torch.save({'model_state_dict': model.state_dict(),
        #             'epoch': NUM_EPOCHS}, last_model_path)

        torch.save(model.state_dict(), best_model_path)
        print(f"最后一轮模型已保存至: {last_model_path}")
        print(f"最优模型已保存至:     {best_model_path}")

        # 绘制训练曲线（对应原版 plot_history_tf(history)）
        plot_history(train_losses, val_losses, train_accs, val_accs)

    # ── 预测与混淆矩阵（对应原版最后两行）──
    y_pred = predict_labels(model, test_loader, DEVICE)
    plot_heat_map(y_test, y_pred)


if __name__ == '__main__':
    main()
