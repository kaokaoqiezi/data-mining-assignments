# -*- coding: utf-8 -*-
"""
作业四：卷积神经网络和迁移学习（PyTorch + GPU 实现）

说明：作业 starter 使用 Keras，但 TensorFlow 在原生 Windows 上无法调用 GPU，
本实现使用 PyTorch 完全复现作业要求的模型结构与全部学习超参数：

  学习参数（所有任务，除非另有说明）：
    - 训练数据 20% 作为验证集
    - batch size = 32
    - 25 个 epoch，早停 patience=2
    - 优化器 RMSprop（默认参数）
    - 损失 categorical_crossentropy（PyTorch 用 CrossEntropyLoss，等价）
    - 激活 relu
    - 每个隐藏层后 dropout 0.5
    - 最后一层 softmax
    - 无权重正则化

任务：
  1. 卷积核大小（二分类，核 1/3/5）
  2. 冻结特征（二分类，冻结卷积层重训全连接层）
  3. 迁移学习（十分类，用二分类训练的冻结特征层）
  4. 双卷积层（二分类）
  5. 扩展实验（十分类，自由改进）
"""
import os
import json
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
import torchvision
import torchvision.transforms as transforms

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('使用设备:', DEVICE)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(OUT_DIR, 'results')
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

ALL_RESULTS = {}

# ============================================================
# 数据加载
# ============================================================
# 从作业3提供的 CSV 读取完整 CIFAR-10 数据（避免重复下载）
# CSV 格式：第一列为标签(0-9)，其余 3072 列为像素（R/G/B 平面各 32x32）
CIFAR_CSV_TRAIN = (r'C:/Users/lenovo/Desktop/数据挖掘/'
                   '作业3-MNIST和CIFAR10/data/cifar_train.csv')
CIFAR_CSV_TEST = (r'C:/Users/lenovo/Desktop/数据挖掘/'
                  '作业3-MNIST和CIFAR10/data/cifar_test.csv')


def load_cifar10(nclass=None):
    """从 CSV 加载 CIFAR-10（用 numpy 缓存加速）。nclass 为 None 时用全部 10 类。

    像素排列：CIFAR-10 原始顺序为 [R 1024][G 1024][B 1024]（通道优先），
    reshape 成 (N, 3, 32, 32) 即满足 PyTorch 通道在前的输入要求。
    """
    def read_csv(path, cache_x, cache_y):
        if os.path.exists(cache_x) and os.path.exists(cache_y):
            return np.load(cache_x), np.load(cache_y)
        print('  读取 CSV: %s ...' % os.path.basename(path))
        import pandas as pd
        data = pd.read_csv(path, header=None, dtype='float32').values
        y = data[:, 0].astype('int64')
        X = data[:, 1:] / 255.0
        X = X.reshape(-1, 3, 32, 32)  # 通道优先 (R,G,B) -> (N,3,32,32)
        np.save(cache_x, X)
        np.save(cache_y, y)
        return X, y

    cache_tr = os.path.join(RESULT_DIR, 'cifar_train_X.npy')
    cache_te = os.path.join(RESULT_DIR, 'cifar_test_X.npy')
    X_train, y_train = read_csv(CIFAR_CSV_TRAIN, cache_tr,
                                os.path.join(RESULT_DIR, 'cifar_train_y.npy'))
    X_test, y_test = read_csv(CIFAR_CSV_TEST, cache_te,
                              os.path.join(RESULT_DIR, 'cifar_test_y.npy'))

    if nclass is not None:
        tr_mask = y_train < nclass
        te_mask = y_test < nclass
        X_train, y_train = X_train[tr_mask], y_train[tr_mask]
        X_test, y_test = X_test[te_mask], y_test[te_mask]

    return (torch.from_numpy(X_train), torch.from_numpy(y_train).long(),
            torch.from_numpy(X_test), torch.from_numpy(y_test).long())


def split_val(X, y, val_ratio=0.2):
    """划分 20% 验证集。"""
    n = X.shape[0]
    idx = np.random.permutation(n)
    n_val = int(n * val_ratio)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    return (X[tr_idx], y[tr_idx], X[val_idx], y[val_idx])


def make_loaders(X_tr, y_tr, X_val, y_val, X_te, y_te, batch_size=32):
    tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size,
                           shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size,
                            shuffle=False)
    te_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=batch_size,
                           shuffle=False)
    return tr_loader, val_loader, te_loader


# ============================================================
# 训练框架（早停 patience=2）
# ============================================================
def train_model(model, tr_loader, val_loader, epochs=25, lr=None,
                optimizer_name='rmsprop', patience=2, verbose=True):
    model = model.to(DEVICE)
    if optimizer_name == 'rmsprop':
        optimizer = optim.RMSprop(model.parameters())  # 默认 lr=0.01
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [],
               'val_acc': []}
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    stopped_epoch = epochs

    for epoch in range(epochs):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * xb.size(0)
            tr_correct += (out.argmax(1) == yb).sum().item()
            tr_total += xb.size(0)

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                loss = criterion(out, yb)
                val_loss += loss.item() * xb.size(0)
                val_correct += (out.argmax(1) == yb).sum().item()
                val_total += xb.size(0)

        tr_loss /= tr_total
        val_loss /= val_total
        tr_acc = tr_correct / tr_total
        val_acc = val_correct / val_total
        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if verbose:
            print('  Epoch %d/%d  train_loss %.4f  train_acc %.4f  '
                  'val_loss %.4f  val_acc %.4f'
                  % (epoch + 1, epochs, tr_loss, tr_acc, val_loss, val_acc))

        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                stopped_epoch = epoch + 1
                if verbose:
                    print('  早停于 epoch %d (val_loss 连续 %d 轮未改善)'
                          % (stopped_epoch, patience))
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history['stopped_epoch'] = stopped_epoch
    return model, history


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            correct += (out.argmax(1) == yb).sum().item()
            total += xb.size(0)
    return correct / total


def confusion_matrix(model, loader, nclass):
    model.eval()
    cm = np.zeros((nclass, nclass), dtype=int)
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb).argmax(1).cpu().numpy()
            yb = yb.cpu().numpy()
            for t, p in zip(yb, pred):
                cm[t, p] += 1
    return cm


# ============================================================
# 模型定义
# ============================================================
class ConvNet(nn.Module):
    """任务1/2/3 的模型：
    conv(kernel, 32 filters) + relu + maxpool(2) -> flatten
    -> dense(512) + relu + dropout(0.5) -> dense(nclass) + softmax
    """

    def __init__(self, nclass, kernel_size=3, n_filters=32):
        super().__init__()
        self.conv = nn.Conv2d(3, n_filters, kernel_size=kernel_size,
                              padding=kernel_size // 2)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        # 卷积+池化后尺寸 16x16
        self.fc1 = nn.Linear(n_filters * 16 * 16, 512)
        self.fc2 = nn.Linear(512, nclass)

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)  # softmax 在 CrossEntropyLoss 中隐式包含
        return x

    def freeze_conv(self, freeze=True):
        """冻结/解冻卷积层。"""
        for p in self.conv.parameters():
            p.requires_grad = not freeze


class DoubleConvNet(nn.Module):
    """任务4 的双卷积层模型：
    conv1 + relu + conv2 + relu + maxpool + dropout -> flatten
    -> dense(512) + relu + dropout -> dense(2)
    """

    def __init__(self, nclass, kernel_size=3, n_filters=32):
        super().__init__()
        self.conv1 = nn.Conv2d(3, n_filters, kernel_size=kernel_size,
                               padding=kernel_size // 2)
        self.conv2 = nn.Conv2d(n_filters, n_filters, kernel_size=kernel_size,
                               padding=kernel_size // 2)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(n_filters * 16 * 16, 512)
        self.fc2 = nn.Linear(512, nclass)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = self.dropout(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class ExtendedNet(nn.Module):
    """任务5 的扩展模型（十分类）：
    加深卷积、增加全连接层、使用 batch norm 等改进。
    """

    def __init__(self, nclass=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, nclass),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def main():
    print('=' * 70)
    print('加载 CIFAR-10 数据 ...')
    X10_tr, y10_tr, X10_te, y10_te = load_cifar10(nclass=None)  # 10 类
    X2_tr, y2_tr, X2_te, y2_te = load_cifar10(nclass=2)          # 二分类
    print('十分类训练集:', X10_tr.shape, '二分类训练集:', X2_tr.shape)

    # ============================================================
    # 任务 1：卷积核大小（二分类）
    # ============================================================
    print('\n' + '=' * 70)
    print('任务 1：卷积核大小对比（二分类）')
    print('=' * 70)
    task1 = {}
    for ksize in [1, 3, 5]:
        print('\n--- 卷积核大小 = %d ---' % ksize)
        X_tr, y_tr, X_val, y_val = split_val(X2_tr, y2_tr)
        tr_loader, val_loader, te_loader = make_loaders(
            X_tr, y_tr, X_val, y_val, X2_te, y2_te)
        model = ConvNet(nclass=2, kernel_size=ksize)
        t0 = time.time()
        model, history = train_model(model, tr_loader, val_loader)
        tr_acc = evaluate(model, tr_loader)
        te_acc = evaluate(model, te_loader)
        elapsed = time.time() - t0
        print('  核 %d: 训练集准确率 %.4f, 测试集准确率 %.4f (%.1f s)'
              % (ksize, tr_acc, te_acc, elapsed))
        task1[str(ksize)] = {
            'train_acc': tr_acc, 'test_acc': te_acc,
            'stopped_epoch': history['stopped_epoch'],
            'history': {k: [float(v) for v in val]
                        for k, val in history.items()
                        if k != 'stopped_epoch'},
            'params': sum(p.numel() for p in model.parameters()),
        }
    ALL_RESULTS['task1'] = task1

    # 保存任务1的最优核（3）的模型参数供任务2/3使用
    # 重新训练一个核=3 的模型并保存
    print('\n[准备] 训练并保存 核=3 二分类模型（用于任务2/3）...')
    X_tr, y_tr, X_val, y_val = split_val(X2_tr, y2_tr)
    tr_loader, val_loader, te_loader = make_loaders(
        X_tr, y_tr, X_val, y_val, X2_te, y2_te)
    base_model = ConvNet(nclass=2, kernel_size=3)
    base_model, base_history = train_model(base_model, tr_loader, val_loader)
    torch.save(base_model.state_dict(),
               os.path.join(RESULT_DIR, 'task1_k3_binary.pt'))
    print('  已保存, 测试准确率 %.4f' % evaluate(base_model, te_loader))

    # ============================================================
    # 任务 2：冻结特征（二分类）
    # ============================================================
    print('\n' + '=' * 70)
    print('任务 2：冻结特征（二分类，核=3）')
    print('=' * 70)
    # 冻结卷积层，重新初始化并训练全连接层
    model = ConvNet(nclass=2, kernel_size=3)
    model.load_state_dict(torch.load(
        os.path.join(RESULT_DIR, 'task1_k3_binary.pt')))
    model.freeze_conv(True)  # 冻结卷积层
    # 重新初始化全连接层
    def init_fc(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    model.fc1.apply(init_fc)
    model.fc2.apply(init_fc)

    t0 = time.time()
    model, history = train_model(model, tr_loader, val_loader)
    tr_acc = evaluate(model, tr_loader)
    te_acc = evaluate(model, te_loader)
    print('  冻结后: 训练集准确率 %.4f, 测试集准确率 %.4f (%.1f s)'
          % (tr_acc, te_acc, time.time() - t0))
    ALL_RESULTS['task2'] = {
        'train_acc': tr_acc, 'test_acc': te_acc,
        'stopped_epoch': history['stopped_epoch'],
        'history': {k: [float(v) for v in val]
                    for k, val in history.items()
                    if k != 'stopped_epoch'},
        'task1_baseline': task1['3'],
    }

    # ============================================================
    # 任务 3：迁移学习（十分类，冻结二分类特征层）
    # ============================================================
    print('\n' + '=' * 70)
    print('任务 3：迁移学习（十分类，冻结二分类训练的特征层）')
    print('=' * 70)
    # 用二分类训练的卷积核作为冻结特征层，接新全连接层做十分类
    class TransferNet(nn.Module):
        def __init__(self, base_conv, nclass=10):
            super().__init__()
            self.conv = base_conv  # 冻结
            self.pool = nn.MaxPool2d(2, 2)
            self.dropout = nn.Dropout(0.5)
            self.fc1 = nn.Linear(32 * 16 * 16, 512)
            self.fc2 = nn.Linear(512, nclass)

        def forward(self, x):
            x = F.relu(self.conv(x))
            x = self.pool(x)
            x = torch.flatten(x, 1)
            x = F.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc2(x)
            return x

    base_conv = nn.Conv2d(3, 32, kernel_size=3, padding=1)
    # 从二分类模型复制卷积核权重
    base_model_cp = ConvNet(nclass=2, kernel_size=3)
    base_model_cp.load_state_dict(torch.load(
        os.path.join(RESULT_DIR, 'task1_k3_binary.pt')))
    base_conv.load_state_dict({'weight': base_model_cp.conv.weight.data,
                               'bias': base_model_cp.conv.bias.data})
    for p in base_conv.parameters():
        p.requires_grad = False  # 冻结特征层

    transfer_model = TransferNet(base_conv, nclass=10)

    X_tr10, y_tr10, X_val10, y_val10 = split_val(X10_tr, y10_tr)
    tr_loader10, val_loader10, te_loader10 = make_loaders(
        X_tr10, y_tr10, X_val10, y_val10, X10_te, y10_te)

    t0 = time.time()
    transfer_model, history = train_model(transfer_model, tr_loader10,
                                          val_loader10)
    tr_acc = evaluate(transfer_model, tr_loader10)
    te_acc = evaluate(transfer_model, te_loader10)
    print('  迁移学习: 训练集准确率 %.4f, 测试集准确率 %.4f (%.1f s)'
          % (tr_acc, te_acc, time.time() - t0))
    ALL_RESULTS['task3'] = {
        'train_acc': tr_acc, 'test_acc': te_acc,
        'stopped_epoch': history['stopped_epoch'],
        'history': {k: [float(v) for v in val]
                    for k, val in history.items()
                    if k != 'stopped_epoch'},
    }

    # ============================================================
    # 任务 4：双卷积层（二分类）
    # ============================================================
    print('\n' + '=' * 70)
    print('任务 4：双卷积层（二分类，核=3）')
    print('=' * 70)
    model = DoubleConvNet(nclass=2, kernel_size=3)
    t0 = time.time()
    model, history = train_model(model, tr_loader, val_loader)
    tr_acc = evaluate(model, tr_loader)
    te_acc = evaluate(model, te_loader)
    print('  双卷积层: 训练集准确率 %.4f, 测试集准确率 %.4f (%.1f s)'
          % (tr_acc, te_acc, time.time() - t0))
    ALL_RESULTS['task4'] = {
        'train_acc': tr_acc, 'test_acc': te_acc,
        'stopped_epoch': history['stopped_epoch'],
        'history': {k: [float(v) for v in val]
                    for k, val in history.items()
                    if k != 'stopped_epoch'},
        'task1_k3': task1['3'],
    }

    # ============================================================
    # 任务 5：扩展实验（十分类）
    # ============================================================
    print('\n' + '=' * 70)
    print('任务 5：扩展实验（十分类）')
    print('=' * 70)
    model = ExtendedNet(nclass=10)
    t0 = time.time()
    model, history = train_model(model, tr_loader10, val_loader10)
    tr_acc = evaluate(model, tr_loader10)
    te_acc = evaluate(model, te_loader10)
    cm = confusion_matrix(model, te_loader10, 10)
    print('  扩展模型: 训练集准确率 %.4f, 测试集准确率 %.4f (%.1f s)'
          % (tr_acc, te_acc, time.time() - t0))
    ALL_RESULTS['task5'] = {
        'train_acc': tr_acc, 'test_acc': te_acc,
        'stopped_epoch': history['stopped_epoch'],
        'history': {k: [float(v) for v in val]
                    for k, val in history.items()
                    if k != 'stopped_epoch'},
        'confusion_matrix': cm.tolist(),
        'params': sum(p.numel() for p in model.parameters()),
    }

    # 保存全部结果
    with open(os.path.join(RESULT_DIR, 'all_results.json'), 'w',
              encoding='utf-8') as f:
        json.dump(ALL_RESULTS, f, ensure_ascii=False, indent=2)
    print('\n全部结果已保存到 results/all_results.json')


if __name__ == '__main__':
    main()
