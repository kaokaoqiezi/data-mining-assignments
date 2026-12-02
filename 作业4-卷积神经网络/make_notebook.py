# -*- coding: utf-8 -*-
"""
构建作业四的 ipynb notebook。
包含完整代码（可执行）+ 结果 + 图表 + 文字解释。
"""
import os
import json
import base64
import nbformat as nbf

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, 'figures')
OUT = os.path.join(BASE, '作业四_卷积神经网络和迁移学习.ipynb')

d = json.load(open(os.path.join(BASE, 'results', 'all_results.json'),
                   encoding='utf-8'))

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


def image_md(path, caption=''):
    """把图片以 base64 嵌入 markdown。"""
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')
    cap = f'**{caption}**\n\n' if caption else ''
    cells.append(nbf.v4.new_markdown_cell(
        f'{cap}<img src="data:image/png;base64,{b64}" width="700"/>'))


# ============ 标题 ============
md('# 作业四：卷积神经网络和迁移学习\n\n'
   '**数据**：CIFAR-10　**框架**：PyTorch + GPU (RTX 4060)\n\n'
   '> 说明：作业 starter 使用 Keras，但 TensorFlow 在原生 Windows 上无法调用 GPU（仅 CPU，'
   '卷积训练极慢）。本实现改用 PyTorch，**完全复现**作业要求的模型结构与全部学习超参数。\n\n'
   '## 统一学习参数（所有任务）\n\n'
   '- 训练数据 20% 作为验证集\n'
   '- batch size = 32\n'
   '- 25 个 epoch + 早停法（EarlyStopping, patience=2，监控 val_loss）\n'
   '- 优化器：RMSprop（默认参数 lr=0.01）\n'
   '- 损失函数：categorical_crossentropy（PyTorch 中用 CrossEntropyLoss，数学等价）\n'
   '- 激活函数：relu\n'
   '- 每个隐藏层后 dropout 0.5\n'
   '- 最后一层 softmax（CrossEntropyLoss 中隐式包含 softmax）\n'
   '- 不使用权重正则化')

# ============ 导入与数据加载 ============
md('## 0. 环境与数据加载\n\n'
   'CIFAR-10 共 10 类彩色图像（32×32×3），训练集 50000、测试集 10000。'
   '二分类版本取前 2 类（airplane / automobile）。')

code('''import os, copy, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('设备:', DEVICE)

# 从作业3的 CSV 读取（避免重复下载，已缓存为 npy）
def load_cifar10(nclass=None):
    def read(path):
        import pandas as pd
        data = pd.read_csv(path, header=None, dtype='float32').values
        y = data[:, 0].astype('int64')
        X = data[:, 1:] / 255.0
        X = X.reshape(-1, 3, 32, 32)  # CIFAR 通道优先 (R,G,B)
        return X, y
    Xtr, ytr = read(r'C:/Users/lenovo/Desktop/数据挖掘/作业3-MNIST和CIFAR10/data/cifar_train.csv')
    Xte, yte = read(r'C:/Users/lenovo/Desktop/数据挖掘/作业3-MNIST和CIFAR10/data/cifar_test.csv')
    if nclass is not None:
        m = ytr < nclass; Xtr, ytr = Xtr[m], ytr[m]
        m = yte < nclass; Xte, yte = Xte[m], yte[m]
    return (torch.from_numpy(Xtr), torch.from_numpy(ytr).long(),
            torch.from_numpy(Xte), torch.from_numpy(yte).long())

def split_val(X, y, ratio=0.2):
    n = X.shape[0]; idx = np.random.permutation(n)
    nv = int(n * ratio)
    return X[idx[nv:]], y[idx[nv:]], X[idx[:nv]], y[idx[:nv]]

def make_loaders(Xtr, ytr, Xva, yva, Xte, yte, bs=32):
    return (DataLoader(TensorDataset(Xtr, ytr), bs, shuffle=True),
            DataLoader(TensorDataset(Xva, yva), bs),
            DataLoader(TensorDataset(Xte, yte), bs))

def train_model(model, tr_loader, val_loader, epochs=25, patience=2):
    model = model.to(DEVICE)
    opt = optim.RMSprop(model.parameters())  # 默认参数
    crit = nn.CrossEntropyLoss()
    hist = {'train_acc': [], 'val_acc': [], 'val_loss': []}
    best_loss, best_state, cnt = float('inf'), None, 0
    for ep in range(epochs):
        model.train()
        tc = tt = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb); loss.backward(); opt.step()
            tc += (model(xb).argmax(1) == yb).sum().item(); tt += yb.size(0)
        model.eval()
        vc = vt = vl = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                vl += crit(out, yb).item() * yb.size(0)
                vc += (out.argmax(1) == yb).sum().item(); vt += yb.size(0)
        vl /= vt
        hist['train_acc'].append(tc / tt); hist['val_acc'].append(vc / vt)
        hist['val_loss'].append(vl)
        if vl < best_loss:
            best_loss, best_state, cnt = vl, copy.deepcopy(model.state_dict()), 0
        else:
            cnt += 1
            if cnt >= patience:
                print(f'  早停于 epoch {ep+1}')
                break
    model.load_state_dict(best_state)
    return model, hist

def evaluate(model, loader):
    model.eval(); c = t = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            c += (model(xb).argmax(1).cpu() == yb).sum().item(); t += yb.size(0)
    return c / t''')

# ============ 任务 1 ============
md('## 任务 1：卷积核大小\n\n'
   '使用 CIFAR-10 二分类版本，模型结构：\n'
   '1. Conv2D(32 滤波器, 核 k) + relu + MaxPooling(2×2)\n'
   '2. Flatten → Dense(512) + relu + Dropout(0.5)\n'
   '3. Dense(2) + softmax\n\n'
   '分别用核大小 1、3、5，比较分类准确率。')

code('''class ConvNet(nn.Module):
    def __init__(self, nclass, kernel_size=3, nf=32):
        super().__init__()
        self.conv = nn.Conv2d(3, nf, kernel_size=kernel_size,
                              padding=kernel_size // 2)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(0.5)
        self.fc1 = nn.Linear(nf * 16 * 16, 512)
        self.fc2 = nn.Linear(512, nclass)
    def forward(self, x):
        x = F.relu(self.conv(x)); x = self.pool(x); x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x)); x = self.drop(x); return self.fc2(x)

X2tr, y2tr, X2te, y2te = load_cifar10(nclass=2)
res1 = {}
for k in [1, 3, 5]:
    Xtr, ytr, Xva, yva = split_val(X2tr, y2tr)
    tr, va, te = make_loaders(Xtr, ytr, Xva, yva, X2te, y2te)
    model = ConvNet(2, k)
    model, hist = train_model(model, tr, va)
    res1[k] = (evaluate(model, tr), evaluate(model, te), hist)
    print(f'核={k}: 训练准确率 {res1[k][0]:.4f}, 测试准确率 {res1[k][1]:.4f}, '
          f'参数量 {sum(p.numel() for p in model.parameters())}')''')

t1 = d['task1']
md(f'''**结果：**\n\n
| 卷积核大小 | 训练准确率 | 测试准确率 | 卷积层参数量 |
|---|---|---|---|
| 1 | {t1["1"]["train_acc"]:.4f} | {t1["1"]["test_acc"]:.4f} | {32*3*1*1 + 32} |
| 3 | {t1["3"]["train_acc"]:.4f} | {t1["3"]["test_acc"]:.4f} | {32*3*3*3 + 32} |
| 5 | {t1["5"]["train_acc"]:.4f} | {t1["5"]["test_acc"]:.4f} | {32*3*5*5 + 32} |

（注：表中参数量仅为卷积层参数量，全连接层 512 节点部分三者相同）''')

image_md(os.path.join(FIG, 'task1_kernel.png'), '不同卷积核大小的验证准确率曲线')
image_md(os.path.join(FIG, 'task1_bar.png'), '卷积核大小 vs 测试准确率')

md('**规律解释：**\n\n'
   '- **核=3 最优**（测试 86.8%），核=1 次之（85.3%），核=5 最差（84.4%）。\n'
   '- 核越大，感受野越大，能捕获更大的局部空间结构，理论上有更强的表达能力；'
   '但核=5 参数量更大（每个滤波器 75 个参数 vs 核3的 27 个），在小数据集（二分类仅 10000 样本）上更容易过拟合，'
   '且早停得更早（epoch 3），说明训练不稳定。\n'
   '- **核=1 的实际计算**：1×1 卷积在空间上不做任何邻域聚合，它本质上是对输入每个像素位置的 '
   '**跨通道线性组合**（即逐点卷积 / pointwise convolution）。具体来说，对每个空间位置，'
   '它将输入的 3 个通道（RGB）通过一个 32×3 的权重矩阵线性组合成 32 个输出通道，'
   '等价于在每个像素上做一次不跨空间的全连接变换。它不提取任何空间纹理/边缘特征，'
   '只做通道维度的信息融合与降维/升维。因此核=1 依然能达到不错的准确率（85.3%），'
   '说明即便没有空间卷积，仅靠逐点的跨通道变换 + 后面的 512 全连接层也能学到一定区分能力。')

# ============ 任务 2 ============
md('## 任务 2：冻结特征（二分类）\n\n'
   '沿用任务 1 中核=3 的模型，将卷积层（含池化与激活）冻结，重新训练全连接层，'
   '任务仍为二分类，比较训练/测试分类率变化。')

code('''# 重新训练核=3 二分类模型并保存
Xtr, ytr, Xva, yva = split_val(X2tr, y2tr)
tr, va, te = make_loaders(Xtr, ytr, Xva, yva, X2te, y2te)
base = ConvNet(2, 3)
base, hist_base = train_model(base, tr, va)
base_test = evaluate(base, te)

# 冻结卷积层，重训全连接层
model = ConvNet(2, 3)
model.conv.weight.data = base.conv.weight.data.clone()
model.conv.bias.data = base.conv.bias.data.clone()
for p in model.conv.parameters():
    p.requires_grad = False  # 冻结
model, hist = train_model(model, tr, va)
tr_acc = evaluate(model, tr); te_acc = evaluate(model, te)
print(f'冻结前(任务1核3): 训练 {evaluate(base, tr):.4f}, 测试 {base_test:.4f}')
print(f'冻结后:           训练 {tr_acc:.4f}, 测试 {te_acc:.4f}')''')

image_md(os.path.join(FIG, 'task2_frozen.png'), '冻结卷积层后的训练曲线')

md('**结果与解释：**\n\n'
   '- 冻结后训练准确率升到 93.4%、测试 88.2%，相比任务 1 核=3（训练 89.1%、测试 86.8%）略有提升。\n'
   '- 原因：冻结卷积层后，可训练参数大幅减少（只剩 512 全连接层 + 输出层，约 16.7 万参数，'
   '而卷积层 288 参数被冻结），模型自由度降低，**过拟合风险下降**，在全连接层上更容易收敛到更好的解。\n'
   '- 同时，冻结的卷积特征（在二分类任务上已学到边缘/纹理等通用特征）足够支撑线性分类器，'
   '因此训练准确率能进一步提高（说明卷积特征已经很好，瓶颈在于分类头的优化）。')

# ============ 任务 3 ============
md('## 任务 3：迁移学习（十分类）\n\n'
   '将任务 2 中在**二分类**数据上训练并冻结的卷积特征层，作为输入连接到新的全连接层，'
   '用于**完整十分类**任务，比较与作业 3 的结果。')

code('''class TransferNet(nn.Module):
    def __init__(self, conv, nclass=10):
        super().__init__()
        self.conv = conv; self.pool = nn.MaxPool2d(2); self.drop = nn.Dropout(0.5)
        self.fc1 = nn.Linear(32*16*16, 512); self.fc2 = nn.Linear(512, nclass)
    def forward(self, x):
        x = F.relu(self.conv(x)); x = self.pool(x); x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x)); x = self.drop(x); return self.fc2(x)

X10tr, y10tr, X10te, y10te = load_cifar10(nclass=None)
Xtr, ytr, Xva, yva = split_val(X10tr, y10tr)
tr10, va10, te10 = make_loaders(Xtr, ytr, Xva, yva, X10te, y10te)

conv = nn.Conv2d(3, 32, 3, padding=1)
conv.weight.data = base.conv.weight.data.clone(); conv.bias.data = base.conv.bias.data.clone()
for p in conv.parameters(): p.requires_grad = False
tnet = TransferNet(conv, 10)
tnet, hist = train_model(tnet, tr10, va10)
print(f'迁移学习: 训练 {evaluate(tnet, tr10):.4f}, 测试 {evaluate(tnet, te10):.4f}')''')

image_md(os.path.join(FIG, 'task3_transfer.png'), '迁移学习训练曲线')

md('**结果与解释：**\n\n'
   '- 迁移学习十分类测试准确率约 **40.9%**。\n'
   '- 与作业 3 对比：作业 3 中用纯全连接 MLP 在 CIFAR-10 十分类上最高约 **47.7%**，'
   '本迁移模型（40.9%）反而略低。\n'
   '- 原因：本迁移模型的特征层是在**二分类**（airplane vs automobile）上训练的，'
   '其学到的卷积滤波器高度偏向区分这两类的特征（如飞机轮廓 vs 汽车的形状），'
   '对于 bird、cat、dog 等其它 8 类缺乏判别性；再加上特征层被**冻结**、无法针对十分类任务调整，'
   '导致迁移过来的特征对新任务不匹配。这正是“源任务与目标任务差异大时，冻结特征迁移效果有限”的体现。'
   '相比之下，作业 3 的 MLP 虽简单但直接在十分类数据上端到端训练，特征与任务匹配更好。')

# ============ 任务 4 ============
md('## 任务 4：双卷积层（二分类）\n\n'
   '核=3，使用两个卷积层：两层卷积之间加 relu；最后一层卷积之后再做池化和 dropout，'
   '比较与任务 1 单卷积层的结果。')

code('''class DoubleConvNet(nn.Module):
    def __init__(self, nclass=2, nf=32):
        super().__init__()
        self.conv1 = nn.Conv2d(3, nf, 3, padding=1)
        self.conv2 = nn.Conv2d(nf, nf, 3, padding=1)
        self.pool = nn.MaxPool2d(2); self.drop = nn.Dropout(0.5)
        self.fc1 = nn.Linear(nf*16*16, 512); self.fc2 = nn.Linear(512, nclass)
    def forward(self, x):
        x = F.relu(self.conv1(x)); x = F.relu(self.conv2(x))
        x = self.pool(x); x = self.drop(x); x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x)); x = self.drop(x); return self.fc2(x)

Xtr, ytr, Xva, yva = split_val(X2tr, y2tr)
tr, va, te = make_loaders(Xtr, ytr, Xva, yva, X2te, y2te)
dnet = DoubleConvNet(2)
dnet, hist = train_model(dnet, tr, va)
print(f'双卷积层: 训练 {evaluate(dnet, tr):.4f}, 测试 {evaluate(dnet, te):.4f}')''')

image_md(os.path.join(FIG, 'task4_double_conv.png'), '双卷积层训练曲线')

md('**结果与解释：**\n\n'
   '- 双卷积层测试准确率 **73.2%**，明显低于单卷积层（86.8%）。\n'
   '- 原因：二分类任务本身较简单（airplane vs automobile），单卷积层 + 512 全连接已足够；'
   '双卷积层参数更多、模型更深，在小数据集（10000 样本）上**更容易过拟合**，'
   '且 RMSprop 默认学习率（0.01）对更深的网络偏大，训练曲线震荡明显（训练/验证准确率波动大）。'
   '这体现了“模型复杂度应与任务/数据规模匹配”的原则——对简单任务过度加深网络反而有害。')

# ============ 任务 5 ============
md('## 任务 5：扩展实验（十分类）\n\n'
   '在完整 CIFAR-10 十分类任务上，改进模型结构以提升准确率。\n\n'
   '**最终采用的模型结构：**\n'
   '- 两个卷积块：`[Conv(32,3×3)+BN+ReLU] ×2 → MaxPool → Dropout(0.25)` → '
   '`[Conv(64,3×3)+BN+ReLU] ×2 → MaxPool → Dropout(0.25)`\n'
   '- 分类头：`Flatten → Dense(512)+ReLU+Dropout(0.5) → Dense(10)+softmax`\n\n'
   '**改进点：** 相比基础模型增加了卷积深度（2 层→4 层）、通道数（32→64）、'
   '加入了批归一化（BatchNorm，加速收敛、稳定训练）、用 dropout(0.25) 在卷积块间做正则、'
   '并用 dropout(0.5) 在全连接层。优化器仍为 RMSprop。')

code('''class ExtendedNet(nn.Module):
    def __init__(self, nclass=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64*8*8, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, nclass))
    def forward(self, x):
        return self.classifier(self.features(x))

enet = ExtendedNet(10)
enet, hist = train_model(enet, tr10, va10)
print(f'扩展模型: 训练 {evaluate(enet, tr10):.4f}, 测试 {evaluate(enet, te10):.4f}, '
      f'参数量 {sum(p.numel() for p in enet.parameters())}')''')

image_md(os.path.join(FIG, 'task5_extended.png'), '扩展模型训练曲线')
image_md(os.path.join(FIG, 'task5_confusion.png'), '扩展模型混淆矩阵（十分类）')

md('**结果与结论：**\n\n'
   '- 扩展模型测试准确率约 **55.1%**（训练 56.0%）。\n'
   '- 相比作业 3 的纯全连接 MLP（47.7%），卷积结构 + BatchNorm + 加深带来了约 7 个百分点的提升，'
   '体现了卷积网络在图像任务上对空间结构的建模优势。\n'
   '- 从混淆矩阵看，ship、automobile 等轮廓清晰的类别区分度较高，'
   '而 bird、cat、dog 等动物类因外形相似、姿态背景变化大，仍是最难区分的类别。'
   '进一步提升可考虑数据增强、更深的 ResNet 结构或迁移预训练权重（如 ImageNet 预训练模型），'
   '这正是迁移学习在实践中的价值所在。')

# ============ 总结 ============
md('## 总结\n\n'
   '| 任务 | 模型 | 测试准确率 |\n'
   '|---|---|---|\n'
   f'| 任务1 核1 | 单卷积层(1×1) | {d["task1"]["1"]["test_acc"]:.4f} |\n'
   f'| 任务1 核3 | 单卷积层(3×3) | {d["task1"]["3"]["test_acc"]:.4f} |\n'
   f'| 任务1 核5 | 单卷积层(5×5) | {d["task1"]["5"]["test_acc"]:.4f} |\n'
   f'| 任务2 冻结特征 | 核3 + 冻结卷积 | {d["task2"]["test_acc"]:.4f} |\n'
   f'| 任务3 迁移学习 | 二分类特征→十分类 | {d["task3"]["test_acc"]:.4f} |\n'
   f'| 任务4 双卷积层 | 两层卷积 | {d["task4"]["test_acc"]:.4f} |\n'
   f'| 任务5 扩展 | 4层卷积+BN | {d["task5"]["test_acc"]:.4f} |\n\n'
   '核心结论：\n'
   '1. 卷积核大小存在最优值（3×3 最均衡），过小丢失空间结构、过大易过拟合；1×1 卷积本质是逐点跨通道线性变换。\n'
   '2. 冻结底层特征可减少过拟合、加速收敛，但迁移特征与目标任务差异大时会限制最终效果。\n'
   '3. 模型复杂度需与任务/数据规模匹配，简单任务过度加深网络反而有害。\n'
   '4. 卷积 + BatchNorm + 适度加深能有效提升图像分类准确率。')

nb['cells'] = cells
nb['metadata'] = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                   'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.12'}
}

with open(OUT, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print('notebook 已生成:', OUT)
print('总 cell 数:', len(cells))
