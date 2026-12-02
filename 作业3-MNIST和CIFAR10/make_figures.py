# -*- coding: utf-8 -*-
"""
生成报告所需的图表：
  1. MNIST 各参数维度的准确率曲线图
  2. MNIST 最优模型混淆矩阵
  3. CIFAR-10 最优模型混淆矩阵
使用 matplotlib，输出 PNG 到 data/figures/ 目录。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

DATA_DIR = 'data'
FIG_DIR = os.path.join(DATA_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


def load_mnist_summary():
    return np.load(os.path.join(DATA_DIR, 'mnist_results_summary.npy'),
                   allow_pickle=True).tolist()


def load_cifar_summary():
    return np.load(os.path.join(DATA_DIR, 'cifar_results_summary.npy'),
                   allow_pickle=True).tolist()


def plot_epoch_curves(results, key, title, fname):
    """绘制具有 acc_list 的实验的逐 epoch 准确率曲线."""
    plt.figure(figsize=(9, 6))
    for r in results:
        if 'acc_list' in r and r['acc_list']:
            plt.plot(range(1, len(r['acc_list']) + 1), r['acc_list'],
                     marker='o', label=r['name'])
    plt.xlabel('Epoch')
    plt.ylabel('测试准确率 (%)')
    plt.title(title)
    plt.legend(fontsize=9, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname), dpi=150)
    plt.close()


def plot_confusion(cm, classes, title, fname, cmap='Blues'):
    plt.figure(figsize=(8, 7))
    im = plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.colorbar(im)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha='right')
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha='center', va='center',
                     color='white' if cm[i, j] > thresh else 'black',
                     fontsize=7)
    plt.ylabel('真实类别')
    plt.xlabel('预测类别')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname), dpi=150)
    plt.close()


def main():
    mnist = load_mnist_summary()

    # 1. 损失函数对比曲线
    plot_epoch_curves(
        [r for r in mnist if r['name'].startswith('损失函数')],
        'loss', 'MNIST: 损失函数对训练的影响 ([784,30,10], eta=3.0)',
        'mnist_loss_curves.png')

    # 2. 节点数对比曲线
    plot_epoch_curves(
        [r for r in mnist if r['name'].startswith('节点数')],
        'nodes', 'MNIST: 隐藏层节点数的影响 (单层, eta=3.0)',
        'mnist_nodes_curves.png')

    # 3. 网络深度对比曲线
    plot_epoch_curves(
        [r for r in mnist if r['name'].startswith('深度')],
        'depth', 'MNIST: 网络深度的影响 (eta=3.0)',
        'mnist_depth_curves.png')

    # 4. 学习率对比曲线
    plot_epoch_curves(
        [r for r in mnist if r['name'].startswith('学习率')],
        'lr', 'MNIST: 学习率的影响 ([784,30,10])',
        'mnist_lr_curves.png')

    # 5. 正则化对比曲线
    plot_epoch_curves(
        [r for r in mnist if r['name'].startswith('正则化')],
        'reg', 'MNIST: 正则化 lmbda 的影响 ([784,100,10], 20 epochs)',
        'mnist_reg_curves.png')

    # 6. 迭代次数对比曲线 (合并到一张, 不同实验 epochs 不同)
    plot_epoch_curves(
        [r for r in mnist if r['name'].startswith('迭代次数')],
        'epochs', 'MNIST: 迭代次数的影响 ([784,30,10])',
        'mnist_epochs_curves.png')

    # 7. 混淆矩阵
    cm_mnist = np.load(os.path.join(DATA_DIR, 'mnist_best_confusion.npy'))
    plot_confusion(cm_mnist, [str(i) for i in range(10)],
                   'MNIST 最优模型混淆矩阵', 'mnist_confusion.png')

    cm_cifar = np.load(os.path.join(DATA_DIR, 'cifar_best_confusion.npy'))
    cifar_classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                     'dog', 'frog', 'horse', 'ship', 'truck']
    plot_confusion(cm_cifar, cifar_classes,
                   'CIFAR-10 最优模型混淆矩阵', 'cifar_confusion.png')

    print("图表生成完成, 输出到:", FIG_DIR)
    for f in os.listdir(FIG_DIR):
        print("  -", f)


if __name__ == '__main__':
    main()
