# -*- coding: utf-8 -*-
"""从 all_results.json 生成报告图表。"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, 'figures')
os.makedirs(FIG, exist_ok=True)

d = json.load(open(os.path.join(BASE, 'results', 'all_results.json'),
                   encoding='utf-8'))


def plot_history(histories, title, fname, metric='val_acc'):
    plt.figure(figsize=(9, 5.5))
    for label, h in histories.items():
        plt.plot(range(1, len(h[metric]) + 1), h[metric],
                 marker='o', label=label)
    plt.xlabel('Epoch')
    plt.ylabel('验证准确率' if metric == 'val_acc' else '损失')
    plt.title(title)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, fname), dpi=150)
    plt.close()


# 任务1：三个核大小的验证准确率曲线
task1_hist = {f'kernel={k}': d['task1'][k]['history'] for k in ['1', '3', '5']}
plot_history(task1_hist, '任务1：不同卷积核大小的验证准确率（二分类）',
             'task1_kernel.png')

# 任务1：柱状图对比最终测试准确率
plt.figure(figsize=(6, 4.5))
kernels = ['1', '3', '5']
accs = [d['task1'][k]['test_acc'] for k in kernels]
bars = plt.bar(kernels, accs, color=['#4c72b0', '#dd8452', '#55a868'])
for b, a in zip(bars, accs):
    plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
             '%.2f%%' % (a * 100), ha='center', fontsize=11)
plt.ylim(0.8, 0.92)
plt.xlabel('卷积核大小')
plt.ylabel('测试准确率')
plt.title('任务1：卷积核大小 vs 测试准确率')
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'task1_bar.png'), dpi=150)
plt.close()

# 任务2：冻结特征（训练 vs 验证准确率曲线）
h2 = d['task2']['history']
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(h2['train_acc']) + 1), h2['train_acc'],
         marker='o', label='训练集')
plt.plot(range(1, len(h2['val_acc']) + 1), h2['val_acc'],
         marker='s', label='验证集')
plt.xlabel('Epoch')
plt.ylabel('准确率')
plt.title('任务2：冻结卷积层后的训练（二分类，核=3）')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'task2_frozen.png'), dpi=150)
plt.close()

# 任务3：迁移学习
h3 = d['task3']['history']
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(h3['train_acc']) + 1), h3['train_acc'],
         marker='o', label='训练集')
plt.plot(range(1, len(h3['val_acc']) + 1), h3['val_acc'],
         marker='s', label='验证集')
plt.xlabel('Epoch')
plt.ylabel('准确率')
plt.title('任务3：迁移学习（十分类，冻结二分类特征层）')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'task3_transfer.png'), dpi=150)
plt.close()

# 任务4：双卷积层
h4 = d['task4']['history']
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(h4['train_acc']) + 1), h4['train_acc'],
         marker='o', label='训练集')
plt.plot(range(1, len(h4['val_acc']) + 1), h4['val_acc'],
         marker='s', label='验证集')
plt.xlabel('Epoch')
plt.ylabel('准确率')
plt.title('任务4：双卷积层（二分类，核=3）')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'task4_double_conv.png'), dpi=150)
plt.close()

# 任务5：扩展模型 + 混淆矩阵
h5 = d['task5']['history']
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(h5['train_acc']) + 1), h5['train_acc'],
         marker='o', label='训练集')
plt.plot(range(1, len(h5['val_acc']) + 1), h5['val_acc'],
         marker='s', label='验证集')
plt.xlabel('Epoch')
plt.ylabel('准确率')
plt.title('任务5：扩展模型（十分类）')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'task5_extended.png'), dpi=150)
plt.close()

# 任务5混淆矩阵
cm = np.array(d['task5']['confusion_matrix'])
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']
plt.figure(figsize=(8, 7))
im = plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.colorbar(im)
tick_marks = np.arange(10)
plt.xticks(tick_marks, classes, rotation=45, ha='right')
plt.yticks(tick_marks, classes)
thresh = cm.max() / 2.0
for i in range(10):
    for j in range(10):
        plt.text(j, i, str(cm[i, j]), ha='center', va='center',
                 color='white' if cm[i, j] > thresh else 'black', fontsize=7)
plt.ylabel('真实类别')
plt.xlabel('预测类别')
plt.title('任务5：扩展模型混淆矩阵（十分类）')
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'task5_confusion.png'), dpi=150)
plt.close()

# 汇总柱状图：所有任务测试准确率对比
plt.figure(figsize=(9, 5))
labels = ['任务1\n核1', '任务1\n核3', '任务1\n核5', '任务2\n冻结',
          '任务3\n迁移', '任务4\n双卷积', '任务5\n扩展']
vals = [d['task1']['1']['test_acc'], d['task1']['3']['test_acc'],
        d['task1']['5']['test_acc'], d['task2']['test_acc'],
        d['task3']['test_acc'], d['task4']['test_acc'],
        d['task5']['test_acc']]
bars = plt.bar(labels, vals, color='#4c72b0')
for b, a in zip(bars, vals):
    plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
             '%.1f%%' % (a * 100), ha='center', fontsize=9)
plt.ylabel('测试准确率')
plt.title('各任务测试准确率汇总')
plt.ylim(0, 1.0)
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'summary.png'), dpi=150)
plt.close()

print('图表生成完成:')
for f in sorted(os.listdir(FIG)):
    print('  -', f)
