# -*- coding: utf-8 -*-
"""
作业四：卷积神经网络和迁移学习 —— 任务1：卷积核大小
使用 CIFAR-10 二分类版本，比较卷积核大小 1/3/5 的分类准确率。

学习参数（按作业要求）：
  - 20% 训练数据作为验证集
  - batch size = 32
  - 25 个 epoch，早停 patience=2
  - RMSprop（默认参数）
  - categorical_crossentropy 损失
  - relu 激活
  - 每个隐藏层后 dropout 0.5
  - 最后一层 softmax
  - 无权重正则化
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Activation
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

# 中文绘图字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 0. 加载 CIFAR-10 数据（二分类版本，取前 2 类）
# ============================================================
def load_binary_cifar10():
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    y_train = y_train.reshape(-1)
    y_test = y_test.reshape(-1)

    # 二分类：只保留标签 0 和 1（airplane / automobile）
    nclass = 2
    train_mask = y_train < nclass
    test_mask = y_test < nclass
    X_train, y_train = X_train[train_mask], y_train[train_mask]
    X_test, y_test = X_test[test_mask], y_test[test_mask]

    Y_train = to_categorical(y_train, nclass)
    Y_test = to_categorical(y_test, nclass)
    return X_train, Y_train, X_test, Y_test


def build_model(kernel_size):
    """按作业要求构建模型：conv+maxpool(relu) -> 512 dense(dropout 0.5) -> softmax"""
    model = Sequential()
    # (1) 2D 卷积层 + 2x2 最大池化, relu
    model.add(Conv2D(32, (kernel_size, kernel_size), padding='same',
                     input_shape=(32, 32, 3)))
    model.add(Activation('relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    # (2) 展平 + 512 全连接隐藏层 + relu + dropout 0.5
    model.add(Flatten())
    model.add(Dense(512))
    model.add(Activation('relu'))
    model.add(Dropout(0.5))
    # (3) 输出层 softmax
    model.add(Dense(2))
    model.add(Activation('softmax'))

    model.compile(optimizer=RMSprop(),          # RMSprop 默认参数
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def main():
    print("=" * 70)
    print("任务1：卷积核大小 (kernel size = 1 / 3 / 5) 对比")
    print("=" * 70)

    # 加载数据
    print("\n加载 CIFAR-10 二分类数据 ...")
    X_train, Y_train, X_test, Y_test = load_binary_cifar10()
    print("训练集: %s, 测试集: %s" % (X_train.shape, X_test.shape))

    # 从训练集划分 20% 作为验证集
    n = X_train.shape[0]
    idx = np.random.permutation(n)
    n_val = int(0.2 * n)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    X_val, Y_val = X_train[val_idx], Y_train[val_idx]
    X_tr, Y_tr = X_train[train_idx], Y_train[train_idx]
    print("训练 %d, 验证 %d (20%%)" % (len(train_idx), len(val_idx)))

    # 早停回调
    early_stop = EarlyStopping(monitor='val_loss', patience=2,
                               restore_best_weights=True, verbose=1)

    results = {}
    history_dict = {}

    for ksize in [1, 3, 5]:
        print("\n" + "#" * 70)
        print("# 卷积核大小 = %d" % ksize)
        print("#" * 70)
        model = build_model(ksize)
        print("模型参数量: %d" % model.count_params())

        t0 = time.time()
        history = model.fit(
            X_tr, Y_tr,
            batch_size=32,
            epochs=25,
            validation_data=(X_val, Y_val),
            callbacks=[early_stop],
            verbose=1)
        elapsed = time.time() - t0

        # 测试集评估
        loss, acc = model.evaluate(X_test, Y_test, verbose=0)
        results[ksize] = acc
        history_dict[ksize] = history.history
        print("==> 卷积核 %d: 测试准确率 %.4f (耗时 %.1f s)"
              % (ksize, acc, elapsed))

    # 汇总
    print("\n" + "=" * 70)
    print("卷积核大小对比汇总")
    print("=" * 70)
    for k in [1, 3, 5]:
        print("  卷积核 %d : 测试准确率 %.4f" % (k, results[k]))

    # 绘制准确率曲线
    plt.figure(figsize=(10, 5))
    for k in [1, 3, 5]:
        h = history_dict[k]
        plt.plot(range(1, len(h['val_accuracy']) + 1), h['val_accuracy'],
                 marker='o', label='kernel=%d (验证)' % k)
    plt.xlabel('Epoch')
    plt.ylabel('准确率')
    plt.title('不同卷积核大小的验证准确率')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('kernel_size_comparison.png', dpi=150)
    print("\n图表已保存: kernel_size_comparison.png")

    # 保存结果
    np.save('kernel_size_results.npy', results)


if __name__ == '__main__':
    main()
