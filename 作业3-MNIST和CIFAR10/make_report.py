# -*- coding: utf-8 -*-
"""
作业三：探索神经网络 —— 问题回答文档（PDF）
只聚焦于回答作业提出的几个问题，简洁直接。
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_CENTER

pdfmetrics.registerFont(TTFont('SimHei', 'C:/Windows/Fonts/simhei.ttf'))

BASE = 'C:/Users/lenovo/Desktop/数据挖掘/作业3-MNIST和CIFAR10'

title_style = ParagraphStyle('title', fontName='SimHei', fontSize=18,
                             leading=26, alignment=TA_CENTER,
                             textColor=colors.HexColor('#1a1a1a'))
subtitle = ParagraphStyle('subtitle', fontName='SimHei', fontSize=11,
                          leading=16, alignment=TA_CENTER,
                          textColor=colors.HexColor('#666666'))
q = ParagraphStyle('q', fontName='SimHei', fontSize=12.5, leading=19,
                   spaceBefore=14, spaceAfter=5,
                   textColor=colors.HexColor('#1f4e79'))
a = ParagraphStyle('a', fontName='SimHei', fontSize=10.5, leading=18,
                   spaceAfter=4, firstLineIndent=22)


def build():
    out = os.path.join(BASE, '作业三_探索神经网络_问题回答.pdf')
    doc = SimpleDocTemplate(out, pagesize=A4,
                            leftMargin=2.4*cm, rightMargin=2.4*cm,
                            topMargin=2.2*cm, bottomMargin=2.2*cm)
    story = []

    story.append(Paragraph('作业三：探索神经网络 —— 问题回答', title_style))
    story.append(Spacer(1, 6))
    story.append(Paragraph('（MNIST 与 CIFAR-10 数据集）', subtitle))
    story.append(Spacer(1, 6))

    def Q(text):
        story.append(Paragraph(text, q))

    def A(text):
        story.append(Paragraph(text, a))

    Q('问题 1：哪些参数组合得到最佳模型？')
    A('MNIST：单隐藏层结构 [784, 100, 10]（输入 784 维、隐藏层 100 个节点、'
      '输出 10 类），交叉熵损失，学习率 η=3.0，L2 正则化系数 λ=1.0，'
      '训练 20 个 epoch，得到最高测试准确率 95.88%。')
    A('CIFAR-10：三层隐藏结构 [100, 50, 25]，ReLU 激活函数，Adam 优化器，'
      '初始学习率 η=1e-3，训练 20 次迭代，得到最高测试准确率 47.70%。')

    Q('问题 2：最高准确率是多少？')
    A('MNIST 最高测试准确率为 95.88%；CIFAR-10 最高测试准确率为 47.70%。'
      'CIFAR-10 因采用纯全连接网络（未使用卷积结构）、且彩色图像背景复杂，'
      '准确率明显偏低，这是正常现象。')

    Q('问题 3：损失函数的选择对结果有何影响？')
    A('在 MNIST 上，二次损失（Quadratic Cost）与交叉熵（Cross-Entropy）的最终'
      '准确率接近（95.70% 对 94.25%）。区别在于：交叉熵损失与 sigmoid 输出层配合时，'
      '其误差项中不含 sigmoid 的导数 σ′(z)，能够避免输出接近 0 或 1 时神经元饱和'
      '导致的学习缓慢，因而收敛更平稳、对初始化和学习率更鲁棒，是分类任务中更'
      '推荐的选择。')

    Q('问题 4：节点数量或网络深度如何影响结果？')
    A('节点数量：在两个数据集上，隐藏层节点越多，模型表达能力越强、准确率越高'
      '（MNIST：10→30→100 节点对应 89.89%→92.70%→94.94%；CIFAR-10：50→100→200 '
      '节点对应 39.60%→40.70%→47.32%），但计算量也随之增大。')
    A('网络深度：在 MNIST（sigmoid 激活）上，深度增加反而使准确率下降'
      '（1→2→3 层对应 93.89%→90.49%→84.54%），原因是 sigmoid 的饱和导数在反向传播时'
      '导致梯度逐层衰减（梯度消失），深层网络难以训练。而在 CIFAR-10（ReLU 激活）上，'
      '加深网络略微提升准确率（40.70%→47.50%→47.70%），说明激活函数的选择决定了'
      '网络深度能否发挥作用。')

    Q('问题 5：学习率减半或加倍有何效果？')
    A('两个数据集结论一致：学习率减半会提升准确率（MNIST 从 92.85% 升至 95.60%；'
      'CIFAR-10 从 40.70% 升至 46.80%），因为更小的步长使权重更新更稳定、不易震荡；'
      '学习率加倍则会降低准确率（MNIST 降至 90.49%；CIFAR-10 降至 34.55%），'
      '因为步长过大会导致训练震荡、难以收敛到最优解。')

    Q('问题 6：正则化对分类错误率有何作用？')
    A('在 MNIST 上，适度的 L2 正则化（λ=1.0）将测试准确率从 95.39% 提升到 95.88%'
      '（错误率由 4.61% 降至 4.12%），说明正则化通过约束权重大小抑制过拟合，'
      '从而降低测试错误率；但过强的正则化（λ=5.0）会导致欠拟合，准确率反而降至 '
      '93.72%。在 CIFAR-10 的较浅网络上，正则化影响甚微（各强度下准确率几乎不变），'
      '因为模型并未充分拟合、过拟合尚不严重。')

    Q('问题 7：哪些类别容易区分，哪些类别最难？为什么？')
    A('MNIST：类别 1、0、6、7、8 的区分度最高；最易混淆的是 4↔9、3↔5、7↔2、2↔8。'
      '原因在于这些数字在低分辨率手写体下形状高度相似（如 4 与 9 的上半部分、'
      '3 与 5 的弯曲笔画），像素特征重合度高。')
    A('CIFAR-10：最容易区分的是 ship（召回率 64%）、automobile（60%）、deer（57%）、'
      'horse（54%）；最难区分的是 bird（26%）、cat（21%）、dog（40%）。原因是 '
      'ship、automobile 外形与背景差异大、轮廓特征明显，而 bird、cat、dog 等动物类别'
      '彼此外形相似（小体型、毛发或羽毛、四肢），同类内部姿态、光照、背景变化又极大，'
      '且全连接网络缺乏平移/尺度不变性，难以学到鲁棒特征。混淆矩阵中 bird 被大量'
      '误分为 deer、cat 被大量误分为 dog，正是这一点的体现。')

    doc.build(story)
    print('问题回答文档已生成:', out)


if __name__ == '__main__':
    build()
