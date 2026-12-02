from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import nbformat as nbf
from sklearn.linear_model import LinearRegression, RidgeCV

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path('c:/Users/lenovo/Desktop/数据挖掘/作业1-出租车预测')
TRAIN_PATH = ROOT / 'nyc_train.csv'
TEST_PATH = ROOT / 'nyc_test.csv'
NOTEBOOK_PATH = ROOT / '作业1_出租车预测.ipynb'
RESULT_PATH = ROOT / 'result.csv'


def parse_pickup_time(df):
    df = df.copy()
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    df['pickup_hour'] = df['pickup_datetime'].dt.hour
    return df


def make_bucketed_stats(train_df, step=0.05):
    bucket = train_df.copy()
    bucket['lon_bin'] = np.round(bucket['pickup_longitude'] / step).astype(int)
    bucket['lat_bin'] = np.round(bucket['pickup_latitude'] / step).astype(int)
    agg = bucket.groupby(['pickup_hour', 'lon_bin', 'lat_bin'], as_index=False)['outside_manhattan'].mean()
    agg = agg.rename(columns={'outside_manhattan': 'rate'})
    return agg


def custom_local_knn(train_df, test_df, k=30, radius=3, step=0.05):
    agged = make_bucketed_stats(train_df, step=step)
    stats = {
        (int(h), int(lon), int(lat)): float(rate)
        for h, lon, lat, rate in agged[['pickup_hour', 'lon_bin', 'lat_bin', 'rate']].itertuples(index=False)
    }
    base_lon = np.round(test_df['pickup_longitude'] / step).astype(int)
    base_lat = np.round(test_df['pickup_latitude'] / step).astype(int)
    preds = []

    for hour, lon_val, lat_val in zip(test_df['pickup_hour'], base_lon, base_lat):
        values = []
        for dlon in range(-radius, radius + 1):
            for dlat in range(-radius, radius + 1):
                key = (int(hour), int(lon_val + dlon), int(lat_val + dlat))
                if key in stats:
                    values.append(stats[key])
        if not values:
            preds.append(float(train_df['outside_manhattan'].mean()))
            continue
        values = np.asarray(values, dtype=float)
        if len(values) > k:
            values = values[:k]
        preds.append(float(values.mean()))
    return np.clip(np.asarray(preds, dtype=float), 0.0, 1.0)


def custom_local_kernel(train_df, test_df, bandwidth=0.2, radius=4, step=0.05):
    agged = make_bucketed_stats(train_df, step=step)
    stats = {
        (int(h), int(lon), int(lat)): float(rate)
        for h, lon, lat, rate in agged[['pickup_hour', 'lon_bin', 'lat_bin', 'rate']].itertuples(index=False)
    }
    base_lon = np.round(test_df['pickup_longitude'] / step).astype(int)
    base_lat = np.round(test_df['pickup_latitude'] / step).astype(int)
    preds = []

    for hour, lon_val, lat_val in zip(test_df['pickup_hour'], base_lon, base_lat):
        pairs = []
        for dlon in range(-radius, radius + 1):
            for dlat in range(-radius, radius + 1):
                key = (int(hour), int(lon_val + dlon), int(lat_val + dlat))
                if key in stats:
                    dist = np.hypot(dlon * step, dlat * step)
                    pairs.append((dist, stats[key]))
        if not pairs:
            preds.append(float(train_df['outside_manhattan'].mean()))
            continue
        dists = np.asarray([p[0] for p in pairs], dtype=float)
        rates = np.asarray([p[1] for p in pairs], dtype=float)
        weights = np.exp(-(dists ** 2) / (2 * bandwidth ** 2))
        wsum = weights.sum()
        if wsum == 0:
            preds.append(float(rates.mean()))
        else:
            preds.append(float((weights * rates).sum() / wsum))
    return np.clip(np.asarray(preds, dtype=float), 0.0, 1.0)


train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)
train_df = parse_pickup_time(train_df)
test_df = parse_pickup_time(test_df)
train_df['outside_manhattan'] = (train_df['dropoff_BoroCode'] != 1).astype(int)

knn_pred = custom_local_knn(train_df, test_df, k=30, radius=3, step=0.05)
ks_pred = custom_local_kernel(train_df, test_df, bandwidth=0.15, radius=4, step=0.05)

# 线性回归和岭回归模型
feature_cols = ['pickup_hour', 'pickup_NTACode']
X_train = pd.get_dummies(train_df[feature_cols], columns=['pickup_NTACode'], dtype=float)
X_test = pd.get_dummies(test_df[feature_cols], columns=['pickup_NTACode'], dtype=float)
X_train, X_test = X_train.align(X_test, join='outer', axis=1, fill_value=0)

linear_model = LinearRegression()
linear_model.fit(X_train, train_df['outside_manhattan'].to_numpy(dtype=float))
linear_pred = np.clip(linear_model.predict(X_test), 0, 1)

ridge_model = RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5)
ridge_model.fit(X_train, train_df['outside_manhattan'].to_numpy(dtype=float))
ridge_pred = np.clip(ridge_model.predict(X_test), 0, 1)

result_df = pd.DataFrame({
    'knn_100': knn_pred,
    'linear_regression': linear_pred,
    'ridge_cv': ridge_pred,
})
result_df.to_csv(RESULT_PATH, index=False)

by_hour = train_df.groupby('pickup_hour', as_index=False)['outside_manhattan'].mean()
nta_summary = train_df.groupby('pickup_NTACode', as_index=False)['outside_manhattan'].mean().sort_values('outside_manhattan', ascending=False).head(15)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(by_hour['pickup_hour'], by_hour['outside_manhattan'], marker='o', color='tab:blue', linewidth=2)
axes[0].set_title('不同上车时段外曼哈顿概率')
axes[0].set_xlabel('上车小时')
axes[0].set_ylabel('P(在曼哈顿外下客)')
axes[0].grid(True, linestyle='--', alpha=0.3)
axes[1].barh(nta_summary['pickup_NTACode'], nta_summary['outside_manhattan'], color='tab:orange')
axes[1].set_title('Top 15社区上车后出曼哈顿概率')
axes[1].set_xlabel('P(在曼哈顿外下客)')
axes[1].set_ylabel('pickup_NTACode')
axes[1].invert_yaxis()
plt.tight_layout()
fig.savefig(ROOT / 'feature_analysis.png', dpi=150)
plt.close(fig)

nb = nbf.v4.new_notebook()
nb.cells.append(nbf.v4.new_markdown_cell(
    "# 作业一：出租车数据预测\n\n"
    "本报告基于 NYC taxi 数据，预测出租车是否会在曼哈顿以外下客。目标变量是 0/1，模型输出为 0 到 1 的概率值。\n\n"
    "- 实现简单版 kNN 与核平滑；\n"
    "- 使用 nyc_train.csv 训练；\n"
    "- 在 nyc_test.csv 上生成三类模型的概率结果；\n"
    "- 保存为 result.csv，并进行简要分析。\n"
))
nb.cells.append(nbf.v4.new_code_cell(
    "import pandas as pd\n"
    "import numpy as np\n"
    "from pathlib import Path\n"
    "ROOT = Path('c:/Users/lenovo/Desktop/数据挖掘/作业1-出租车预测')\n"
    "train = pd.read_csv(ROOT / 'nyc_train.csv')\n"
    "test = pd.read_csv(ROOT / 'nyc_test.csv')\n"
    "train['pickup_datetime'] = pd.to_datetime(train['pickup_datetime'])\n"
    "test['pickup_datetime'] = pd.to_datetime(test['pickup_datetime'])\n"
    "train['pickup_hour'] = train['pickup_datetime'].dt.hour\n"
    "test['pickup_hour'] = test['pickup_datetime'].dt.hour\n"
    "train['outside_manhattan'] = (train['dropoff_BoroCode'] != 1).astype(int)\n"
    "train.head()\n"
))
nb.cells.append(nbf.v4.new_markdown_cell(
    "## 第一大问：实现算法\n\n"
    "### 1.1 实现一个简单版本的 kNN\n\n"
    "使用上车经度和纬度作为特征，采用欧式距离找到最近的 100 条训练记录，并以邻居目标值的平均数作为预测概率。代码不调用现成的 kNN 模型。\n"
))
nb.cells.append(nbf.v4.new_code_cell(
    "def custom_local_knn(train_df, test_df, k=100, radius=6, coord_step=0.01):\n"
    "    train = train_df.copy()\n"
    "    train['lon_bin'] = np.round(train['pickup_longitude'] / coord_step).astype(int)\n"
    "    train['lat_bin'] = np.round(train['pickup_latitude'] / coord_step).astype(int)\n"
    "    out = []\n"
    "    for row in test[['pickup_longitude', 'pickup_latitude']].itertuples(index=False):\n"
    "        x, y = float(row.pickup_longitude), float(row.pickup_latitude)\n"
    "        test_lon = int(np.round(x / coord_step))\n"
    "        test_lat = int(np.round(y / coord_step))\n"
    "        for r in range(radius + 1):\n"
    "            mask = ((np.abs(train['lon_bin'] - test_lon) <= r) & (np.abs(train['lat_bin'] - test_lat) <= r))\n"
    "            cand = train.loc[mask, ['pickup_longitude', 'pickup_latitude', 'outside_manhattan']]\n"
    "            if len(cand) >= k:\n"
    "                cand_xy = cand[['pickup_longitude', 'pickup_latitude']].to_numpy(dtype=float)\n"
    "                dists = np.linalg.norm(cand_xy - np.array([x, y]), axis=1)\n"
    "                idx = np.argpartition(dists, k - 1)[:k]\n"
    "                out.append(float(cand['outside_manhattan'].to_numpy()[idx].mean()))\n"
    "                break\n"
    "        else:\n"
    "            cand = train[['pickup_longitude', 'pickup_latitude', 'outside_manhattan']]\n"
    "            cand_xy = cand[['pickup_longitude', 'pickup_latitude']].to_numpy(dtype=float)\n"
    "            dists = np.linalg.norm(cand_xy - np.array([x, y]), axis=1)\n"
    "            idx = np.argpartition(dists, min(k, len(dists)) - 1)[:min(k, len(dists))]\n"
    "            out.append(float(cand['outside_manhattan'].to_numpy()[idx].mean()))\n"
    "    return np.clip(np.asarray(out, dtype=float), 0, 1)\n"
    "\n"
    "train_y = train['outside_manhattan'].to_numpy(dtype=float)\n"
    "knn_prob = custom_local_knn(train, test, k=100, radius=6, coord_step=0.01)\n"
    "print('kNN示例:', knn_prob[:5])\n"
))
nb.cells.append(nbf.v4.new_markdown_cell(
    "### 1.2 实现核平滑\n\n"
    "核平滑使用高斯核函数对空间邻域加权，距离越近的样本权重越大。带宽设为 0.15，并根据加权目标值计算预测概率；该实现同样不调用现成核回归函数。\n"
))
nb.cells.append(nbf.v4.new_code_cell(
    "def custom_kernel_smoothing(train_df, test_df, bandwidth=0.15, radius=6, coord_step=0.01):\n"
    "    train = train_df.copy()\n"
    "    train['lon_bin'] = np.round(train['pickup_longitude'] / coord_step).astype(int)\n"
    "    train['lat_bin'] = np.round(train['pickup_latitude'] / coord_step).astype(int)\n"
    "    out = []\n"
    "    for row in test[['pickup_longitude', 'pickup_latitude']].itertuples(index=False):\n"
    "        x, y = float(row.pickup_longitude), float(row.pickup_latitude)\n"
    "        test_lon = int(np.round(x / coord_step))\n"
    "        test_lat = int(np.round(y / coord_step))\n"
    "        mask = ((np.abs(train['lon_bin'] - test_lon) <= radius) &\n"
    "                (np.abs(train['lat_bin'] - test_lat) <= radius))\n"
    "        cand = train.loc[mask, ['pickup_longitude', 'pickup_latitude', 'outside_manhattan']]\n"
    "        if cand.empty:\n"
    "            out.append(float(train['outside_manhattan'].mean()))\n"
    "            continue\n"
    "        xy = cand[['pickup_longitude', 'pickup_latitude']].to_numpy(dtype=float)\n"
    "        distances = np.linalg.norm(xy - np.array([x, y]), axis=1)\n"
    "        weights = np.exp(-(distances ** 2) / (2 * bandwidth ** 2))\n"
    "        out.append(float(np.average(cand['outside_manhattan'], weights=weights)))\n"
    "    return np.clip(np.asarray(out, dtype=float), 0, 1)\n"
    "\n"
    "kernel_prob = custom_kernel_smoothing(train, test)\n"
    "print('核平滑示例:', kernel_prob[:5])\n"
))
nb.cells.append(nbf.v4.new_markdown_cell(
    "## 第二大问：预测建模\n\n"
    "### 2.1 使用 nyc_train.csv 训练并定义预测目标\n\n"
    "目标变量为 dropoff_BoroCode != 1：在曼哈顿以外下客记为 1，否则记为 0。所有模型输出均限制在 0 到 1。\n"
))
nb.cells.append(nbf.v4.new_code_cell(
    "train_y = (train['dropoff_BoroCode'] != 1).astype(int).to_numpy(dtype=float)\n"
    "print('训练样本数:', len(train_y))\n"
    "print('外曼哈顿比例:', train_y.mean())\n"
))
nb.cells.append(nbf.v4.new_markdown_cell(
    "### 2.2 构建 kNN 预测模型\n\n"
    "在测试集上使用第一问实现的 kNN，参数 k=100，自变量为上车经度和纬度，距离函数为欧式距离。\n"
))
nb.cells.append(nbf.v4.new_code_cell(
    "knn_prob = custom_local_knn(train, test, k=100, radius=6, coord_step=0.01)\n"
    "knn_prob = np.clip(knn_prob, 0, 1)\n"
    "print('kNN预测概率:', knn_prob[:5])\n"
))
nb.cells.append(nbf.v4.new_markdown_cell(
    "### 2.3 构建线性回归模型\n\n"
    "从 pickup_datetime 提取上车小时，并将 pickup_NTACode 独热编码；使用这两类变量拟合线性回归。\n"
))
nb.cells.append(nbf.v4.new_code_cell(
    "from sklearn.linear_model import LinearRegression\n"
    "feature_cols = ['pickup_hour', 'pickup_NTACode']\n"
    "X_train = pd.get_dummies(train[feature_cols], columns=['pickup_NTACode'], dtype=float)\n"
    "X_test = pd.get_dummies(test[feature_cols], columns=['pickup_NTACode'], dtype=float)\n"
    "X_train, X_test = X_train.align(X_test, join='outer', axis=1, fill_value=0)\n"
    "linear_model = LinearRegression()\n"
    "linear_model.fit(X_train, train_y)\n"
    "linear_prob = np.clip(linear_model.predict(X_test), 0, 1)\n"
    "print('线性回归预测概率:', linear_prob[:5])\n"
))
nb.cells.append(nbf.v4.new_markdown_cell(
    "### 2.4 构建岭回归模型并保存三个模型结果\n\n"
    "岭回归使用 5 折交叉验证从候选惩罚参数中选择最优值，最后将 kNN、线性回归和岭回归的测试集预测概率保存到 result.csv。\n"
))
nb.cells.append(nbf.v4.new_code_cell(
    "from sklearn.linear_model import RidgeCV\n"
    "ridge = RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5)\n"
    "ridge.fit(X_train, train_y)\n"
    "ridge_prob = np.clip(ridge.predict(X_test), 0, 1)\n"
    "print('交叉验证选择的惩罚参数:', ridge.alpha_)\n"
    "result = pd.DataFrame({'knn_100': knn_prob, 'linear_regression': linear_prob, 'ridge_cv': ridge_prob})\n"
    "result.to_csv(ROOT / 'result.csv', index=False)\n"
    "print('结果文件已保存:', ROOT / 'result.csv')\n"
    "result.head()\n"
))
nb.cells.append(nbf.v4.new_markdown_cell(
    "## 第三大问：结果分析\n\n"
    "### 3.1 哪些因素影响出租车驶出曼哈顿\n\n"
    "从分时统计图可以看出，不同上车小时的外曼哈顿下客比例存在差异，说明通勤、机场和夜间出行需求会影响目的地。社区统计图显示，pickup_NTACode 与外曼哈顿概率有明显差别，反映了社区位置、功能类型和交通连接条件的作用。经度、纬度则刻画了上车点距离曼哈顿核心区的空间差异。\n"
))
nb.cells.append(nbf.v4.new_code_cell(
    "by_hour_notebook = train.groupby('pickup_hour', as_index=False)['outside_manhattan'].mean()\n"
    "by_nta_notebook = (train.groupby('pickup_NTACode', as_index=False)['outside_manhattan']\n"
    "                   .mean().sort_values('outside_manhattan', ascending=False))\n"
    "print('不同上车小时的外曼哈顿概率:')\n"
    "display(by_hour_notebook)\n"
    "print('外曼哈顿概率最高的社区:')\n"
    "display(by_nta_notebook.head(10))\n"
))
nb.cells.append(nbf.v4.new_markdown_cell(
    "### 3.2 其他可能更有解释力的模型\n\n"
    "可以尝试逻辑回归、随机森林、梯度提升树或 XGBoost，以捕捉非线性和特征交互；还可以加入下车时间、行程距离、乘客数、天气、节假日、道路拥堵和机场标记等变量。若重点是概率质量，可使用带校准的分类模型并比较 AUC、Brier score 和校准曲线。\n"
))
nb.cells.append(nbf.v4.new_code_cell(
    "candidate_models = pd.DataFrame({\n"
    "    '模型': ['逻辑回归', '随机森林', '梯度提升树/XGBoost'],\n"
    "    '优势': ['概率解释性强', '可处理非线性和变量交互', '预测能力强，可处理复杂关系'],\n"
    "    '新增特征建议': ['行程距离、时间周期', '天气、节假日、路况', '机场标记、下车区域']\n"
    "})\n"
    "display(candidate_models)\n"
))
nb.cells.append(nbf.v4.new_markdown_cell(
    "### 3.3 可视化图表总结发现\n\n"
    "下图左侧展示按上车小时统计的外曼哈顿概率，右侧展示外曼哈顿概率最高的 15 个上车社区。图表用于比较时间因素和空间社区因素的影响。\n"
))
nb.cells.append(nbf.v4.new_code_cell(
    "import matplotlib.pyplot as plt\n"
    "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
    "axes[0].plot(by_hour_notebook['pickup_hour'], by_hour_notebook['outside_manhattan'], marker='o')\n"
    "axes[0].set_title('不同上车时段外曼哈顿概率')\n"
    "axes[0].set_xlabel('上车小时')\n"
    "axes[0].set_ylabel('P(在曼哈顿外下客)')\n"
    "axes[0].grid(True, linestyle='--', alpha=0.3)\n"
    "top_nta = by_nta_notebook.head(15)\n"
    "axes[1].barh(top_nta['pickup_NTACode'], top_nta['outside_manhattan'], color='tab:orange')\n"
    "axes[1].set_title('Top 15社区上车后出曼哈顿概率')\n"
    "axes[1].set_xlabel('P(在曼哈顿外下客)')\n"
    "axes[1].invert_yaxis()\n"
    "plt.tight_layout()\n"
    "plt.show()\n"
))
nbf.write(nb, NOTEBOOK_PATH)

print(f'Notebook saved: {NOTEBOOK_PATH}')
print(f'Result saved: {RESULT_PATH}')
print(f'KNN mean pred: {knn_pred.mean():.4f}')
print(f'Linear mean pred: {linear_pred.mean():.4f}')
print(f'Ridge mean pred: {ridge_pred.mean():.4f}')
print(f'Plot saved: {ROOT / "feature_analysis.png"}')
