# -*- coding: utf-8 -*-
"""
机器学习 KNN 实验完整代码
包含：手写实现、K值扫描、交叉验证、权重对比、PCA、决策树、KD-Tree
"""
import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier

# ==========================================
# 0. 数据准备
# ==========================================
print("="*50)
print("0. 数据准备")
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ==========================================
# 1. 任务一：手写 KNN 与 sklearn 比对
# ==========================================
print("\n" + "="*50)
print("1. 手写 KNN 与 sklearn 比对")
class MyKNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y)
        return self

    def _distance(self, x):
        diff = self.X_train - x
        return np.sqrt(np.sum(diff ** 2, axis=1))

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        preds = []
        for x in X:
            dist = self._distance(x)
            idx = np.argsort(dist)[:self.k]
            labels = self.y_train[idx]
            values, counts = np.unique(labels, return_counts=True)
            preds.append(values[np.argmax(counts)])
        return np.array(preds)

my = MyKNN(k=5).fit(X_train_s, y_train)
sk = KNeighborsClassifier(n_neighbors=5).fit(X_train_s, y_train)
p_my, p_sk = my.predict(X_test_s), sk.predict(X_test_s)

print("手写准确率 :", accuracy_score(y_test, p_my))
print("库函数准确率:", accuracy_score(y_test, p_sk))
print("预测完全一致:", np.array_equal(p_my, p_sk))

# ==========================================
# 2. 任务二：K=1~15 扫描
# ==========================================
print("\n" + "="*50)
print("2. K=1~15 扫描")
ks = range(1, 16)
train_accs, test_accs = [], []
for k in ks:
    m = KNeighborsClassifier(n_neighbors=k, weights="uniform")
    m.fit(X_train_s, y_train)
    train_accs.append(accuracy_score(y_train, m.predict(X_train_s)))
    test_accs.append(accuracy_score(y_test,  m.predict(X_test_s)))

plt.figure(figsize=(8, 5))
plt.plot(list(ks), train_accs, marker='o', label='Train Accuracy')
plt.plot(list(ks), test_accs,  marker='s', label='Test Accuracy')
plt.xlabel('K'); plt.ylabel('Accuracy')
plt.title('KNN: Train vs Test (uniform)')
plt.xticks(list(ks)); plt.grid(alpha=0.3); plt.legend()
plt.tight_layout(); plt.savefig('knn_k_scan.png'); plt.show()

# ==========================================
# 3. 任务三：5折交叉验证
# ==========================================
print("\n" + "="*50)
print("3. 5折交叉验证")
cv_ks = [3, 5, 7, 8, 9, 10, 11, 13, 15]
cv_means, cv_stds = [], []
for k in cv_ks:
    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    scores = cross_val_score(pipe, X, y, cv=5)
    cv_means.append(scores.mean()); cv_stds.append(scores.std())
    print(f"K={k:>2}: mean={scores.mean():.4f}, std={scores.std():.4f}")

plt.figure(figsize=(8, 5))
plt.errorbar(cv_ks, cv_means, yerr=cv_stds, marker='o', capsize=4)
plt.xlabel('K'); plt.ylabel('CV Accuracy')
plt.title('5-Fold CV Accuracy vs K')
plt.xticks(cv_ks); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig('knn_cv.png'); plt.show()

# ==========================================
# 4. 任务四：uniform vs distance 权重对比
# ==========================================
print("\n" + "="*50)
print("4. uniform vs distance 权重对比 (小K)")
res = {"uniform": [], "distance": []}
for w in ["uniform", "distance"]:
    for k in range(1, 6): # 重点看小K
        m = KNeighborsClassifier(n_neighbors=k, weights=w)
        m.fit(X_train_s, y_train)
        res[w].append(accuracy_score(y_test, m.predict(X_test_s)))
        print(f"weight={w:<8} K={k} Test_Acc={res[w][-1]:.4f}")

# 2. 画图展示
small_ks = list(range(1, 6))
plt.figure(figsize=(8, 5))

# 画 uniform 的测试准确率（圆圈）
plt.plot(small_ks, res['uniform'], marker='o', label='uniform Test', color='#1f77b4')

# 画 distance 的测试准确率（方块）
plt.plot(small_ks, res['distance'], marker='s', label='distance Test', color='#ff7f0e')

plt.xlabel('K (n_neighbors)')
plt.ylabel('Test Accuracy')
plt.title('Small K: uniform vs distance weights (test accuracy)')
plt.xticks(small_ks)            # 强制 X 轴显示 1, 2, 3, 4, 5
plt.grid(alpha=0.3)             # 加网格线
plt.legend()                    # 显示图例
plt.tight_layout()
plt.savefig('knn_small_k_weights.png', dpi=150) # 保存图片
plt.show()                      # 弹出窗口展示


# ==========================================
# 5. 拓展一：PCA降维（含散点图）
# ==========================================
print("\n" + "=" * 50)
print("5. 拓展：PCA降维")
pca = PCA(n_components=2).fit(X_train_s)
X_train_p = pca.transform(X_train_s)
X_test_p = pca.transform(X_test_s)
print("PC1 与 PC2 累计保留方差:", pca.explained_variance_ratio_.sum())

knn_p = KNeighborsClassifier(n_neighbors=8).fit(X_train_p, y_train)
print("PCA2维测试准确率:", accuracy_score(y_test, knn_p.predict(X_test_p)))

# 画 PCA 降维散点图
plt.figure(figsize=(8, 5))
colors = ['navy', 'turquoise', 'darkorange']
target_names = ['setosa', 'versicolor', 'virginica']
for color, i, target_name in zip(colors, [0, 1, 2], target_names):
    plt.scatter(X_train_p[y_train == i, 0], X_train_p[y_train == i, 1],
                color=color, alpha=0.8, lw=2, label=target_name)
plt.legend(loc='best', shadow=False, scatterpoints=1)
plt.title('PCA of IRIS dataset (Train set)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('pca_scatter.png', dpi=150)
plt.show()

# ==========================================
# 6. 拓展二：决策树对比（含特征重要性柱状图）
# ==========================================
print("\n" + "=" * 50)
print("6. 拓展：决策树对比")
dt = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)  # 决策树不需要标准化
print("决策树测试准确率:", accuracy_score(y_test, dt.predict(X_test)))
print("决策树深度:", dt.get_depth(), "叶节点数:", dt.get_n_leaves())
print("特征重要性:", dt.feature_importances_)

# 画特征重要性柱状图
features = ['sepal length', 'sepal width', 'petal length', 'petal width']
plt.figure(figsize=(8, 5))
plt.bar(features, dt.feature_importances_, color='skyblue')
plt.title('Decision Tree Feature Importances')
plt.ylabel('Importance')
for i, v in enumerate(dt.feature_importances_):
    plt.text(i, v + 0.01, f"{v:.2f}", ha='center', va='bottom')
plt.tight_layout()
plt.savefig('dt_features.png', dpi=150)
plt.show()

# ==========================================
# 7. 拓展三：KD-Tree 加速（含耗时折线图）
# ==========================================
print("\n" + "=" * 50)
print("7. 拓展：KD-Tree 加速验证")


def bench(n, dim=6, nq=500, algo="brute", rep=5):
    rng = np.random.RandomState(0)
    Xb = rng.rand(n, dim)
    yb = (Xb[:, 0] + Xb[:, 1] > 1).astype(int)
    Q = rng.rand(nq, dim)

    m = KNeighborsClassifier(n_neighbors=8, algorithm=algo).fit(Xb, yb)
    m.predict(Q)  # 预热

    ts = []
    for _ in range(rep):
        t0 = time.perf_counter()
        m.predict(Q)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


# 测试不同样本规模
ns = [1000, 5000, 20000, 50000, 100000]
brute_times, kd_times = [], []

print("测试样本规模:", ns)
for n in ns:
    t_brute = bench(n, algo="brute")
    t_kd = bench(n, algo="kd_tree")
    brute_times.append(t_brute)
    kd_times.append(t_kd)
    print(f"n={n:>6} | Brute: {t_brute:.4f}s | KD-Tree: {t_kd:.4f}s | 加速比: {t_brute / t_kd:.2f}x")

# 画耗时对比图
plt.figure(figsize=(8, 5))
plt.plot(ns, brute_times, marker='o', label='Brute Force', color='red')
plt.plot(ns, kd_times, marker='s', label='KD-Tree', color='green')
plt.xlabel('Training Set Size (n)')
plt.ylabel('Prediction Time (seconds)')
plt.title('Brute Force vs KD-Tree Prediction Time')
plt.xscale('log')  # 横坐标用对数轴更直观
plt.xticks(ns, labels=ns)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('kd_tree_bench.png', dpi=150)
plt.show()