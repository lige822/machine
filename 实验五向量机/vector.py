import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
import time

# 关闭弹窗，只保存图片
plt.switch_backend("Agg")
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------- 绘图函数：决策边界 + 支持向量高亮 ----------------------
def plot_svm_boundary(clf, X, y, ax, title):
    x_min, x_max = X[:, 0].min() - 0.6, X[:, 0].max() + 0.6
    y_min, y_max = X[:, 1].min() - 0.6, X[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=30)
    sv = clf.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], s=110, facecolors="none",
               edgecolors="lime", lw=1.8, label=f"支持向量：{len(sv)}")
    ax.set_title(title)
    ax.legend()

# ---------------------- 构造三类数据集 ----------------------
# 1. 完全线性可分
X1, y1 = make_blobs(n_samples=200, centers=2, cluster_std=0.4, random_state=42)
# 2. 基本线性可分（少量噪声，存在少量越界点）
X2, y2 = make_blobs(n_samples=200, centers=2, cluster_std=0.7, random_state=10)
# 3. 线性不可分（两种典型非线性分布，需要核函数隐式升维）
X3, y3 = make_moons(n_samples=200, noise=0.12, random_state=42)
X4, y4 = make_circles(n_samples=200, noise=0.08, factor=0.4, random_state=42)

datasets = [
    ("完全线性可分", X1, y1),
    ("基本线性可分（带少量噪声）", X2, y2),
    ("线性不可分-moons", X3, y3),
    ("线性不可分-circles", X4, y4)
]

kernels = [
    ("linear", SVC(kernel="linear", C=1.0, random_state=42)),
    ("poly", SVC(kernel="poly", C=1.0, degree=3, coef0=1, random_state=42)),
    ("rbf", SVC(kernel="rbf", C=1.0, gamma=1, random_state=42))
]

# ---------------------- 遍历数据集 + 三种核训练对比 ----------------------
for data_name, X_raw, y in datasets:
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    print(f"\n===== 数据集：{data_name} =====")
    for idx, (k_name, model) in enumerate(kernels):
        t0 = time.time()
        model.fit(X, y)
        t1 = time.time()
        acc = model.score(X, y)
        sv_num = len(model.support_vectors_)
        print(f"核：{k_name:6s} | 准确率：{acc:.4f} | 支持向量数量：{sv_num:3d} | 训练耗时：{t1-t0:.4f}s")
        plot_svm_boundary(model, X, y, axes[idx], f"{data_name} - {k_name} 核")
    plt.tight_layout()
    plt.savefig(f"{data_name}_svm对比.png", dpi=150)
    plt.close(fig)  # 释放内存，不弹出

# ---------------------- 网格搜索 + 热力图（针对线性不可分数据） ----------------------
print("\n===== 网格搜索（RBF核，C、gamma） =====")
X, y = make_moons(n_samples=300, noise=0.15, random_state=42)
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

param_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": [0.01, 0.1, 1, 10]
}
grid = GridSearchCV(SVC(kernel="rbf", random_state=42),
                    param_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)

print("最优参数：", grid.best_params_)
print("最优交叉验证准确率：", grid.best_score_)
score_matrix = grid.cv_results_["mean_test_score"].reshape(4, 4)
df = pd.DataFrame(score_matrix,
                   index=["C=0.1", "C=1", "C=10", "C=100"],
                   columns=["gamma=0.01", "gamma=0.1", "gamma=1", "gamma=10"])
print(df.round(4))

plt.figure(figsize=(7, 5))
sns.heatmap(df, annot=True, fmt=".4f", cmap="YlGnBu", cbar_kws={"label": "交叉验证准确率"})
plt.title("C 与 gamma 网格搜索热力图")
plt.tight_layout()
plt.savefig("grid_heatmap.png", dpi=150)
plt.close()

# ---------------------- SVR 扩展（回归任务加分项） ----------------------
print("\n===== SVR 回归拟合 =====")
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)
X_reg = np.linspace(-3, 3, 150).reshape(-1, 1)
y_reg = np.sin(X_reg.ravel()) + 0.2 * np.random.randn(len(X_reg))

scaler_x = StandardScaler()
scaler_y = StandardScaler()
X_scaled = scaler_x.fit_transform(X_reg)
y_scaled = scaler_y.fit_transform(y_reg.reshape(-1,1)).ravel()

svr = SVR(kernel="rbf", C=10, gamma=0.8, epsilon=0.1)
svr.fit(X_scaled, y_scaled)
y_pred = svr.predict(X_scaled)

mse = mean_squared_error(y_scaled, y_pred)
r2 = r2_score(y_scaled, y_pred)
print(f"SVR MSE：{mse:.4f}，R2：{r2:.4f}")

plt.figure(figsize=(7, 4.5))
plt.scatter(X_scaled, y_scaled, label="原始数据", alpha=0.6)
plt.plot(X_scaled, y_pred, c="red", lw=2, label="SVR拟合曲线")
sv = svr.support_vectors_
plt.scatter(sv, svr.predict(sv), s=90, facecolors="none", edgecolors="green", label="SVR支持向量")
plt.title(f"SVR 拟合结果，MSE={mse:.4f}, R2={r2:.4f}")
plt.legend()
plt.tight_layout()
plt.savefig("svr_result.png", dpi=150)
plt.close()