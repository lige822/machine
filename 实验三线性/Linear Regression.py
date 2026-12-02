# ==================== 0. 导入与全局设置 ====================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from io import StringIO
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score



# ==================== 2. 数据预处理 ====================

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False   # 负号用ASCII连字符，避免 U+2212
np.random.seed(42)

# ==================== 1. 加载数据集 ====================
# 糖尿病数据集
diabetes = load_diabetes(as_frame=True)
X_d, y_d = diabetes.data, diabetes.target.values.reshape(-1, 1)

# 波士顿房价数据集（UCI 源，空格分隔、无表头）
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data"
resp = requests.get(url, timeout=30)
resp.raise_for_status()
col_names = ["CRIM","ZN","INDUS","CHAS","NOX","RM","AGE",
             "DIS","RAD","TAX","PTRATIO","B","LSTAT","MEDV"]
housing_df = pd.read_csv(StringIO(resp.text), sep=r"\s+", header=None, names=col_names)
X_b = housing_df.drop(columns=["MEDV"])
y_b = housing_df["MEDV"].values.reshape(-1, 1)

# ==================== 2. 缺失值检查 + Z-Score 标准化 ====================
print("=== 缺失值检查 ===")
print("糖尿病各特征缺失值:\n", X_d.isnull().sum())
print("糖尿病总缺失值:", X_d.isnull().sum().sum())
print("波士顿各特征缺失值:\n", X_b.isnull().sum())
print("波士顿总缺失值:", X_b.isnull().sum().sum())

scaler = StandardScaler()
Xd = scaler.fit_transform(X_d)
Xb_feat = scaler.fit_transform(X_b)

print("\n=== Z-Score 标准化验证 ===")
print("糖尿病标准化后均值:", np.round(Xd.mean(axis=0), 4))
print("糖尿病标准化后标准差:", np.round(Xd.std(axis=0), 4))
print("波士顿标准化后均值:", np.round(Xb_feat.mean(axis=0), 4))
print("波士顿标准化后标准差:", np.round(Xb_feat.std(axis=0), 4))

def add_bias(X):
    return np.c_[np.ones(X.shape[0]), X]

Xd_b = add_bias(Xd)
Xb_b = add_bias(Xb_feat)

# ==================== 3. 手动实现三种梯度下降 ====================
def batch_gd(X, y, lr=0.01, epochs=500, tol=1e-10):
    w = np.zeros((X.shape[1], 1)); losses = []
    for i in range(epochs):
        grad = (2 / X.shape[0]) * X.T @ (X @ w - y)
        w -= lr * grad
        loss = np.mean((X @ w - y) ** 2)
        losses.append(loss)
        if not np.isfinite(loss):
            print(f"  [发散] 第{i}轮 loss={loss}"); break
        if len(losses) > 1 and abs(losses[-2] - losses[-1]) < tol:
            print(f"  [收敛] 第{i}轮提前停止"); break
    return w, losses   # 返回权重和损失列表

def sgd(X, y, lr=0.01, epochs=100):
    w = np.zeros((X.shape[1], 1)); losses = []
    n = X.shape[0]
    for ep in range(epochs):
        idx = np.random.permutation(n)
        for i in idx:
            xi, yi = X[i:i+1], y[i:i+1]
            w -= lr * (2 * xi.T @ (xi @ w - yi))
        loss = np.mean((X @ w - y) ** 2)
        losses.append(loss)
        if not np.isfinite(loss):
            print(f"  [SGD发散] 第{ep}轮"); break
    return w, losses

def mini_batch_gd(X, y, lr=0.01, epochs=100, batch_size=32):
    w = np.zeros((X.shape[1], 1)); losses = []
    n = X.shape[0]
    for ep in range(epochs):
        idx = np.random.permutation(n)
        for i in range(0, n, batch_size):
            b = idx[i:i+batch_size]
            xb, yb_ = X[b], y[b]
            w -= lr * ((2 / len(b)) * xb.T @ (xb @ w - yb_))
        loss = np.mean((X @ w - y) ** 2)
        losses.append(loss)
        if not np.isfinite(loss):
            print(f"  [小批量发散] 第{ep}轮"); break
    return w, losses

# ==================== 4. 三组学习率对比 ====================
def plot_lr_compare(Xb, yb, title, filename):
    lrs = [0.001, 0.01, 0.1]
    results = {}
    print(f"\n=== 学习率对比：{title} ===")
    for lr in lrs:
        w, losses = batch_gd(Xb, yb, lr=lr, epochs=500)
        results[lr] = losses
        print(f"lr={lr}: 初始loss={losses[0]:.2f}, 最终loss={losses[-1]:.2f}, 轮数={len(losses)}")
    plt.figure(figsize=(9, 5))
    for lr in lrs:
        plt.plot(results[lr], label=f"lr={lr}")
    plt.xlabel("迭代轮数"); plt.ylabel("MSE损失")
    plt.title(f"不同学习率损失曲线（{title}）")
    plt.legend(); plt.yscale("log"); plt.grid(True)
    plt.tight_layout(); plt.savefig(filename, dpi=120); plt.show()

plot_lr_compare(Xd_b, y_d, "糖尿病数据集", "lr_diabetes.png")
plot_lr_compare(Xb_b, y_b, "波士顿房价数据集", "lr_boston.png")

# ==================== 5. 三种梯度下降对比 ====================
def plot_methods_compare(Xb, yb, title, filename):
    methods = {"批量GD": batch_gd, "随机GD": sgd, "小批量GD": mini_batch_gd}
    results = {}
    print(f"\n=== 三种方法对比：{title} ===")
    for name, func in methods.items():
        w, losses = func(Xb, yb, lr=0.01, epochs=100)
        results[name] = losses
        print(f"{name}: 初始loss={losses[0]:.2f}, 最终loss={losses[-1]:.2f}, 轮数={len(losses)}")
    plt.figure(figsize=(9, 5))
    for name, losses in results.items():
        plt.plot(losses, label=name)
    plt.xlabel("迭代轮数(epoch)"); plt.ylabel("MSE损失")
    plt.title(f"批量/随机/小批量GD对比（{title}, lr=0.01）")
    plt.legend(); plt.yscale("log"); plt.grid(True)
    plt.tight_layout(); plt.savefig(filename, dpi=120); plt.show()

plot_methods_compare(Xd_b, y_d, "糖尿病数据集", "methods_diabetes.png")
plot_methods_compare(Xb_b, y_b, "波士顿房价数据集", "methods_boston.png")

# ==================== 6. 三模型训练/测试 MSE 与 R² ====================
def split_and_eval(X_arr, y_arr, name):
    X_tr, X_te, y_tr, y_te = train_test_split(X_arr, y_arr, test_size=0.2, random_state=42)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr); X_te_s = sc.transform(X_te)
    models = {"线性回归": LinearRegression(),
              "Ridge": Ridge(alpha=1.0),
              "Lasso": Lasso(alpha=0.1, max_iter=10000)}
    print(f"\n=== {name} 三模型评估 ===")
    for mname, model in models.items():
        model.fit(X_tr_s, y_tr.ravel())
        mse_tr = mean_squared_error(y_tr, model.predict(X_tr_s))
        mse_te = mean_squared_error(y_te, model.predict(X_te_s))
        r2_tr = r2_score(y_tr, model.predict(X_tr_s))
        r2_te = r2_score(y_te, model.predict(X_te_s))
        print(f"{mname}: 训练MSE={mse_tr:.4f}, 测试MSE={mse_te:.4f}, "
              f"训练R²={r2_tr:.4f}, 测试R²={r2_te:.4f}, 过拟合差距={mse_te-mse_tr:.4f}")
    return X_tr_s, X_te_s, y_tr, y_te

data_d = split_and_eval(Xd, y_d, "糖尿病数据集")
data_b = split_and_eval(Xb_feat, y_b, "波士顿房价数据集")

# ==================== 7. Lasso 系数条形图 ====================
def plot_lasso_coef(X_arr, y_arr, feature_names, name, filename, alpha=0.1):
    X_tr, X_te, y_tr, y_te = train_test_split(X_arr, y_arr, test_size=0.2, random_state=42)
    sc = StandardScaler(); X_tr_s = sc.fit_transform(X_tr)
    lasso = Lasso(alpha=alpha, max_iter=10000).fit(X_tr_s, y_tr.ravel())
    coefs = lasso.coef_
    plt.figure(figsize=(10, 5))
    plt.bar(range(len(coefs)), coefs)
    plt.xticks(range(len(coefs)), feature_names, rotation=45, ha="right")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("系数值"); plt.title(f"Lasso 系数（{name}, alpha={alpha}）")
    plt.tight_layout(); plt.savefig(filename, dpi=120); plt.show()
    print(f"{name} Lasso 零系数个数: {np.sum(np.abs(coefs) < 1e-8)}/{len(coefs)}")

plot_lasso_coef(Xd, y_d, diabetes.feature_names, "糖尿病", "lasso_coef_diabetes.png")
plot_lasso_coef(Xb_feat, y_b, X_b.columns.tolist(), "波士顿", "lasso_coef_boston.png")

# ==================== 8. 交叉验证找最优 alpha + alpha-R² 曲线 ====================
def cv_alpha_curve(X_arr, y_arr, name, filename):
    alphas = np.logspace(-3, 3, 30)
    X_tr, X_te, y_tr, y_te = train_test_split(X_arr, y_arr, test_size=0.2, random_state=42)
    sc = StandardScaler(); X_tr_s = sc.fit_transform(X_tr)
    results = {}
    for mname, Model in [("Ridge", Ridge), ("Lasso", Lasso)]:
        scores = []
        for a in alphas:
            model = Model(alpha=a, max_iter=10000)
            cv = cross_val_score(model, X_tr_s, y_tr.ravel(), cv=5, scoring="r2")
            scores.append(cv.mean())
        best_idx = int(np.argmax(scores))
        results[mname] = scores
        print(f"{name} {mname} 最优alpha={alphas[best_idx]:.4f}, CV R²={scores[best_idx]:.4f}")
    plt.figure(figsize=(9, 5))
    for mname, scores in results.items():
        plt.plot(alphas, scores, label=mname, marker="o", markersize=3)
        plt.axvline(alphas[int(np.argmax(scores))], linestyle="--", alpha=0.4)
    plt.xscale("log"); plt.xlabel("alpha（对数刻度）"); plt.ylabel("交叉验证 R²")
    plt.title(f"alpha-R² 曲线（{name}）")
    plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(filename, dpi=120); plt.show()
    return results, alphas

res_d, alphas = cv_alpha_curve(Xd, y_d, "糖尿病", "alpha_r2_diabetes.png")
res_b, _ = cv_alpha_curve(Xb_feat, y_b, "波士顿", "alpha_r2_boston.png")

# ==================== 9. 最优 alpha 下三模型测试集对比 ====================
def final_compare(X_arr, y_arr, name):
    X_tr, X_te, y_tr, y_te = train_test_split(X_arr, y_arr, test_size=0.2, random_state=42)
    sc = StandardScaler(); X_tr_s = sc.fit_transform(X_tr); X_te_s = sc.transform(X_te)
    alphas = np.logspace(-3, 3, 30)
    best = {}
    for mname, Model in [("Ridge", Ridge), ("Lasso", Lasso)]:
        gs = GridSearchCV(Model(max_iter=10000), {"alpha": alphas}, cv=5, scoring="r2")
        gs.fit(X_tr_s, y_tr.ravel())
        best[mname] = gs.best_params_["alpha"]
    print(f"\n=== {name} 最优alpha下三模型测试集对比 ===")
    for mname, model in [("线性回归", LinearRegression()),
                         ("Ridge", Ridge(alpha=best["Ridge"])),
                         ("Lasso", Lasso(alpha=best["Lasso"], max_iter=10000))]:
        model.fit(X_tr_s, y_tr.ravel())
        print(f"{mname}: 测试MSE={mean_squared_error(y_te, model.predict(X_te_s)):.4f}, "
              f"测试R²={r2_score(y_te, model.predict(X_te_s)):.4f}")

final_compare(Xd, y_d, "糖尿病")
final_compare(Xb_feat, y_b, "波士顿")