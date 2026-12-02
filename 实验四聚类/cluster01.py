import os
import time
import numpy as np

import matplotlib.pyplot as plt
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial import ConvexHull
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figures")
OUT = os.path.join(BASE, "output")
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

# 中文环境画图的标准开头
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
# 放在文件顶部、全大写命名的常量
FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]
COLORS = [
    "#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2",
    "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC", "#D4A6C8",
    "#8CD17D", "#F1CE63", "#A0CBE8", "#FFBE7D", "#59A14F",
    "#F28E2B", "#E15759", "#76B7B2", "#EDC948", "#B07AA1",
]


def load_data():
    path = os.path.join(BASE, "Mall_Customers.csv")
    df = pd.read_csv(path)
    print("样本数：", len(df), "字段数：", len(df.columns), "缺失值：", df.isna().sum().sum())
    # 用户画像：
    print(df[["Age"] + FEATURES].describe().round(2))
    print(df["Gender"].value_counts())
    return df, df[FEATURES].values


def knee_point(values):
    """曲线拐点：离首尾连线最远的点。"""
    n = len(values)
    x1, y1 = 0, values[0]
    x2, y2 = n - 1, values[-1]
    best_i = 0
    best_d = -1

    for i in range(n):
        d = abs((y2 - y1) * i - (x2 - x1) * values[i] + x2 * y1 - y2 * x1)
        if d > best_d:
            best_d = d
            best_i = i

    return best_i


def choose_k(X):
    ks = list(range(2, 11))
    elbow = []  # 肘部法
    sil = []  # 轮廓系数

    for k in ks:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10,
                       max_iter=300, tol=1e-6, random_state=42)
        model.fit(X)
        elbow.append(model.inertia_)
        sil.append(silhouette_score(X, model.labels_))

    elbow_k = ks[knee_point(elbow)]

    sil_k = ks[0]
    best_sil = sil[0]
    for i in range(len(ks)):
        if sil[i] > best_sil:
            best_sil = sil[i]
            sil_k = ks[i]

    print("\n选 K：肘部 k =", elbow_k, "，轮廓最大 k =", sil_k)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ks, elbow, "o-")
    axes[0].axvline(elbow_k, color="red", linestyle="--")
    axes[0].set_title("肘部法")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("SSE")

    axes[1].plot(ks, sil, "o-")
    axes[1].axvline(sil_k, color="red", linestyle="--")
    axes[1].set_title("轮廓系数")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("轮廓")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "05_选K.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return sil_k


def get_clusters(labels):
    clusters = []
    for lab in labels:
        if lab != -1 and lab not in clusters:
            clusters.append(lab)
    clusters.sort()
    return clusters


def choose_eps(X, min_pts):
    k = min_pts - 1
    # 找每个点最近的k+1个邻居（包含自己），最后一个就是第 k 个近邻
    neighbors = NearestNeighbors(n_neighbors=k + 1)
    neighbors.fit(X)
    distances, _ = neighbors.kneighbors(X)

    k_dist = []
    for i in range(len(distances)):
        k_dist.append(distances[i][-1])
    k_dist.sort()

    knee_eps = k_dist[knee_point(k_dist)]
    print("\nDBSCAN：minPts =", min_pts, "，k =", k)
    print("k-dist 拐点 =", round(knee_eps, 3))

    best_eps = knee_eps
    best_sil = -1

    start_eps = max(0.01, knee_eps - 0.1)

    for i in range(21):
        eps = round(start_eps + 0.01 * i, 2)  #
        labels = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(X)

        if len(get_clusters(labels)) >= 2:
            mask = labels != -1
            sil = silhouette_score(X[mask], labels[mask])
            print(f"eps = {eps:.2f}  簇 = {len(get_clusters(labels))}  "
                  f"噪声 = {(labels == -1).mean() * 100:.1f}%  "
                  f"轮廓 = {sil:.4f}")
            if sil > best_sil:
                best_sil = sil
                best_eps = eps

    print(f"最终 eps = {best_eps:.2f}")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(range(1, len(k_dist) + 1), k_dist)
    ax.axhline(knee_eps, color=COLORS[1], linestyle="--",
               label="拐点候选 " + str(round(knee_eps, 2)))
    ax.axhline(best_eps, color=COLORS[3],
               label="最终 " + str(round(best_eps, 2)))
    ax.set_xlabel("样本（按 k-dist 升序）")
    ax.set_ylabel("第 " + str(k) + " 个近邻距离")
    ax.set_title("k-dist 曲线")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "05_kdist.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return best_eps


def get_metrics(X, labels):
    """只算簇数、噪声率、轮廓系数。"""
    mask = labels != -1
    core_X = X[mask]
    core_labels = labels[mask]
    n = len(get_clusters(labels))
    noise = 1 - len(core_X) / len(X)
    sil = silhouette_score(core_X, core_labels)
    return n, noise, sil


def draw_hull(ax, points, color):
    if len(points) < 3:
        return
    # ConvexHull 求凸包：用最小的凸多边形把这一簇点圈起来
    hull = ConvexHull(points)
    polygon = points[hull.vertices]
    ax.fill(polygon[:, 0], polygon[:, 1], color=color, alpha=0.10)
    ax.plot(polygon[:, 0].tolist() + [polygon[0, 0]],
            polygon[:, 1].tolist() + [polygon[0, 1]], color=color)


def plot_compare(df, scaler, model_km, labels_km, model_kmpp, labels_kmpp, labels_db, labels_ward):
    points = df[FEATURES].values
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    panels = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    items = [
        ("K-means（随机初始化）：簇中心", labels_km, model_km, True),
        ("K-means++：簇中心", labels_kmpp, model_kmpp, True),
        ("DBSCAN：簇边界", labels_db, None, False),
        ("Ward：簇边界", labels_ward, None, False),
    ]

    for p in range(4):
        ax = panels[p]
        title, labels, model, show_centers = items[p]

        for c in get_clusters(labels):
            mask = labels == c
            ax.scatter(points[mask, 0], points[mask, 1], s=22,
                       color=COLORS[c], label="簇 " + str(c))
            draw_hull(ax, points[mask], COLORS[c])

        if -1 in labels:
            mask = labels == -1
            ax.scatter(points[mask, 0], points[mask, 1], s=24,
                       marker="x", color="gray", label="噪声")

        if show_centers:
            centers = scaler.inverse_transform(model.cluster_centers_)
            ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=180,
                       color="black", label="中心")

        ax.set_title(title, fontsize=10)
        ax.set_xlabel("年收入（k$）")
        ax.set_ylabel("消费得分")
        ax.legend(fontsize=7)

    fig.suptitle("四种算法在 Mall 客户数据上的对比")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "05_四算法对比.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_tree(X, k):
    # linkage 先算出层次聚类树，dendrogram 再把它画出来
    Z = linkage(X, method="ward")
    cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2

    fig, ax = plt.subplots(figsize=(10, 4))
    dendrogram(Z, truncate_mode="lastp", p=30, show_contracted=True,
               color_threshold=cut, ax=ax)
    ax.axhline(cut, color=COLORS[3], linestyle="--",
               label="切 " + str(k) + " 簇")
    ax.set_title("Ward 层次聚类树状图")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "05_树状图.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    df, X = load_data()

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    # K-means
    k = choose_k(X_std)
    start = time.time()
    '''
        n_init：做了10次实验
        tol：就是“质心移动小于这个值，我就认为已经收敛，可以提前停止迭代”的阈值
    '''
    model_km = KMeans(n_clusters=k, init="random", n_init=10, max_iter=300, tol=1e-6, random_state=42)
    model_km.fit(X_std)
    '''
        model.labels_            # 长度 200 的数组，每个客户属于哪一类（0 到 k-1）
        model.cluster_centers_   # k 个质心的坐标（在标准化空间里）
        model.inertia_           # 最终的 SSE（簇内平方和）
    '''
    labels_km = model_km.labels_
    time_km = time.time() - start

    # K-means++
    start = time.time()
    model_kmpp = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, tol=1e-6, random_state=42)
    model_kmpp.fit(X_std)
    labels_kmpp = model_kmpp.labels_
    time_kmpp = time.time() - start

    # DBSCAN
    min_pts = 2 * len(FEATURES)
    eps = choose_eps(X_std, min_pts)
    start = time.time()
    labels_db = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(X_std)
    time_db = time.time() - start

    # 层次聚类(聚合聚类)
    start = time.time()
    labels_ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_std)
    time_ward = time.time() - start

    # 性能表（只保留轮廓系数）
    print("\n性能对比")
    print("算法      簇数  噪声率  轮廓    耗时")
    results = []
    names = ["K-means（随机初始化）", "K-means++", "DBSCAN", "ward"]
    labels_list = [labels_km, labels_kmpp, labels_db, labels_ward]
    times = [time_km, time_kmpp, time_db, time_ward]

    for i in range(len(names)):
        n, noise, sil = get_metrics(X_std, labels_list[i])
        print(names[i], n, round(noise * 100, 1), round(sil, 4), round(times[i], 3))
        results.append([names[i], n, round(noise * 100, 1), round(sil, 4), round(times[i], 3)])

    result_df = pd.DataFrame(results, columns=["算法", "簇数", "噪声率", "轮廓", "耗时"])
    result_df.to_csv(os.path.join(OUT, "05_聚类指标.csv"),
                     index=False, encoding="utf-8-sig")

    plot_compare(df, scaler, model_km, labels_km, model_kmpp, labels_kmpp, labels_db, labels_ward)
    plot_tree(X_std, k)

    # 五群画像（用 K-means++ 的结果）
    df["cluster"] = labels_kmpp
    print("\n五群画像")
    print("群  人数  占比  年龄  收入  消费  女性%")
    profile_rows = []

    for c in get_clusters(labels_kmpp):
        sub = df[df["cluster"] == c]
        count = len(sub)
        share = count / len(df) * 100
        age = sub["Age"].mean()
        income = sub["Annual Income (k$)"].mean()
        spend = sub["Spending Score (1-100)"].mean()
        female = (sub["Gender"] == "Female").mean() * 100

        print(c, count, round(share, 1), round(age, 1), round(income, 1),
              round(spend, 1), round(female, 1))
        profile_rows.append([c, count, round(share, 1), round(age, 1),
                             round(income, 1), round(spend, 1), round(female, 1)])

    profile_df = pd.DataFrame(profile_rows, columns=["群", "人数", "占比", "年龄", "收入", "消费", "女性%"])
    profile_df.to_csv(os.path.join(OUT, "05_五群画像.csv"),
                      index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
