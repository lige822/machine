# -*- coding: utf-8 -*-
"""Titanic KNN、决策树、SVM + 调参 + 融合。

这份代码对应任务三的两步要求：
    第 1 步：3 个以上模型实现与调参
        - KNN：调 n_neighbors、weights
        - 决策树：调 max_depth、min_samples_leaf
        - SVM：调 C、gamma
        - 用 GridSearchCV 做 5 折交叉验证，自动选最好的参数
    第 2 步：融合模型的实现
        - 软投票 Voting：三个模型输出概率，取平均
        - Stacking：三个模型的 5 折 OOF 概率作为新特征，
          再训练一个逻辑回归作为“组合器”（它只负责合并，不算第 4 个基模型）

为什么选这三个基模型：
    KNN、决策树、SVM 都是分类模型，和 Titanic 的“生还/未生还”直接匹配。
    聚类是无监督学习，没有标签；线性回归预测连续值，不适合直接做 0/1 分类。

运行（在 6/ 目录下）：
    python final_model.py

数据：
    data/titanic_raw.csv
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "titanic_raw.csv"
OUT = ROOT / "output"
FIG = ROOT / "figures"
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    """读取原始数据，做最基础的清洗。"""
    df = pd.read_csv(DATA)

    # 1. 删除完全重复的行
    df = df.drop_duplicates().copy()

    # 2. 120 岁明显是录入错误，先当成缺失；Age 再用中位数补
    df.loc[df["Age"] > 100, "Age"] = np.nan
    df["Age"] = df["Age"].fillna(df["Age"].median())

    # 3. Embarked 只缺 2 条，用众数 S 补
    df["Embarked"] = df["Embarked"].fillna("S")

    # 4. 把文字类别变成数字，方便 KNN/SVM 计算距离
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    return df


def base_models_and_grids():
    """返回三个基模型，以及每个模型要尝试的参数。

    GridSearchCV 会自动把这些参数组合都跑一遍，不用自己写 for 循环。
    """
    knn = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier()),
    ])
    knn_grid = {
        "model__n_neighbors": [3, 5, 7, 9],
        "model__weights": ["uniform", "distance"],
    }

    tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    tree_grid = {
        "max_depth": [3, 4, 5, 6],
        "min_samples_leaf": [5, 10, 20],
    }

    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
    ])
    svm_grid = {
        "model__C": [0.1, 1.0, 10.0],
        "model__gamma": ["scale", 0.01, 0.1],
    }

    return {
        "KNN": (knn, knn_grid),
        "决策树": (tree, tree_grid),
        "SVM": (svm, svm_grid),
    }


def tune_base_models(X_train, y_train):
    """第 1 步：对三个基模型做网格搜索 + 5 折交叉验证。"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tuned_models = {}
    best_info = {}

    for name, (model, grid) in base_models_and_grids().items():
        search = GridSearchCV(
            model,
            param_grid=grid,
            scoring="f1",       # 用 F1 选参数，因为生还/未生还都要兼顾
            cv=cv,
            n_jobs=1,           #  加速
        )
        search.fit(X_train, y_train)

        tuned_models[name] = search.best_estimator_
        best_info[name] = {
            "best_params": search.best_params_,
            "cv_f1": search.best_score_,
        }
        print(f"\n[调参] {name}")
        print(f"  最佳参数：{search.best_params_}")
        print(f"  5 折 CV F1：{search.best_score_:.4f}")

    return tuned_models, best_info


def build_fusion_models(tuned_models):
    """第 2 步：用调好的三个基模型做软投票和 Stacking。"""
    estimators = list(tuned_models.items())

    # 软投票：三个模型输出“生还概率”，取平均，再按 0.5 判类
    voting = VotingClassifier(
        estimators=estimators,
        voting="soft",
        n_jobs=1,
    )

    # Stacking：三个基模型的 OOF 概率作为新特征，再训练一个逻辑回归来组合
    # 这个逻辑回归只是“组合器”，不是第 4 个基模型；三个基模型仍是 KNN、决策树、SVM
    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        cv=5,                       # 生成 OOF 概率的折数
        stack_method="predict_proba",
        n_jobs=1,
    )

    return {
        "软投票 Voting": voting,
        "Stacking": stacking,
    }


def evaluate(name, model, X_train, y_train, X_test, y_test):
    """训练、预测、算测试集指标。"""
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    return {
        "模型": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "AUC": roc_auc_score(y_test, prob),
        "pred": pred,
        "prob": prob,
    }


def draw_confusion(results, y_test):
    """画 5 个模型（3 个基模型 + 2 个融合）的混淆矩阵。"""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, r in zip(axes.flat, results):
        cm = confusion_matrix(y_test, r["pred"], labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=15, color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["预测未生还", "预测生还"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["真实未生还", "真实生还"])
        ax.set_title(f"{r['模型']}\nF1={r['F1']:.3f}  AUC={r['AUC']:.3f}", fontsize=10)
    for ax in axes.flat[len(results):]:
        ax.axis("off")
    fig.suptitle("基模型与融合模型的混淆矩阵（测试集）", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "三模型混淆矩阵.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_metrics(results):
    """画指标柱状图。"""
    metrics = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
    x = np.arange(len(metrics))
    width = 0.15
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, r in enumerate(results):
        vals = [r[m] for m in metrics]
        bars = ax.bar(x + (i - 2) * width, vals, width, label=r["模型"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                    ha="center", fontsize=6.8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("得分")
    ax.set_title("基模型与融合模型测试集指标对比")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "三模型指标.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)

    df = load_data()

    # 只选 7 个容易解释的特征
    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    X = df[features]
    y = df["Survived"]

    # 80% 训练、20% 测试；stratify 保证两边生还比例接近
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    print("=" * 72)
    print(f"数据：{len(df)} 人；训练 {len(X_train)} 人，测试 {len(X_test)} 人")
    print(f"特征：{features}")
    print("=" * 72)

    # 第 1 步：三个基模型调参
    tuned_models, best_info = tune_base_models(X_train, y_train)

    # 第 2 步：用调好的模型做融合
    fusion_models = build_fusion_models(tuned_models)

    # 统一评估：3 个基模型 + 2 个融合模型
    results = []
    for name, model in tuned_models.items():
        r = evaluate(name, model, X_train, y_train, X_test, y_test)
        r["CV_F1"] = best_info[name]["cv_f1"]
        results.append(r)

    print("\n" + "=" * 72)
    print("融合模型")
    print("=" * 72)
    for name, model in fusion_models.items():
        # 融合模型也做一次 5 折 CV，方便和基模型对比
        cv_scores = cross_val_score(
            model, X_train, y_train,
            cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
            scoring="f1",
        )
        r = evaluate(name, model, X_train, y_train, X_test, y_test)
        r["CV_F1"] = cv_scores.mean()
        results.append(r)
        print(f"{name}：测试 F1={r['F1']:.4f}，AUC={r['AUC']:.4f}，5 折 CV F1={r['CV_F1']:.4f}")

    # 结果表
    table = pd.DataFrame([
        {k: v for k, v in r.items() if k not in ("pred", "prob")}
        for r in results
    ])
    table = table[["模型", "Accuracy", "Precision", "Recall", "F1", "AUC", "CV_F1"]]
    table.to_csv(OUT / "三模型对比.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("最终结果（测试集，按 F1 排序）")
    print("=" * 72)
    print("说明：Stacking 第二层的逻辑回归只是“组合器”，不计入三个基模型。\n")
    print(table.sort_values("F1", ascending=False).round(4).to_string(index=False))

    draw_confusion(results, y_test)
    draw_metrics(results)

    print("\n指标表：output/三模型对比.csv")
    print("图片：figures/三模型混淆矩阵.png、figures/三模型指标.png")
    print("=" * 72)


if __name__ == "__main__":
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    main()
