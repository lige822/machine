"""决策树算法工程师实验。

安装依赖：
    pip install numpy pandas matplotlib scikit-learn

运行方式：
    python decision_tree_experiment.py

输出内容：
    1. 裸树指标
    2. 三种参数配置的模型对比表
    3. max_depth 和 min_samples_split 预剪枝曲线
    4. cost_complexity_pruning_path 后剪枝曲线
    5. 最终模型选型结果
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "decision_tree_output"
OUTPUT_DIR.mkdir(exist_ok=True)

# 设置中文字体；系统缺少对应字体时仍可正常运行，只影响中文显示效果。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# ==================== 1. 数据加载与划分 ====================

def load_dataset(dataset_name):
    """使用 sklearn 加载标准数据集，并进行分层划分。"""
    if dataset_name == "iris":
        dataset = load_iris()
    elif dataset_name == "wine":
        dataset = load_wine()
    else:
        raise ValueError(f"不支持的数据集：{dataset_name}")

    # 转为 DataFrame，便于检查字段、缺失值和类别分布。
    features = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    labels = pd.Series(dataset.target, name="target")

    # sklearn 内置数据无缺失值；保留检查步骤以符合规范流程。
    if features.isnull().any().any():
        features = features.fillna(features.median(numeric_only=True))

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.30,
        random_state=42,
        stratify=labels,
    )

    dataset_info = {
        "dataset": dataset_name,
        "samples": len(features),
        "features": features.shape[1],
        "classes": labels.nunique(),
        "missing_values": int(features.isnull().sum().sum()),
        "train_samples": len(x_train),
        "test_samples": len(x_test),
    }
    return x_train, x_test, y_train, y_test, dataset_info


def model_metrics(model, x_train, x_test, y_train, y_test):
    """统一计算模型指标，避免各实验重复代码。"""
    depth = model.get_depth() if hasattr(model, "get_depth") else model.depth()
    leaves = model.get_n_leaves() if hasattr(model, "get_n_leaves") else model.leaves()
    return {
        "train_accuracy": accuracy_score(y_train, model.predict(x_train)),
        "test_accuracy": accuracy_score(y_test, model.predict(x_test)),
        "depth": depth,
        "leaves": leaves,
    }


# ==================== 2. ID3 C4.5 CART 简化实现 ====================

def entropy(labels):
    """计算信息熵。"""
    #信息熵公式：H = -Σ p_i · log₂(p_i)
    probabilities = np.bincount(labels) / len(labels)
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities)))


def gini(labels):
    """计算基尼不纯度。"""
    #公式：Gini = 1 − Σ p_i²。
    probabilities = np.bincount(labels) / len(labels)
    return float(1 - np.sum(probabilities ** 2))


@dataclass
class TreeNode:
    prediction: int
    feature: int | None = None
    threshold: float | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None

    @property
    def is_leaf(self):
        return self.feature is None


class SimpleDecisionTree:
    """用于对比 ID3、C4.5、CART 分裂准则的简化二叉树。"""

    def __init__(self, criterion):
        self.criterion = criterion
        self.root = None

    def _impurity(self, labels):
        return gini(labels) if self.criterion == "gini" else entropy(labels)
    #加权子不纯度"
    def _split_score(self, parent, left, right):
        weighted_impurity = (
            len(left) / len(parent) * self._impurity(left)
            + len(right) / len(parent) * self._impurity(right)
        )
        #"信息增益（父纯度 - 子加权纯度）"
        gain = self._impurity(parent) - weighted_impurity
        #"C4.5：增益 ÷ 分裂信息熵 = 增益率  "
        if self.criterion != "gain_ratio":
            return gain

        branch_labels = np.array([0] * len(left) + [1] * len(right))
        split_information = entropy(branch_labels)
        return gain / split_information if split_information > 0 else 0.0

    def fit(self, features, labels):
        features = np.asarray(features)
        labels = np.asarray(labels, dtype=int)
        self.root = self._build(features, labels)
        return self

    def _build(self, features, labels):
        prediction = int(np.argmax(np.bincount(labels)))
        node = TreeNode(prediction=prediction)
        if len(np.unique(labels)) == 1:
            return node
        " 遍历所有特征 × 所有阈值，找最佳分裂"
        best_score = 0.0
        best_feature = None
        best_threshold = None
        best_mask = None

        for feature_index in range(features.shape[1]):
            values = np.unique(features[:, feature_index])
            thresholds = (values[:-1] + values[1:]) / 2
            for threshold in thresholds:
                mask = features[:, feature_index] <= threshold
                if mask.all() or (~mask).all():
                    continue
                score = self._split_score(labels, labels[mask], labels[~mask])
                if score > best_score:
                    best_score = score
                    best_feature = feature_index
                    best_threshold = float(threshold)
                    best_mask = mask

        if best_mask is None:
            return node

        node.feature = best_feature
        node.threshold = best_threshold
        node.left = self._build(features[best_mask], labels[best_mask])
        node.right = self._build(features[~best_mask], labels[~best_mask])
        return node

    def predict(self, features):
        return np.array([self._predict_one(row) for row in np.asarray(features)])

    def _predict_one(self, row):
        node = self.root
        while not node.is_leaf:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.prediction

    def depth(self):
        def visit(node):
            if node.is_leaf:
                return 0
            return 1 + max(visit(node.left), visit(node.right))
        return visit(self.root)

    def leaves(self):
        def visit(node):
            if node.is_leaf:
                return 1
            return visit(node.left) + visit(node.right)
        return visit(self.root)


# ==================== 3. 裸树模型 ====================

def train_bare_tree(x_train, x_test, y_train, y_test):
    """训练一棵无深度限制的默认 CART 裸树。"""
    model = DecisionTreeClassifier(random_state=42)
    model.fit(x_train, y_train)
    result = model_metrics(model, x_train, x_test, y_train, y_test)
    result.update({
        "stage": "裸树",
        "model": "CART 默认基尼",
        "parameters": "criterion=gini, max_depth=None, min_samples_split=2",
    })
    return model, result


# ==================== 4. 三种算法与三组配置对比 ====================

def compare_three_algorithms(x_train, x_test, y_train, y_test):
    """在相同数据划分下比较 ID3、C4.5 和 CART。"""
    algorithm_settings = [
        ("ID3", "information_gain", SimpleDecisionTree("entropy")),
        ("C4.5", "gain_ratio", SimpleDecisionTree("gain_ratio")),
        ("CART", "gini", SimpleDecisionTree("gini")),
    ]

    results = []
    for model_name, criterion, model in algorithm_settings:
        model.fit(x_train, y_train)
        result = model_metrics(model, x_train, x_test, y_train, y_test)
        result.update({
            "stage": "三算法对比",
            "model": model_name,
            "parameters": f"criterion={criterion}, max_depth=None",
        })
        results.append(result)
    return results


def compare_three_configs(x_train, x_test, y_train, y_test):
    """比较三组差异明确的 sklearn CART 超参数配置。"""
    model_settings = [
        (
            "CART 默认裸树",
            "criterion=gini, max_depth=None",
            DecisionTreeClassifier(criterion="gini", random_state=42),
        ),
        (
            "限制深度 CART",
            "criterion=gini, max_depth=3",
            DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42),
        ),
        (
            "叶节点约束 CART",
            "criterion=gini, min_samples_leaf=5",
            DecisionTreeClassifier(
                criterion="gini",
                min_samples_leaf=5,
                random_state=42,
            ),
        ),
    ]

    results = []
    for model_name, parameters, model in model_settings:
        model.fit(x_train, y_train)
        result = model_metrics(model, x_train, x_test, y_train, y_test)
        result.update({
            "stage": "三配置对比",
            "model": model_name,
            "parameters": parameters,
        })
        results.append(result)
    return results


# ==================== 5. 预剪枝实验 ====================

def scan_parameter(x_train, x_test, y_train, y_test, parameter_name, values):
    """扫描一个预剪枝参数，返回每个取值的训练/测试准确率。"""
    rows = []
    for value in values:
        model = DecisionTreeClassifier(random_state=42, **{parameter_name: value})
        model.fit(x_train, y_train)
        metrics = model_metrics(model, x_train, x_test, y_train, y_test)
        rows.append({
            "parameter": parameter_name,
            "value": value,
            **metrics,
        })
    return pd.DataFrame(rows)


def best_scan_row(scan_table):
    """测试准确率优先；并列时选择更简单的树。"""
    ordered = scan_table.sort_values(
        ["test_accuracy", "depth", "leaves"],
        ascending=[False, True, True],
    )
    return ordered.iloc[0]


def plot_pre_pruning(dataset_name, depth_table, split_table):
    """绘制两种预剪枝参数曲线，并标注甜点位置。"""
    best_depth = best_scan_row(depth_table)
    best_split = best_scan_row(split_table)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(depth_table["value"], depth_table["train_accuracy"], marker="o", label="训练集")
    axes[0].plot(depth_table["value"], depth_table["test_accuracy"], marker="o", label="测试集")
    axes[0].scatter(best_depth["value"], best_depth["test_accuracy"], color="red", zorder=3)
    axes[0].annotate(
        f"甜点 depth={int(best_depth['value'])}",
        (best_depth["value"], best_depth["test_accuracy"]),
        xytext=(8, -18),
        textcoords="offset points",
    )
    axes[0].set(title="max_depth 扫描", xlabel="max_depth", ylabel="准确率")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(split_table["value"], split_table["train_accuracy"], marker="o", label="训练集")
    axes[1].plot(split_table["value"], split_table["test_accuracy"], marker="o", label="测试集")
    axes[1].scatter(best_split["value"], best_split["test_accuracy"], color="red", zorder=3)
    axes[1].annotate(
        f"甜点 split={int(best_split['value'])}",
        (best_split["value"], best_split["test_accuracy"]),
        xytext=(8, -18),
        textcoords="offset points",
    )
    axes[1].set(title="min_samples_split 扫描", xlabel="min_samples_split", ylabel="准确率")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(f"{dataset_name} 预剪枝参数扫描")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{dataset_name}_pre_pruning.png", dpi=180)
    plt.close(fig)
    return best_depth, best_split


def pre_pruning_experiment(dataset_name, x_train, x_test, y_train, y_test):
    depth_table = scan_parameter(
        x_train, x_test, y_train, y_test,
        parameter_name="max_depth",
        values=range(1, 15),
    )
    split_table = scan_parameter(
        x_train, x_test, y_train, y_test,
        parameter_name="min_samples_split",
        values=range(2, 25),
    )

    best_depth, best_split = plot_pre_pruning(dataset_name, depth_table, split_table)
    depth_table.to_csv(OUTPUT_DIR / f"{dataset_name}_max_depth.csv", index=False, encoding="utf-8-sig")
    split_table.to_csv(OUTPUT_DIR / f"{dataset_name}_min_samples_split.csv", index=False, encoding="utf-8-sig")

    # 同时使用两个最优参数训练最终预剪枝候选模型。
    model = DecisionTreeClassifier(
        max_depth=int(best_depth["value"]),
        min_samples_split=int(best_split["value"]),
        random_state=42,
    )
    model.fit(x_train, y_train)
    result = model_metrics(model, x_train, x_test, y_train, y_test)
    result.update({
        "stage": "预剪枝",
        "model": "最优预剪枝模型",
        "parameters": (
            f"max_depth={int(best_depth['value'])}, "
            f"min_samples_split={int(best_split['value'])}"
        ),
    })
    return result


# ==================== 6. 后剪枝实验 ====================

def post_pruning_experiment(dataset_name, x_train, x_test, y_train, y_test):
    """使用 sklearn 官方代价复杂度路径扫描完整 alpha 序列。"""
    base_tree = DecisionTreeClassifier(random_state=42)
    path = base_tree.cost_complexity_pruning_path(x_train, y_train)
    alphas = path.ccp_alphas

    rows = []
    for alpha in alphas:
        model = DecisionTreeClassifier(ccp_alpha=float(alpha), random_state=42)
        model.fit(x_train, y_train)
        rows.append({
            "alpha": float(alpha),
            **model_metrics(model, x_train, x_test, y_train, y_test),
        })

    alpha_table = pd.DataFrame(rows)
    best_alpha = best_scan_row(alpha_table.rename(columns={"alpha": "value"}))
    best_alpha_value = float(best_alpha["value"])

    plt.figure(figsize=(8, 5))
    plt.plot(alpha_table["alpha"], alpha_table["train_accuracy"], marker="o", label="训练集")
    plt.plot(alpha_table["alpha"], alpha_table["test_accuracy"], marker="o", label="测试集")
    plt.scatter(best_alpha_value, best_alpha["test_accuracy"], color="red", zorder=3)
    plt.annotate(
        f"最优 alpha={best_alpha_value:.5f}",
        (best_alpha_value, best_alpha["test_accuracy"]),
        xytext=(8, -18),
        textcoords="offset points",
    )
    plt.xlabel("ccp_alpha")
    plt.ylabel("准确率")
    plt.title(f"{dataset_name} 代价复杂度后剪枝")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{dataset_name}_post_pruning.png", dpi=180)
    plt.close()
    alpha_table.to_csv(OUTPUT_DIR / f"{dataset_name}_alpha_path.csv", index=False, encoding="utf-8-sig")

    model = DecisionTreeClassifier(ccp_alpha=best_alpha_value, random_state=42)
    model.fit(x_train, y_train)
    result = model_metrics(model, x_train, x_test, y_train, y_test)
    result.update({
        "stage": "后剪枝",
        "model": "最优后剪枝模型",
        "parameters": f"ccp_alpha={best_alpha_value:.8f}",
    })
    return result


# ==================== 7. 最终选型 ====================

def select_final_model(dataset_name, candidates):
    """准确率优先；并列时优先选择深度更小、叶节点更少的模型。"""
    table = pd.DataFrame(candidates)
    table.insert(0, "dataset", dataset_name)
    table = table.sort_values(
        ["test_accuracy", "depth", "leaves"],
        ascending=[False, True, True],
    )
    best = table.iloc[0]

    print(f"\n=== {dataset_name} 最终选型 ===")
    print(f"最优模型：{best['model']}")
    print(f"参数：{best['parameters']}")
    print(f"训练准确率：{best['train_accuracy']:.3f}")
    print(f"测试准确率：{best['test_accuracy']:.3f}")
    print(f"深度：{int(best['depth'])}，叶节点数：{int(best['leaves'])}")
    print("选型原则：测试准确率优先；准确率并列时选择结构更简单的模型。")
    return table, best.to_dict()


def run_dataset(dataset_name):
    x_train, x_test, y_train, y_test, dataset_info = load_dataset(dataset_name)

    _, bare_result = train_bare_tree(x_train, x_test, y_train, y_test)
    algorithm_results = compare_three_algorithms(x_train, x_test, y_train, y_test)
    config_results = compare_three_configs(x_train, x_test, y_train, y_test)
    pre_result = pre_pruning_experiment(dataset_name, x_train, x_test, y_train, y_test)
    post_result = post_pruning_experiment(dataset_name, x_train, x_test, y_train, y_test)

    # 默认 CART 在裸树和配置对比中重复，因此只保留一次进入最终候选表。
    candidates = [bare_result] + algorithm_results + config_results[1:] + [pre_result, post_result]
    result_table, best_model = select_final_model(dataset_name, candidates)
    return dataset_info, result_table, best_model


def main():
    dataset_rows = []
    all_results = []
    final_rows = []

    for dataset_name in ("iris", "wine"):
        dataset_info, result_table, best_model = run_dataset(dataset_name)
        dataset_rows.append(dataset_info)
        all_results.append(result_table)
        final_rows.append(best_model)

    pd.DataFrame(dataset_rows).to_csv(
        OUTPUT_DIR / "dataset_summary.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(all_results, ignore_index=True).to_csv(
        OUTPUT_DIR / "all_model_results.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(final_rows).to_csv(
        OUTPUT_DIR / "final_selection.csv", index=False, encoding="utf-8-sig"
    )
    print(f"\n全部结果和图表已保存至：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
