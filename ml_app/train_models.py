# -*- coding: utf-8 -*-
"""
train_models.py
三场景模型训练与最优模型选择
- 场景1: 学生分群 (2 种聚类算法对比, 取 Silhouette 最高者)
- 场景2: 房价预测 (3 种回归算法对比, 取 R² 最高者)
- 场景3: 癌症复发诊断 (3 种分类算法对比, 取 F1 最高者)

每个最优模型连同其预处理器、特征列、评估指标全部 pickle 持久化
"""
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             mean_squared_error, mean_absolute_error,
                             r2_score, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                              RandomForestClassifier, GradientBoostingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import config


# =============================================================================
# 通用工具
# =============================================================================
def _midpoint(rng):
    """ '30-39' -> 34.5 ; '0-2' -> 1.0"""
    if pd.isna(rng):
        return np.nan
    s = str(rng).strip()
    if "-" in s:
        a, b = s.split("-")
        try:
            return (float(a) + float(b)) / 2.0
        except ValueError:
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


# =============================================================================
# 场景 1  学生分群
# =============================================================================
def train_scenario1(train_csv=None):
    train_csv = train_csv or config.SCORE_TRAIN_FILE
    df = pd.read_csv(train_csv)
    X = df[["Chinese", "Math"]].values.astype(float)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    candidates = {}

    # ---------- 算法 1: K-Means ----------
    km = KMeans(n_clusters=config.N_CLUSTERS, n_init=20, random_state=42)
    km_labels = km.fit_predict(Xs)
    candidates["K-Means"] = {
        "model": km,
        "labels": km_labels,
        "silhouette": float(silhouette_score(Xs, km_labels)),
        "calinski_harabasz": float(calinski_harabasz_score(Xs, km_labels)),
        "inertia": float(km.inertia_),
    }

    # ---------- 算法 2: 层次聚类 (凝聚式) ----------
    agg = AgglomerativeClustering(n_clusters=config.N_CLUSTERS, linkage="ward")
    agg_labels = agg.fit_predict(Xs)
    candidates["Agglomerative"] = {
        "model": agg,
        "labels": agg_labels,
        "silhouette": float(silhouette_score(Xs, agg_labels)),
        "calinski_harabasz": float(calinski_harabasz_score(Xs, agg_labels)),
    }

    # ---------- 最优选择: Silhouette 越大越好 ----------
    best_name = max(candidates, key=lambda k: candidates[k]["silhouette"])
    best_pack = candidates[best_name]
    best_labels = best_pack["labels"]

    # ---------- 计算簇中心 (用于打标签 + 推理) ----------
    # 注意: 层次聚类没有 cluster_centers_ 属性, 需要手动按标签求每个簇的均值
    centers_scaled = np.array([
        Xs[best_labels == c].mean(axis=0) for c in range(config.N_CLUSTERS)
    ])
    centers_orig = scaler.inverse_transform(centers_scaled)

    label_map = _build_cluster_labels(centers_orig)

    # ---------- 保存模型包 ----------
    bundle = {
        "best_algo": best_name,
        "model":     best_pack["model"],
        "scaler":    scaler,
        "label_map": label_map,
        "centers_scaled": centers_scaled.tolist(),   # 推理时按最近中心分配
        "centers_original_scale": centers_orig.tolist(),
        "features":  ["Chinese", "Math"],
    }
    joblib.dump(bundle, config.SCORE_MODEL_FILE)

    # 元数据 (供模型管理页面展示)
    meta = {
        "scenario": "学生群体划分 (聚类)",
        "best_algo": best_name,
        "metric_for_selection": "Silhouette Score (越大越好)",
        "n_clusters": config.N_CLUSTERS,
        "n_samples": int(len(df)),
        "candidates": {
            name: {k: v for k, v in pack.items() if k not in ("model", "labels")}
            for name, pack in candidates.items()
        },
        "label_map": label_map,
        "centers": centers_orig.tolist(),
        "selection_reason": (
            f"K-Means 与 层次聚类(Agglomerative) 两种算法均设 K=4, 在标准化后的成绩特征上训练。"
            f"按 Silhouette Score 比较, {best_name} 得分最高 "
            f"({candidates[best_name]['silhouette']:.4f}), 簇间分离度与簇内紧密度最佳, "
            f"故选为最优模型。"
        ),
    }

    # 肘部法则数据 (供前端画 肘部图 / 轮廓系数随 K 变化图)
    ks, inertias, sils = list(range(1, 9)), [], []
    for k in ks:
        km_k = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        inertias.append(float(km_k.inertia_))
        sils.append(float(silhouette_score(Xs, km_k.labels_)) if k >= 2 else None)
    meta["elbow"] = {"k": ks, "inertia": inertias, "silhouette": sils}

    with open(config.SCORE_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def _build_cluster_labels(centers):
    """根据 4 个簇中心 (语文, 数学) 自动生成可读标签"""
    centers = np.asarray(centers)
    # 用 0/1 二值划分 (高/低) 来描述 4 个象限
    median_chinese = np.median(centers[:, 0])
    median_math    = np.median(centers[:, 1])
    label_map = {}
    for cid, (ch, ma) in enumerate(centers):
        ch_h = ch >= median_chinese
        ma_h = ma >= median_math
        if ch_h and ma_h:
            tag = "学霸型(语数均强)"
        elif ch_h and not ma_h:
            tag = "文科优势型(语强数弱)"
        elif (not ch_h) and ma_h:
            tag = "理科优势型(数强语弱)"
        else:
            tag = "需重点关注型(语数均弱)"
        label_map[int(cid)] = f"{tag} 语{ch:.0f}/数{ma:.0f}"
    # 处理重名 (极端情况下两个簇命中同一象限)
    seen = {}
    for cid, name in label_map.items():
        base = name.split(" ")[0]
        seen[base] = seen.get(base, 0) + 1
    return label_map


# =============================================================================
# 场景 2  房屋价格回归
# =============================================================================
HOUSE_FEATURES = [
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude",
]
HOUSE_TARGET = "Y house price of unit area"


def train_scenario2(train_csv=None):
    train_csv = train_csv or config.HOUSE_TRAIN_FILE
    df = pd.read_csv(train_csv)
    X = df[HOUSE_FEATURES].values.astype(float)
    y = df[HOUSE_TARGET].values.astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    candidates = {}

    def _eval(name, est, x_tr, y_tr, x_te, y_te, needs_scale):
        est.fit(x_tr, y_tr)
        pred_te = est.predict(x_te)
        pred_tr = est.predict(x_tr)
        candidates[name] = {
            "model": est,
            "needs_scale": needs_scale,
            "r2_test":   float(r2_score(y_te, pred_te)),
            "r2_train":  float(r2_score(y_tr, pred_tr)),
            "rmse_test": float(np.sqrt(mean_squared_error(y_te, pred_te))),
            "mae_test":  float(mean_absolute_error(y_te, pred_te)),
        }

    # ---------- 算法 1: 多元线性回归 ----------
    _eval("LinearRegression", LinearRegression(),
          X_train_s, y_train, X_test_s, y_test, True)

    # ---------- 算法 2: 随机森林 ----------
    _eval("RandomForest", RandomForestRegressor(
            n_estimators=200, max_depth=None, random_state=42, n_jobs=-1),
          X_train, y_train, X_test, y_test, False)

    # ---------- 算法 3: 梯度提升树 ----------
    _eval("GradientBoosting", GradientBoostingRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42),
          X_train, y_train, X_test, y_test, False)

    # ---------- 最优选择: 测试集 R² 越大越好 ----------
    best_name = max(candidates, key=lambda k: candidates[k]["r2_test"])
    best_pack = candidates[best_name]

    bundle = {
        "best_algo":   best_name,
        "model":       best_pack["model"],
        "scaler":      scaler,
        "needs_scale": best_pack["needs_scale"],
        "features":    HOUSE_FEATURES,
    }
    joblib.dump(bundle, config.HOUSE_MODEL_FILE)

    meta = {
        "scenario": "房屋价格预测 (回归)",
        "best_algo": best_name,
        "metric_for_selection": "测试集 R² (越大越好)",
        "n_samples": int(len(df)),
        "test_size": 0.2,
        "candidates": {
            name: {k: v for k, v in pack.items() if k not in ("model", "needs_scale")}
            for name, pack in candidates.items()
        },
        "selection_reason": (
            f"对 LinearRegression / RandomForest / GradientBoosting 三种回归算法 "
            f"以 80%/20% 划分训练集与测试集，使用同一随机种子保证可比性。"
            f"线性模型对特征做标准化处理，树模型直接使用原始尺度。"
            f"按测试集 R² 比较, {best_name} 最高 ({candidates[best_name]['r2_test']:.4f}), "
            f"RMSE={candidates[best_name]['rmse_test']:.3f}, "
            f"对该地区房价的非线性走势拟合效果最佳, 故选为最优模型。"
        ),
    }

    # 预测值 vs 真实值数据 (供前端画 回归散点图)
    x_te = X_test_s if best_pack["needs_scale"] else X_test
    pred_te = best_pack["model"].predict(x_te)
    meta["eval_scatter"] = {
        "y_true": [float(v) for v in y_test],
        "y_pred": [float(v) for v in pred_te],
    }

    with open(config.HOUSE_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


# =============================================================================
# 场景 3  癌症复发诊断
# =============================================================================
CANCER_CATEGORICAL = ["menopause", "node_caps", "breast", "breast_quad", "irradiat"]
CANCER_NUMERIC     = ["age_mid", "tumor_size_mid", "inv_nodes_mid", "deg_malig"]


def _cancer_preprocess(df):
    """将原始癌症数据转为模型可用的数值矩阵"""
    df = df.copy()
    # 列名兼容: 原始训练数据用 'tumor-size', 预测数据 csv 也是这种格式
    df.columns = [c.replace("-", "_") for c in df.columns]
    df["age_mid"]        = df["age"].apply(_midpoint)
    df["tumor_size_mid"] = df["tumor_size"].apply(_midpoint)
    df["inv_nodes_mid"]  = df["inv_nodes"].apply(_midpoint)
    df["deg_malig"]      = df["deg_malig"].astype(float)
    # 缺失值填默认
    for c in CANCER_CATEGORICAL:
        df[c] = df[c].fillna("unknown").astype(str)
    df = df.dropna(subset=CANCER_NUMERIC).reset_index(drop=True)
    return df


def train_scenario3(train_txt=None):
    train_txt = train_txt or config.CANCER_TRAIN_FILE
    df = pd.read_csv(train_txt)
    df.columns = [c.replace("-", "_") for c in df.columns]
    df = _cancer_preprocess(df)

    y = (df["Class"].astype(str).str.strip() == "recurrence-events").astype(int).values
    X = df[CANCER_NUMERIC + CANCER_CATEGORICAL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    # OneHotEncoder 兼容旧版 sklearn (Py3.7 常配 sklearn 0.22~0.24)
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), CANCER_NUMERIC),
        ("cat", ohe, CANCER_CATEGORICAL),
    ])

    candidates = {}

    def _eval(name, est):
        pipe = Pipeline([("pre", preprocessor), ("clf", est)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else pred
        candidates[name] = {
            "model": pipe,
            "accuracy":  float(accuracy_score(y_test, pred)),
            "f1":        float(f1_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall":    float(recall_score(y_test, pred, zero_division=0)),
            "auc":       float(roc_auc_score(y_test, proba)) if len(set(y_test)) > 1 else None,
        }

    # ---------- 算法 1: 逻辑回归 ----------
    _eval("LogisticRegression", LogisticRegression(max_iter=1000, random_state=42))

    # ---------- 算法 2: 随机森林 ----------
    _eval("RandomForest", RandomForestClassifier(
        n_estimators=300, max_depth=None, random_state=42,
        class_weight="balanced", n_jobs=-1))

    # ---------- 算法 3: 梯度提升树 ----------
    _eval("GradientBoosting", GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42))

    # ---------- 算法 4 (附加): KNN ----------
    _eval("KNN", KNeighborsClassifier(n_neighbors=7))

    # ---------- 最优选择: F1 优先 (类别不平衡场景关键指标) ----------
    best_name = max(candidates, key=lambda k: candidates[k]["f1"])
    best_pack = candidates[best_name]

    bundle = {
        "best_algo": best_name,
        "model":     best_pack["model"],
        "features":  CANCER_NUMERIC + CANCER_CATEGORICAL,
    }
    joblib.dump(bundle, config.CANCER_MODEL_FILE)

    meta = {
        "scenario": "癌症复发诊断 (二分类)",
        "best_algo": best_name,
        "metric_for_selection": "F1 (类别不平衡, 优于 accuracy)",
        "n_samples": int(len(df)),
        "pos_rate":  float(y.mean()),
        "test_size": 0.2,
        "candidates": {
            name: {k: v for k, v in pack.items() if k != "model"}
            for name, pack in candidates.items()
        },
        "selection_reason": (
            f"针对癌症复发(正例)与未复发(负例)的二分类问题, 共训练 4 种算法: "
            f"LogisticRegression / RandomForest / GradientBoosting / KNN。"
            f"考虑到正负样本比例不均衡 (正例占比 {y.mean():.2%}), "
            f"模型选择以 F1 为主要指标 (兼顾 Precision 与 Recall) 而非 Accuracy。"
            f"经评估, {best_name} 在测试集 F1={candidates[best_name]['f1']:.4f}, "
            f"AUC={candidates[best_name].get('auc') or 0:.4f}, "
            f"表现最优, 故选为最终模型。"
        ),
    }

    # 混淆矩阵 + ROC 曲线数据 (供前端画 分类评估图)
    best_pipe = best_pack["model"]
    pred = best_pipe.predict(X_test)
    proba = best_pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, pred)
    fpr, tpr, _ = roc_curve(y_test, proba)
    meta["confusion_matrix"] = cm.tolist()
    meta["roc"] = {
        "fpr": [float(v) for v in fpr],
        "tpr": [float(v) for v in tpr],
        "auc": float(roc_auc_score(y_test, proba)),
    }

    with open(config.CANCER_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


# =============================================================================
# 推理工具 (供 Streamlit 调用)
# =============================================================================
def load_score_model():
    return joblib.load(config.SCORE_MODEL_FILE)


def load_house_model():
    return joblib.load(config.HOUSE_MODEL_FILE)


def load_cancer_model():
    return joblib.load(config.CANCER_MODEL_FILE)


def predict_score(df):
    """df: DataFrame with columns sno, Chinese, Math -> returns df with cluster_id/cluster_label"""
    bundle = load_score_model()
    Xs = bundle["scaler"].transform(df[["Chinese", "Math"]].values.astype(float))

    model = bundle["model"]
    if hasattr(model, "predict"):
        # K-Means 有 predict, 直接用
        labels = model.predict(Xs)
    else:
        # 层次聚类没有 predict: 分配到最近的簇中心
        centers = np.array(bundle["centers_scaled"])
        # 计算每个样本到 4 个中心的距离, 取最近的
        dists = np.linalg.norm(Xs[:, None, :] - centers[None, :, :], axis=2)
        labels = dists.argmin(axis=1)

    out = df.copy()
    out["cluster_id"]    = labels.astype(int)
    out["cluster_label"] = [bundle["label_map"][int(c)] for c in labels]
    return out


def predict_house(df):
    """df: DataFrame with the 5 X features (no X1, no Y) -> returns df + predicted_price"""
    bundle = load_house_model()
    X = df[bundle["features"]].values.astype(float)
    if bundle["needs_scale"]:
        X = bundle["scaler"].transform(X)
    pred = bundle["model"].predict(X)
    out = df.copy()
    out["predicted_price"] = np.round(pred, 4)
    return out


def predict_cancer(df):
    """df with raw cancer columns -> df + diagnosis + risk_score"""
    bundle = load_cancer_model()
    proc = _cancer_preprocess(df)
    X = proc[CANCER_NUMERIC + CANCER_CATEGORICAL]
    pred  = bundle["model"].predict(X)
    proba = bundle["model"].predict_proba(X)[:, 1] if hasattr(bundle["model"], "predict_proba") else pred
    out = df.copy()
    out["diagnosis"]  = ["复发风险高" if p == 1 else "无复发迹象" for p in pred]
    out["risk_score"] = np.round(proba, 4)
    return out


# =============================================================================
# 一键全量训练
# =============================================================================
def train_all():
    return {
        "scenario1": train_scenario1(),
        "scenario2": train_scenario2(),
        "scenario3": train_scenario3(),
    }


if __name__ == "__main__":
    print("=" * 70)
    print("开始训练所有场景模型 …")
    print("=" * 70)
    meta = train_all()
    for k, v in meta.items():
        print(f"\n[{k}] 最优算法 = {v['best_algo']}")
        print(f"      理由 = {v['selection_reason']}")
    print("\n✅ 全部模型训练完成, 已保存至:", config.MODEL_DIR)
