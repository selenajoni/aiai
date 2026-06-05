# -*- coding: utf-8 -*-
"""
app.py
综合机器学习应用系统 —— Streamlit 主应用
支持三大场景:
  1. 学生群体划分
  2. 房屋价格预测
  3. 癌症复发诊断
"""
import os
import io
import json
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import matplotlib.pyplot as plt
import matplotlib

import config
import train_models as tm
from database import get_db

# 地图点选 (经纬度合并选取); 未安装时回退为手动输入
try:
    import folium
    from streamlit_folium import st_folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

# 中文字体
for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
          "WenQuanYi Zen Hei", "DejaVu Sans"]:
    matplotlib.rcParams["font.sans-serif"] = [f]
    break
matplotlib.rcParams["axes.unicode_minus"] = False

# =============================================================================
# 全局设置
# =============================================================================
st.set_page_config(
    page_title="智能机器学习应用平台",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* 主容器 */
.main .block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1400px;}

/* 头部品牌区 */
.app-header {
    background: linear-gradient(135deg, #1e40af 0%, #2563eb 50%, #3b82f6 100%);
    color: white; padding: 1.8rem 2rem; border-radius: 14px;
    margin-bottom: 1.4rem; box-shadow: 0 10px 30px rgba(37,99,235,.18);
}
.app-header h1 {color: white; margin: 0; font-size: 1.8rem; font-weight: 700;}
.app-header p {margin: .35rem 0 0; opacity: .92; font-size: .95rem;}

/* KPI 卡片 */
.kpi-card {
    background: white; padding: 1.1rem 1.2rem; border-radius: 12px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 6px rgba(15,23,42,.04);
    height: 100%;
}
.kpi-card .lbl {color:#64748b; font-size:.8rem; font-weight:600;
                text-transform: uppercase; letter-spacing:.05em;}
.kpi-card .val {color:#0f172a; font-size:1.8rem; font-weight:700; margin-top:.2rem;}
.kpi-card .delta {color:#10b981; font-size:.78rem; margin-top:.2rem;}

/* 状态指示 */
.badge {display:inline-block; padding: .22rem .7rem; border-radius:999px;
        font-size:.78rem; font-weight:600;}
.badge-ok    {background:#dcfce7; color:#166534;}
.badge-warn  {background:#fef3c7; color:#92400e;}
.badge-info  {background:#dbeafe; color:#1e40af;}
.badge-danger{background:#fee2e2; color:#991b1b;}

/* 侧栏标题 */
section[data-testid="stSidebar"] .sidebar-title {
    color:#1e293b; font-weight:700; font-size:1.05rem;
    padding: .25rem 0 .75rem; border-bottom:1px solid #e2e8f0; margin-bottom:.6rem;
}

/* 选项卡 */
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {
    background: #f1f5f9; border-radius: 8px 8px 0 0;
    padding: .55rem 1.2rem; font-weight: 600; color:#475569;
}
.stTabs [aria-selected="true"] {background: #2563eb !important; color: white !important;}

/* 按钮 */
.stButton > button[kind="primary"] {
    background: #2563eb; border:0; padding:.55rem 1.4rem; font-weight:600;
}

/* 表格 */
[data-testid="stDataFrame"] {border:1px solid #e2e8f0; border-radius:10px;}

/* 章节标题 */
.sec-title {color:#0f172a; font-weight:700; font-size:1.15rem;
            margin: .5rem 0 .8rem; padding-left: .6rem;
            border-left: 4px solid #2563eb;}

/* 业务结果卡片 */
.result-box {
    background:#f8fafc; border:1px solid #e2e8f0;
    border-radius:10px; padding:1rem 1.2rem; margin-top:.7rem;
}
.result-positive {background:#fef2f2; border-color:#fecaca;}
.result-negative {background:#ecfdf5; border-color:#bbf7d0;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# 工具函数
# =============================================================================
@st.cache_resource(show_spinner=False)
def get_db_cached():
    return get_db()


def ensure_models():
    """首次启动时若模型不存在则自动训练;
    若模型文件存在但因 sklearn 版本不兼容无法加载, 也自动重训。"""
    needed = [config.SCORE_MODEL_FILE, config.HOUSE_MODEL_FILE,
              config.CANCER_MODEL_FILE]
    if not all(os.path.exists(p) for p in needed):
        with st.spinner("首次启动: 正在训练三套机器学习模型, 请稍候 (约 10~30 秒) …"):
            tm.train_all()
        st.success("✅ 模型训练完成")
        return

    # 模型文件存在: 校验能否正常加载 (规避跨 sklearn 版本的 pickle 不兼容)
    try:
        tm.load_score_model()
        tm.load_house_model()
        tm.load_cancer_model()
    except Exception:
        with st.spinner("检测到模型文件与当前环境不兼容, 正在重新训练 …"):
            tm.train_all()
        st.success("✅ 模型已按当前环境重新训练")


def load_meta(meta_file):
    if os.path.exists(meta_file):
        with open(meta_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def kpi(col, label, value, delta=None):
    html = f"""
    <div class="kpi-card">
        <div class="lbl">{label}</div>
        <div class="val">{value}</div>
        {f'<div class="delta">{delta}</div>' if delta else ''}
    </div>
    """
    col.markdown(html, unsafe_allow_html=True)


def render_header(title, desc):
    st.markdown(
        f"""<div class="app-header">
        <h1>🤖 {title}</h1>
        <p>{desc}</p>
        </div>""",
        unsafe_allow_html=True,
    )


def download_df_button(df, filename, label="下载结果 CSV"):
    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(label, data=csv, file_name=filename, mime="text/csv")


# 指标英文 -> 中文显示映射 (用于对比表列名 / KPI 卡片)
METRIC_CN = {
    "silhouette":        "轮廓系数",
    "calinski_harabasz": "CH指数",
    "inertia":           "簇内误差",
    "r2_test":           "测试集R²",
    "r2_train":          "训练集R²",
    "rmse_test":         "测试集均方根误差",
    "mae_test":          "测试集平均绝对误差",
    "accuracy":          "准确率",
    "f1":                "F1分数",
    "precision":         "精确率",
    "recall":            "召回率",
    "auc":               "AUC值",
}


def cn_metric(name):
    """把单个英文指标名转成中文, 未收录的原样返回"""
    return METRIC_CN.get(name, name)


# 选择理由/选择指标文本里出现的英文术语 -> 中文
_SEL_TEXT_CN = [
    ("Silhouette Score", "轮廓系数"),
    ("Silhouette", "轮廓系数"),
    ("Accuracy", "准确率"),
    ("accuracy", "准确率"),
    ("Precision", "精确率"),
    ("Recall", "召回率"),
    ("F1", "F1分数"),
]


def cn_text(s):
    """把一段说明文本里的英文指标术语替换为中文"""
    if not s:
        return s
    for en, zh in _SEL_TEXT_CN:
        s = s.replace(en, zh)
    return s


# 算法英文名 -> 中文名映射
ALGO_CN = {
    "K-Means":            "K均值聚类",
    "Agglomerative":      "层次聚类",
    "DBSCAN":             "DBSCAN密度聚类",
    "LinearRegression":   "线性回归",
    "RandomForest":       "随机森林",
    "GradientBoosting":   "梯度提升树",
    "LogisticRegression": "逻辑回归",
    "KNN":                "K近邻",
    "DecisionTree":       "决策树",
    "SVC":                "支持向量机",
}


def cn_algo(name):
    """算法英文名转中文, 未收录的原样返回"""
    return ALGO_CN.get(name, name)


# =============================================================================
# 评估可视化 (matplotlib)
# =============================================================================
def plot_elbow(elbow):
    """聚类: 肘部法则 (Inertia) + 轮廓系数随 K 变化"""
    ks = elbow["k"]
    fig, ax1 = plt.subplots(figsize=(5.5, 3.2))
    ax1.plot(ks, elbow["inertia"], "o-", color="#2563eb", label="簇内误差")
    ax1.set_xlabel("簇数 K")
    ax1.set_ylabel("簇内误差 (Inertia)", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.axvline(config.N_CLUSTERS, color="#94a3b8", ls="--", lw=1)

    ax2 = ax1.twinx()
    sil = [s if s is not None else np.nan for s in elbow["silhouette"]]
    ax2.plot(ks, sil, "s-", color="#f59e0b", label="轮廓系数")
    ax2.set_ylabel("轮廓系数", color="#f59e0b")
    ax2.tick_params(axis="y", labelcolor="#f59e0b")
    ax1.set_title(f"肘部法则 (虚线 = 选定 K={config.N_CLUSTERS})")
    fig.tight_layout()
    return fig


def plot_regression_scatter(ev):
    """回归: 预测值 vs 真实值散点"""
    y_true = np.array(ev["y_true"])
    y_pred = np.array(ev["y_pred"])
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    ax.scatter(y_true, y_pred, alpha=0.6, color="#2563eb", edgecolor="white", s=45)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color="#ef4444", lw=1.5, label="理想 (y=x)")
    ax.set_xlabel("真实房价")
    ax.set_ylabel("预测房价")
    ax.set_title("预测值 vs 真实值")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm):
    """分类: 混淆矩阵热力图"""
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["无复发", "复发"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("混淆矩阵")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#0f172a",
                    fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_roc(roc):
    """分类: ROC 曲线"""
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot(roc["fpr"], roc["tpr"], color="#2563eb", lw=2,
            label=f"ROC (AUC={roc['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1, label="随机猜测")
    ax.set_xlabel("假正率 (FPR)")
    ax.set_ylabel("真正率 (TPR)")
    ax.set_title("ROC 曲线")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# =============================================================================
# 侧边栏
# =============================================================================
def sidebar_nav():
    db = get_db_cached()
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-title">🤖 智能 ML 应用平台</div>',
            unsafe_allow_html=True
        )

        # 数据库状态
        if db.backend == "mysql":
            st.markdown(
                f'<span class="badge badge-ok">● MySQL 已连接</span>'
                f'<br><small style="color:#64748b">'
                f'{config.DB_CONFIG["host"]}:{config.DB_CONFIG["port"]} '
                f'/ {config.DB_CONFIG["database"]}</small>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="badge badge-warn">● SQLite 兜底</span>'
                '<br><small style="color:#64748b">MySQL 未连通, 已使用本地 SQLite</small>',
                unsafe_allow_html=True,
            )

        st.markdown("---")
        page = st.radio(
            "导航",
            ["🏠 系统首页",
             "🎓 场景一: 学生群体划分",
             "🏠 场景二: 房屋价格预测",
             "🩺 场景三: 癌症复发诊断",
             "⚙️ 模型管理与评估",
             "🗄️ 数据库管理"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.caption("v1.0 · 综合实训项目")
        st.caption("Python 3.7 · scikit-learn · MySQL")

    return page


# =============================================================================
# 页面: 首页
# =============================================================================
def page_home():
    render_header(
        "智能机器学习应用平台",
        "基于 scikit-learn 的一站式 AI 解决方案 · 学生分群 / 房价预测 / 癌症诊断"
    )

    # KPI 概览
    db = get_db_cached()
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "学生分群记录", db.count_table("student_cluster"), "场景 1")
    kpi(c2, "房屋预测记录", db.count_table("house_price"), "场景 2")
    kpi(c3, "病例诊断记录", db.count_table("cancer_diagnosis"), "场景 3")
    kpi(c4, "已部署模型", "3", "聚类 / 回归 / 分类")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sec-title">应用场景介绍</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        ### 🎓 学生群体划分
        - **任务类型**: 无监督聚类
        - **算法对比**: K-Means · 高斯混合模型 (GMM)
        - **群体数量**: 4 类
        - **核心特征**: 语文成绩、数学成绩
        - **输出**: 自动为每位学生打上"学霸/理科优势/文科优势/需关注"标签
        """)
    with c2:
        st.markdown("""
        ### 🏠 房屋价格预测
        - **任务类型**: 监督回归
        - **算法对比**: 线性回归 · 随机森林 · 梯度提升树
        - **核心特征**: 房龄 / 地铁距离 / 便利店数 / 经纬度
        - **输出**: 每平米预测单价 + 全量记录入库
        """)
    with c3:
        st.markdown("""
        ### 🩺 癌症复发诊断
        - **任务类型**: 监督二分类
        - **算法对比**: 逻辑回归 · 随机森林 · GBDT · KNN
        - **核心特征**: 年龄/肿瘤大小/淋巴结/恶性度等 9 个临床指标
        - **输出**: 复发风险评级 + 概率分数
        """)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info(
        "**使用指南**: 通过左侧导航进入各功能页面。每个场景均支持 **单条录入** 与 "
        "**批量 CSV 上传** 两种输入方式, 预测结果将自动落库, 可在 "
        "**数据库管理** 页面进行查询与维护。"
    )


# =============================================================================
# 页面: 场景一 学生分群
# =============================================================================
def page_scenario1():
    render_header("🎓 场景一 · 学生群体划分",
                  "基于学生成绩自动归纳学习特征群体, 支持 4 类标签")
    meta = load_meta(config.SCORE_META_FILE)
    db = get_db_cached()

    # 顶部指标
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "最优算法", cn_algo(meta["best_algo"]))
    kpi(c2, "轮廓系数",
        f"{meta['candidates'][meta['best_algo']]['silhouette']:.4f}")
    kpi(c3, "训练样本", meta["n_samples"])
    kpi(c4, "已分群学生", db.count_table("student_cluster"))

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🧑 单条录入", "📁 批量上传", "🔍 数据查询", "📊 分群可视化"])

    # ---------------- 单条 ----------------
    with tab1:
        with st.form("sc1_one"):
            c1, c2, c3 = st.columns(3)
            sno = c1.text_input("学生编号 (sno)", value="10101")
            ch  = c2.number_input("语文成绩", 0, 100, 85)
            ma  = c3.number_input("数学成绩", 0, 100, 90)
            submit = st.form_submit_button("🚀 划分群体", type="primary")
        if submit:
            df = pd.DataFrame([{"sno": sno, "Chinese": ch, "Math": ma}])
            result = tm.predict_score(df)
            row = result.iloc[0]
            st.markdown(
                f"""<div class="result-box">
                <b>学生 {row['sno']}</b> 已划入群体 <b>#{row['cluster_id']}</b><br>
                标签: <span class="badge badge-info">{row['cluster_label']}</span>
                </div>""", unsafe_allow_html=True)
            n = db.upsert_students(result.to_dict("records"))
            st.toast(f"✅ {n} 条记录已写入数据库", icon="💾")

    # ---------------- 批量 ----------------
    with tab2:
        st.markdown("**上传 CSV** (需包含 `sno, Chinese, Math` 三列):")
        f = st.file_uploader("选择 Score.csv 或同格式文件",
                             type=["csv"], key="sc1_upload")
        sample_col = st.columns([1, 4])
        if sample_col[0].button("📥 加载示例 Score.csv"):
            try:
                df_in = pd.read_csv(os.path.join(config.DATA_DIR, "Score.csv"))
                st.session_state["sc1_preview"] = df_in
            except Exception as e:
                st.error(f"示例文件读取失败: {e}")

        if f is not None:
            try:
                st.session_state["sc1_preview"] = pd.read_csv(f)
            except Exception as e:
                st.error(f"CSV 解析失败: {e}")

        if "sc1_preview" in st.session_state:
            df_in = st.session_state["sc1_preview"]
            st.markdown('<div class="sec-title">输入数据预览</div>',
                        unsafe_allow_html=True)
            st.dataframe(df_in, use_container_width=True, height=200)

            if st.button("🚀 一键分群并入库", type="primary", key="sc1_batch_run"):
                with st.spinner("模型推理中 …"):
                    out = tm.predict_score(df_in)
                    n = db.upsert_students(out.to_dict("records"))
                st.success(f"✅ 已为 {n} 名学生完成分群, 数据已写入数据库")

                # 结果展示
                st.markdown('<div class="sec-title">分群结果</div>',
                            unsafe_allow_html=True)
                st.dataframe(out, use_container_width=True)

                # 群体分布
                dist = out.groupby("cluster_label").size().reset_index(name="count")
                ch = alt.Chart(dist).mark_bar().encode(
                    x=alt.X("cluster_label:N", title="群体标签",
                            axis=alt.Axis(labelAngle=-15)),
                    y=alt.Y("count:Q", title="人数"),
                    color=alt.Color("cluster_label:N", legend=None),
                    tooltip=["cluster_label", "count"],
                ).properties(height=280)
                st.altair_chart(ch, use_container_width=True)

                download_df_button(out, "分群结果.csv")

    # ---------------- 查询 ----------------
    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**按群体标签查询**")
            all_labels = ["全部"] + sorted(
                db.query_students_by_cluster()["cluster_label"].unique().tolist())
            sel = st.selectbox("选择群体", all_labels)
            df_q = db.query_students_by_cluster(sel)
            st.dataframe(df_q, use_container_width=True, height=350)
            if not df_q.empty:
                st.caption(f"共 {len(df_q)} 条记录")
                download_df_button(df_q, f"查询_{sel}.csv", "下载本次查询结果")
        with c2:
            st.markdown("**按学生编号查询**")
            sno = st.text_input("学生编号", value="")
            if sno:
                df_q = db.query_student_by_sno(sno)
                if df_q.empty:
                    st.warning(f"未找到学号 {sno} 的记录")
                else:
                    row = df_q.iloc[0]
                    st.markdown(
                        f"""<div class="result-box">
                        <b>学号</b>: {row['sno']}<br>
                        <b>语文</b>: {row['chinese']} &nbsp;
                        <b>数学</b>: {row['math']}<br>
                        <b>群体编号</b>: #{row['cluster_id']}<br>
                        <b>群体标签</b>: <span class="badge badge-info">{row['cluster_label']}</span>
                        </div>""", unsafe_allow_html=True)

    # ---------------- 可视化 ----------------
    with tab4:
        df_all = db.query_students_by_cluster()
        if df_all.empty:
            st.info("暂无分群数据, 请先在 '批量上传' 标签页提交数据。")
        else:
            scatter = alt.Chart(df_all).mark_circle(size=120, opacity=0.75).encode(
                x=alt.X("chinese:Q", title="语文成绩", scale=alt.Scale(domain=[40, 105])),
                y=alt.Y("math:Q", title="数学成绩", scale=alt.Scale(domain=[40, 105])),
                color=alt.Color("cluster_label:N", title="群体"),
                tooltip=["sno", "chinese", "math", "cluster_label"],
            ).properties(height=440, title="学生群体二维分布图")
            st.altair_chart(scatter, use_container_width=True)

            st.markdown('<div class="sec-title">各群体成绩统计</div>',
                        unsafe_allow_html=True)
            stat = df_all.groupby("cluster_label").agg(
                人数=("sno", "count"),
                语文均分=("chinese", "mean"),
                数学均分=("math", "mean"),
                语文中位数=("chinese", "median"),
                数学中位数=("math", "median"),
            ).round(2).reset_index()
            st.dataframe(stat, use_container_width=True)


# =============================================================================
# 页面: 场景二 房价预测
# =============================================================================
def page_scenario2():
    render_header("🏠 场景二 · 房屋价格预测",
                  "基于地理与房产参数的智能价格估算系统")
    meta = load_meta(config.HOUSE_META_FILE)
    db = get_db_cached()

    c1, c2, c3, c4 = st.columns(4)
    best = meta["best_algo"]
    kpi(c1, "最优算法", cn_algo(best))
    kpi(c2, "测试集 R²", f"{meta['candidates'][best]['r2_test']:.4f}")
    kpi(c3, "测试集均方根误差", f"{meta['candidates'][best]['rmse_test']:.3f}")
    kpi(c4, "已预测房屋", db.count_table("house_price"))

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🏘 单条预测", "📁 批量上传", "🔍 数据查询", "🗺 地理分布"])

    # ---------------- 单条 ----------------
    with tab1:
        DEFAULT_LAT, DEFAULT_LNG = 24.97, 121.54

        # 第一步: 经纬度合并选取 —— 在地图上点击即可自动获取坐标
        if HAS_FOLIUM:
            st.markdown("**第一步 · 在地图上点击选择房屋位置** (经纬度自动获取, 无需手填)")
            sel_lat, sel_lng = st.session_state.get(
                "sc2_latlng", (DEFAULT_LAT, DEFAULT_LNG))
            fmap = folium.Map(location=[sel_lat, sel_lng], zoom_start=13)
            folium.Marker([sel_lat, sel_lng], tooltip="当前选定位置",
                          icon=folium.Icon(color="blue", icon="home",
                                           prefix="fa")).add_to(fmap)
            map_state = st_folium(fmap, height=360, key="sc2_map")
            if map_state and map_state.get("last_clicked"):
                sel_lat = map_state["last_clicked"]["lat"]
                sel_lng = map_state["last_clicked"]["lng"]
                st.session_state["sc2_latlng"] = (sel_lat, sel_lng)
            st.info(f"📍 已选坐标 → 纬度 {sel_lat:.5f}，经度 {sel_lng:.5f}")
        else:
            st.warning("未安装 streamlit-folium, 暂以手动方式输入坐标。"
                       "安装后可直接在地图上点选: `pip install streamlit-folium folium`")
            cc1, cc2 = st.columns(2)
            sel_lat = cc1.number_input("纬度", 24.0, 26.0, DEFAULT_LAT, format="%.5f")
            sel_lng = cc2.number_input("经度", 120.0, 122.0, DEFAULT_LNG, format="%.5f")

        # 第二步: 其余房屋参数
        st.markdown("**第二步 · 填写房屋参数并预测**")
        with st.form("sc2_one"):
            c1, c2, c3 = st.columns(3)
            hid = c1.text_input("房屋编号", value="30001")
            age = c2.number_input("房龄 (年)", 0.0, 100.0, 15.0, 0.1)
            dist = c3.number_input("距最近捷运站 (米)", 0.0, 10000.0, 500.0, 1.0)
            stores = st.number_input("附近便利店数量", 0, 20, 5)
            submit = st.form_submit_button("🚀 预测价格", type="primary")
        if submit:
            lat, lng = sel_lat, sel_lng
            df = pd.DataFrame([{
                "house_id": hid,
                "X2 house age": age,
                "X3 distance to the nearest MRT station": dist,
                "X4 number of convenience stores": stores,
                "X5 latitude": lat,
                "X6 longitude": lng,
            }])
            out = tm.predict_house(df)
            price = float(out["predicted_price"].iloc[0])

            st.markdown(
                f"""<div class="result-box">
                <b>房屋 {hid}</b> 预测单价: 
                <span style="font-size:1.6rem;color:#2563eb;font-weight:700;">
                {price:.2f}</span> (每平米)<br>
                <small style="color:#64748b">基于 {cn_algo(best)} 模型,
                测试集 R² = {meta['candidates'][best]['r2_test']:.4f}</small>
                </div>""", unsafe_allow_html=True)

            # 入库 (使用与表结构匹配的列名)
            row = {
                "house_id": hid,
                "house_age": age,
                "distance_to_mrt": dist,
                "num_stores": stores,
                "latitude": lat,
                "longitude": lng,
                "predicted_price": price,
            }
            db.upsert_houses([row])
            st.toast("✅ 预测结果已入库", icon="💾")

    # ---------------- 批量 ----------------
    with tab2:
        st.markdown("**上传 CSV** (需包含 `house_id` 及 X2~X6 五个特征列):")
        f = st.file_uploader("选择 House.csv 或同格式文件",
                             type=["csv"], key="sc2_upload")
        if st.columns([1, 4])[0].button("📥 加载示例 House.csv"):
            try:
                st.session_state["sc2_preview"] = pd.read_csv(
                    os.path.join(config.DATA_DIR, "House.csv"))
            except Exception as e:
                st.error(f"示例文件读取失败: {e}")
        if f is not None:
            try:
                st.session_state["sc2_preview"] = pd.read_csv(f)
            except Exception as e:
                st.error(f"CSV 解析失败: {e}")

        if "sc2_preview" in st.session_state:
            df_in = st.session_state["sc2_preview"]
            st.markdown('<div class="sec-title">输入数据预览</div>',
                        unsafe_allow_html=True)
            st.dataframe(df_in, use_container_width=True, height=200)

            if st.button("🚀 一键预测并入库", type="primary", key="sc2_batch_run"):
                with st.spinner("模型推理中 …"):
                    out = tm.predict_house(df_in)
                    rows = []
                    for _, r in out.iterrows():
                        rows.append({
                            "house_id": r["house_id"],
                            "house_age": r["X2 house age"],
                            "distance_to_mrt": r["X3 distance to the nearest MRT station"],
                            "num_stores": r["X4 number of convenience stores"],
                            "latitude": r["X5 latitude"],
                            "longitude": r["X6 longitude"],
                            "predicted_price": r["predicted_price"],
                        })
                    n = db.upsert_houses(rows)
                st.success(f"✅ 已预测 {n} 套房屋的价格, 数据已写入数据库")

                st.markdown('<div class="sec-title">预测结果</div>',
                            unsafe_allow_html=True)
                st.dataframe(out, use_container_width=True)

                # 价格分布直方图
                ch = alt.Chart(out).mark_bar().encode(
                    x=alt.X("predicted_price:Q", bin=alt.Bin(maxbins=15),
                            title="预测单价"),
                    y=alt.Y("count()", title="房屋数量"),
                    color=alt.value("#2563eb"),
                ).properties(height=260, title="预测价格分布")
                st.altair_chart(ch, use_container_width=True)

                download_df_button(out, "房价预测结果.csv")

    # ---------------- 查询 ----------------
    with tab3:
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("**按房屋编号查询**")
            hid = st.text_input("房屋编号", value="")
            if hid:
                df_q = db.query_house_by_id(hid)
                if df_q.empty:
                    st.warning(f"未找到 {hid}")
                else:
                    row = df_q.iloc[0]
                    st.markdown(
                        f"""<div class="result-box">
                        <b>{row['house_id']}</b><br>
                        房龄: {row['house_age']} 年 &nbsp;
                        距捷运: {float(row['distance_to_mrt']):.1f} m<br>
                        便利店: {row['num_stores']} 家 &nbsp;
                        经纬度: ({row['latitude']}, {row['longitude']})<br>
                        <b>预测单价</b>: 
                        <span style="color:#2563eb;font-size:1.3rem;font-weight:700;">
                        {float(row['predicted_price']):.2f}</span>
                        </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown("**全量查询**")
            df_all = db.query_all_houses()
            st.dataframe(df_all, use_container_width=True, height=350)
            st.caption(f"共 {len(df_all)} 条记录")
            if not df_all.empty:
                download_df_button(df_all, "所有房屋价格.csv")

    # ---------------- 地理分布 ----------------
    with tab4:
        df_all = db.query_all_houses()
        if df_all.empty:
            st.info("暂无预测数据")
        else:
            map_df = df_all.rename(columns={"latitude": "lat", "longitude": "lon"})[
                ["lat", "lon", "predicted_price"]].copy()
            map_df["lat"] = map_df["lat"].astype(float)
            map_df["lon"] = map_df["lon"].astype(float)
            st.map(map_df, zoom=11)
            st.caption("地图标记位置 = 房屋经纬度")


# =============================================================================
# 页面: 场景三 癌症诊断
# =============================================================================
def page_scenario3():
    render_header("🩺 场景三 · 癌症复发诊断",
                  "基于临床体检指标的乳腺癌复发风险智能评估")
    meta = load_meta(config.CANCER_META_FILE)
    db = get_db_cached()

    c1, c2, c3, c4 = st.columns(4)
    best = meta["best_algo"]
    kpi(c1, "最优算法", cn_algo(best))
    kpi(c2, "F1分数", f"{meta['candidates'][best]['f1']:.4f}")
    auc = meta["candidates"][best].get("auc")
    kpi(c3, "AUC值", f"{auc:.4f}" if auc else "N/A")
    kpi(c4, "已诊断病例", db.count_table("cancer_diagnosis"))

    tab1, tab2, tab3 = st.tabs(["🧑‍⚕️ 单条录入", "📁 批量上传", "🔍 数据查询"])

    # 取值字典 (基于训练数据)
    AGE_OPTS = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79"]
    MENOPAUSE_OPTS = ["lt40", "ge40", "premeno"]
    TUMOR_SIZE_OPTS = ["0-4", "5-9", "10-14", "15-19", "20-24", "25-29",
                       "30-34", "35-39", "40-44", "45-49", "50-54"]
    INV_NODES_OPTS = ["0-2", "3-5", "6-8", "9-11", "12-14", "15-17", "24-26"]
    NODE_CAPS_OPTS = ["no", "yes"]
    BREAST_OPTS = ["left", "right"]
    QUAD_OPTS = ["central", "left_low", "left_up", "right_low", "right_up"]
    IRRADIAT_OPTS = ["no", "yes"]

    # ---------------- 单条 ----------------
    with tab1:
        with st.form("sc3_one"):
            c1, c2, c3 = st.columns(3)
            pno = c1.text_input("病例编号 (pno)", value="2001")
            age = c2.selectbox("年龄段", AGE_OPTS, index=2)
            men = c3.selectbox("更年期状态", MENOPAUSE_OPTS, index=2)
            c1, c2, c3 = st.columns(3)
            ts  = c1.selectbox("肿瘤大小", TUMOR_SIZE_OPTS, index=4)
            inv = c2.selectbox("侵犯淋巴结数", INV_NODES_OPTS, index=0)
            ncap = c3.selectbox("淋巴结包膜浸润", NODE_CAPS_OPTS, index=0)
            c1, c2, c3 = st.columns(3)
            deg = c1.selectbox("恶性程度", [1, 2, 3], index=1)
            br  = c2.selectbox("左/右乳", BREAST_OPTS, index=0)
            bq  = c3.selectbox("病灶象限", QUAD_OPTS, index=1)
            irr = st.selectbox("是否放疗", IRRADIAT_OPTS, index=0)
            submit = st.form_submit_button("🚀 诊断分析", type="primary")
        if submit:
            row = {
                "pno": pno, "age": age, "menopause": men,
                "tumor-size": ts, "inv-nodes": inv, "node-caps": ncap,
                "deg-malig": deg, "breast": br, "breast-quad": bq,
                "irradiat": irr,
            }
            df_in = pd.DataFrame([row])
            out = tm.predict_cancer(df_in)
            r = out.iloc[0]
            risk = float(r["risk_score"])
            box_cls = "result-positive" if r["diagnosis"] == "复发风险高" else "result-negative"
            badge_cls = "badge-danger" if r["diagnosis"] == "复发风险高" else "badge-ok"
            st.markdown(
                f"""<div class="result-box {box_cls}">
                <b>病例 {pno}</b><br>
                诊断结果: <span class="badge {badge_cls}">{r['diagnosis']}</span><br>
                复发概率: <b style="font-size:1.5rem; color:#1e293b;">
                {risk:.2%}</b><br>
                <small style="color:#64748b">
                ⚠ 仅作为辅助决策参考, 最终诊断须由专业医生判定</small>
                </div>""", unsafe_allow_html=True)

            # 入库
            db.upsert_cancers([{
                "pno": pno, "age": age, "menopause": men,
                "tumor_size": ts, "inv_nodes": inv, "node_caps": ncap,
                "deg_malig": deg, "breast": br, "breast_quad": bq,
                "irradiat": irr, "diagnosis": r["diagnosis"],
                "risk_score": risk,
            }])
            st.toast("✅ 诊断结果已入库", icon="💾")

    # ---------------- 批量 ----------------
    with tab2:
        st.markdown("**上传 TXT/CSV** (需包含 `pno` 及 9 个临床特征列):")
        f = st.file_uploader("选择 Cancer.txt 或同格式文件",
                             type=["txt", "csv"], key="sc3_upload")
        if st.columns([1, 4])[0].button("📥 加载示例 Cancer.txt"):
            try:
                st.session_state["sc3_preview"] = pd.read_csv(
                    os.path.join(config.DATA_DIR, "Cancer.txt"))
            except Exception as e:
                st.error(f"示例文件读取失败: {e}")
        if f is not None:
            try:
                st.session_state["sc3_preview"] = pd.read_csv(f)
            except Exception as e:
                st.error(f"文件解析失败: {e}")

        if "sc3_preview" in st.session_state:
            df_in = st.session_state["sc3_preview"]
            st.markdown('<div class="sec-title">输入数据预览</div>',
                        unsafe_allow_html=True)
            st.dataframe(df_in, use_container_width=True, height=220)

            if st.button("🚀 一键诊断并入库", type="primary", key="sc3_batch_run"):
                with st.spinner("模型推理中 …"):
                    out = tm.predict_cancer(df_in)
                    out_db = out.rename(columns={
                        "tumor-size": "tumor_size",
                        "inv-nodes":  "inv_nodes",
                        "node-caps":  "node_caps",
                        "deg-malig":  "deg_malig",
                        "breast-quad": "breast_quad",
                    })
                    cols_needed = ["pno", "age", "menopause", "tumor_size",
                                   "inv_nodes", "node_caps", "deg_malig",
                                   "breast", "breast_quad", "irradiat",
                                   "diagnosis", "risk_score"]
                    n = db.upsert_cancers(out_db[cols_needed].to_dict("records"))
                st.success(f"✅ 已完成 {n} 例诊断, 结果已入库")

                st.markdown('<div class="sec-title">诊断结果</div>',
                            unsafe_allow_html=True)

                # 高亮显示
                def _color(v):
                    if v == "复发风险高":
                        return "background-color:#fee2e2; color:#991b1b; font-weight:600"
                    return "background-color:#dcfce7; color:#166534; font-weight:600"
                styled = out.style.map(_color, subset=["diagnosis"]).format(
                    {"risk_score": "{:.2%}"})
                st.dataframe(styled, use_container_width=True)

                # 风险分布
                ch = alt.Chart(out).mark_bar().encode(
                    x=alt.X("risk_score:Q", bin=alt.Bin(step=0.1),
                            title="复发概率区间"),
                    y=alt.Y("count():Q", title="病例数"),
                    color=alt.Color("diagnosis:N",
                                    scale=alt.Scale(domain=["复发风险高", "无复发迹象"],
                                                    range=["#dc2626", "#10b981"])),
                ).properties(height=260, title="病例复发风险分布")
                st.altair_chart(ch, use_container_width=True)

                download_df_button(out, "癌症诊断结果.csv")

    # ---------------- 查询 ----------------
    with tab3:
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("**按病例编号查询**")
            pno = st.text_input("病例编号", value="")
            if pno:
                df_q = db.query_cancer_by_pno(pno)
                if df_q.empty:
                    st.warning(f"未找到 {pno}")
                else:
                    row = df_q.iloc[0]
                    risk = float(row["risk_score"])
                    box_cls = "result-positive" if row["diagnosis"] == "复发风险高" else "result-negative"
                    st.markdown(
                        f"""<div class="result-box {box_cls}">
                        <b>病例编号</b>: {row['pno']}<br>
                        年龄: {row['age']} &nbsp; 更年期: {row['menopause']}<br>
                        肿瘤大小: {row['tumor_size']} &nbsp;
                        侵犯淋巴结: {row['inv_nodes']}<br>
                        包膜浸润: {row['node_caps']} &nbsp;
                        恶性度: {row['deg_malig']}<br>
                        部位: {row['breast']} / {row['breast_quad']} &nbsp;
                        放疗: {row['irradiat']}<br><br>
                        <b>诊断</b>: {row['diagnosis']}<br>
                        <b>复发概率</b>: <span style="color:#2563eb;font-size:1.3rem;
                        font-weight:700;">{risk:.2%}</span>
                        </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown("**全量查询**")
            df_all = db.query_all_cancers()
            st.dataframe(df_all, use_container_width=True, height=380)
            st.caption(f"共 {len(df_all)} 条记录")
            if not df_all.empty:
                download_df_button(df_all, "所有病例诊断.csv")


# =============================================================================
# 页面: 模型管理
# =============================================================================
def page_models():
    render_header("⚙️ 模型管理与评估",
                  "查看三套模型的算法对比 · 选择依据 · 一键重训")

    c1, c2 = st.columns([3, 1])
    with c2:
        if st.button("🔄 重新训练全部模型", type="primary"):
            with st.spinner("模型训练中 …"):
                t0 = time.time()
                tm.train_all()
                cost = time.time() - t0
            st.success(f"✅ 重训完成, 耗时 {cost:.1f} s")
            st.rerun()

    for label, meta_file in [
        ("🎓 场景一 学生分群", config.SCORE_META_FILE),
        ("🏠 场景二 房价预测", config.HOUSE_META_FILE),
        ("🩺 场景三 癌症诊断", config.CANCER_META_FILE),
    ]:
        meta = load_meta(meta_file)
        if not meta:
            continue
        st.markdown(f'<div class="sec-title">{label}</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown(f"**最优算法**: <span class='badge badge-info'>"
                        f"{cn_algo(meta['best_algo'])}</span>", unsafe_allow_html=True)
            st.markdown(f"**选择指标**: {cn_text(meta['metric_for_selection'])}")
            st.markdown(f"**训练样本量**: {meta['n_samples']}")
        with c2:
            st.markdown("**选择理由**:")
            st.info(cn_text(meta["selection_reason"]))

        # 算法对比表
        rows = []
        for algo, m in meta["candidates"].items():
            row = {"算法": cn_algo(algo)}
            for k, v in m.items():
                if isinstance(v, (int, float)) and v is not None:
                    row[cn_metric(k)] = round(v, 4)
            rows.append(row)
        cmp_df = pd.DataFrame(rows)

        # 最优算法标记
        def _highlight(row):
            if row["算法"] == cn_algo(meta["best_algo"]):
                return ["background-color:#dbeafe; font-weight:600"] * len(row)
            return [""] * len(row)
        st.dataframe(cmp_df.style.apply(_highlight, axis=1),
                     use_container_width=True)

        # 评估可视化
        st.markdown("**📈 模型评估可视化**")
        if "elbow" in meta:                       # 场景一: 肘部图
            pc1, pc2 = st.columns([3, 2])
            with pc1:
                st.pyplot(plot_elbow(meta["elbow"]))
            with pc2:
                st.caption("肘部法则: 随着 K 增大簇内误差持续下降, 在 K=4 "
                           "附近趋于平缓 (肘部), 同时轮廓系数较高, 故选 K=4。")
        if "eval_scatter" in meta:                # 场景二: 预测 vs 真实
            pc1, pc2 = st.columns([3, 2])
            with pc1:
                st.pyplot(plot_regression_scatter(meta["eval_scatter"]))
            with pc2:
                st.caption("点越贴近红色对角线 (y=x), 说明预测越准确。"
                           "整体分布在对角线附近, 与 R² 指标一致。")
        if "confusion_matrix" in meta and "roc" in meta:   # 场景三: 混淆矩阵 + ROC
            pc1, pc2 = st.columns(2)
            with pc1:
                st.pyplot(plot_confusion_matrix(meta["confusion_matrix"]))
            with pc2:
                st.pyplot(plot_roc(meta["roc"]))
            st.caption("混淆矩阵展示四类预测结果 (对角线为预测正确); "
                       "ROC 曲线越靠左上、AUC 越接近 1, 分类能力越强。")

        st.markdown("<br>", unsafe_allow_html=True)


# =============================================================================
# 页面: 数据库管理
# =============================================================================
def page_database():
    render_header("🗄️ 数据库管理", "查看 / 清空业务数据表")
    db = get_db_cached()

    st.markdown(f"**当前后端**: `{db.backend.upper()}`")
    if db.backend == "mysql":
        st.markdown(
            f"**MySQL 连接**: `{config.DB_CONFIG['user']}@"
            f"{config.DB_CONFIG['host']}:{config.DB_CONFIG['port']}` · "
            f"数据库: `{config.DB_CONFIG['database']}`")
    else:
        st.warning(f"MySQL 不可用, 已自动使用 SQLite 文件: {config.SQLITE_PATH}")
        if db.last_error:
            st.caption(f"原因: {db.last_error}")

    st.markdown('<div class="sec-title">业务表统计</div>', unsafe_allow_html=True)
    rows = [
        {"表名": "student_cluster",    "说明": "场景1 学生分群结果",
         "记录数": db.count_table("student_cluster")},
        {"表名": "house_price",        "说明": "场景2 房屋价格预测",
         "记录数": db.count_table("house_price")},
        {"表名": "cancer_diagnosis",   "说明": "场景3 癌症诊断结果",
         "记录数": db.count_table("cancer_diagnosis")},
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.markdown('<div class="sec-title">数据操作</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, table, label in [
        (c1, "student_cluster", "清空 学生分群"),
        (c2, "house_price",     "清空 房屋价格"),
        (c3, "cancer_diagnosis", "清空 癌症诊断"),
    ]:
        if col.button(f"🗑️ {label}", key=f"clr_{table}"):
            db.truncate_table(table)
            st.success(f"✅ 已清空 {table}")
            st.rerun()

    st.markdown('<div class="sec-title">MySQL DDL (schema.sql)</div>',
                unsafe_allow_html=True)
    with open(os.path.join(config.BASE_DIR, "schema.sql"), "r",
              encoding="utf-8") as f:
        sql_text = f.read()
    st.code(sql_text, language="sql")


# =============================================================================
# 入口
# =============================================================================
def main():
    ensure_models()
    page = sidebar_nav()
    if page.startswith("🏠 系统首页"):
        page_home()
    elif "场景一" in page:
        page_scenario1()
    elif "场景二" in page:
        page_scenario2()
    elif "场景三" in page:
        page_scenario3()
    elif "模型管理" in page:
        page_models()
    elif "数据库" in page:
        page_database()


if __name__ == "__main__":
    main()
