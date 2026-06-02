# 智能机器学习应用平台

> 《机器学习应用开发综合实训》项目  
> 一站式 AI 解决方案 —— 学生分群 · 房价预测 · 癌症复发诊断

---

## 一、项目概述

本系统采用 **Python + scikit-learn + Streamlit + MySQL** 技术栈，针对 3 个真实业务场景构建端到端的机器学习应用：

| 编号 | 场景 | 任务类型 | 算法对比 | 最优指标 |
|---|---|---|---|---|
| 1 | 学生群体划分 | 聚类 (4 群体) | K-Means, GaussianMixture | Silhouette Score |
| 2 | 房屋价格预测 | 回归 | LinearRegression, RandomForest, GradientBoosting | 测试集 R² |
| 3 | 癌症复发诊断 | 二分类 | LogisticRegression, RandomForest, GradientBoosting, KNN | F1 (类别不平衡) |

---

## 二、目录结构

```
ml_app/
├── app.py              # Streamlit 主应用 (UI + 业务流转)
├── train_models.py     # 三场景模型训练 + 推理工具
├── database.py         # 数据库访问层 (MySQL 主, SQLite 兜底)
├── config.py           # 配置文件 (DB 连接 / 文件路径)
├── schema.sql          # MySQL 建库建表 DDL
├── requirements.txt    # 依赖清单
├── README.md
├── .streamlit/
│   └── config.toml     # Streamlit 主题配置
├── data/               # 训练/预测数据
│   ├── Score_train.csv         (附件1)
│   ├── Score.csv               (附件2)
│   ├── House_Training.csv      (附件3)
│   ├── House.csv               (附件4)
│   ├── breast-cancer-train.txt (附件5)
│   └── Cancer.txt              (附件6)
└── models/             # 训练完毕的模型包 (运行后生成)
    ├── score_model.pkl   + score_meta.json
    ├── house_model.pkl   + house_meta.json
    └── cancer_model.pkl  + cancer_meta.json
```

---

## 三、环境准备

### 1. Python 依赖

> 实训要求 Python 3.7。`requirements.txt` 已锁定与 Py3.7 兼容的版本。

```bash
pip install -r requirements.txt
```

### 2. MySQL 初始化

确认 MySQL 服务在运行后，执行：

```bash
mysql -u root -p < schema.sql
```

> 这会创建数据库 `ml_app` 及 3 张业务表 `student_cluster` / `house_price` / `cancer_diagnosis`。

如需修改连接参数，编辑 `config.py` 中的 `DB_CONFIG`，或通过环境变量覆盖：

```bash
export MYSQL_HOST=127.0.0.1
export MYSQL_PORT=3306
export MYSQL_USER=root
export MYSQL_PASSWORD=root
export MYSQL_DB=ml_app
```

> **兜底机制**：若启动时 MySQL 连接失败，系统会自动切换到本地 SQLite (`ml_app.db`)，
> 便于在缺少 MySQL 环境的机器上演示。生产环境可在 `config.py` 中关闭
> `ALLOW_SQLITE_FALLBACK`。

---

## 四、运行步骤

### 1. 训练模型（可选；首次运行 app 时会自动训练）

```bash
python train_models.py
```

输出示例：

```
[scenario1] 最优算法 = K-Means       (Silhouette 0.4317)
[scenario2] 最优算法 = RandomForest  (R² 0.6188, RMSE 8.308)
[scenario3] 最优算法 = GradientBoosting (F1 0.8148, AUC 0.9143)
```

### 2. 启动 Web 系统

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

---

## 五、功能页面一览

| 页面 | 说明 |
|---|---|
| 🏠 系统首页 | KPI 概览、场景介绍 |
| 🎓 场景一: 学生群体划分 | 单条录入 / CSV 批量上传 / 按群体或学号查询 / 二维散点图 |
| 🏠 场景二: 房屋价格预测 | 单条录入 / CSV 批量上传 / 按编号或全量查询 / 地理分布地图 |
| 🩺 场景三: 癌症复发诊断 | 单条录入 / TXT 批量上传 / 病例查询 / 风险概率可视化 |
| ⚙️ 模型管理与评估 | 三场景算法对比表、最优模型选择理由、一键重训 |
| 🗄️ 数据库管理 | 表行数统计、清空操作、查看 DDL |

---

## 六、模型选择理由

### 场景 1 —— K-Means 胜出

* K-Means 与 GaussianMixture 均设 K=4，在标准化的语数成绩上训练。
* 按 **Silhouette Score** 比较，K-Means 得分更高，簇内紧密度与簇间分离度更均衡。
* 簇中心可直接还原为原始尺度并自动打标签（学霸型 / 文科优势 / 理科优势 / 需关注）。

### 场景 2 —— RandomForest 胜出

* 三种回归算法在 80/20 划分下评估，线性模型做标准化、树模型用原始尺度。
* **测试集 R² 最高** (≈0.62)，RMSE 最低，能更好捕捉地铁距离、便利店数量等
  非线性特征对房价的影响。
* 优于线性回归 (无法刻画门槛效应) 和单纯 GBDT (易过拟合小训练集)。

### 场景 3 —— GradientBoosting 胜出

* 正负样本约 1:1，仍优先使用 **F1** 而非 Accuracy 评估，兼顾召回与精确率。
* GBDT 在 F1 (≈0.81) 与 AUC (≈0.91) 上均领先 LR / RF / KNN。
* 对临床决策来说，错过一例复发的代价远高于误报，因此 F1 是更合理的目标。

---

## 七、数据库表设计

```sql
-- 场景 1: 学生分群结果
student_cluster (
    sno PK,        chinese INT,    math INT,
    cluster_id INT, cluster_label VARCHAR,
    created_at DATETIME
)

-- 场景 2: 房屋价格预测结果
house_price (
    house_id PK,    house_age DECIMAL, distance_to_mrt DECIMAL,
    num_stores INT, latitude DECIMAL,  longitude DECIMAL,
    predicted_price DECIMAL,           created_at DATETIME
)

-- 场景 3: 癌症诊断结果
cancer_diagnosis (
    pno PK, age, menopause, tumor_size, inv_nodes, node_caps,
    deg_malig INT, breast, breast_quad, irradiat,
    diagnosis, risk_score DECIMAL, created_at DATETIME
)
```

完整 DDL 见 `schema.sql`。

---

## 八、技术栈

* **Python 3.7**
* **scikit-learn** —— KMeans, GaussianMixture, LinearRegression, RandomForest,
  GradientBoosting, LogisticRegression, KNN
* **pandas / numpy** —— 数据处理
* **matplotlib / altair** —— 可视化
* **Streamlit** —— Web UI
* **PyMySQL + MySQL 5.7/8.0** —— 持久化（SQLite 兜底）
* **joblib** —— 模型序列化

---

## 九、常见问题

**Q1**: `train_models.py` 报错 `OneHotEncoder got unexpected keyword 'sparse_output'`  
**A**:  代码已做版本兼容；如仍报错，请升级到 `scikit-learn>=0.23`。

**Q2**: 启动时连不上 MySQL，界面顶部显示 "SQLite 兜底"  
**A**:  检查 MySQL 服务状态、`config.py` 的 `DB_CONFIG` 用户名/密码、以及网络/防火墙。
也可直接以 SQLite 模式继续演示，业务功能完全一致。

**Q3**: 批量预测后查不到数据  
**A**:  请先点击 "🚀 一键预测并入库" 按钮，仅预览不会写入数据库。
