# -*- coding: utf-8 -*-
"""
config.py
全局配置文件 —— 数据库连接、文件路径、模型保存路径等
"""
import os

# ============================================================
# 项目根目录
# ============================================================
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# 数据库配置
#   - 默认使用 MySQL (符合实训要求)
#   - 若 MySQL 连不上，会自动回落到 SQLite (便于演示)
# ============================================================
DB_CONFIG = {
    "host":     os.getenv("MYSQL_HOST",     "127.0.0.1"),
    "port":     int(os.getenv("MYSQL_PORT", 3306)),
    "user":     os.getenv("MYSQL_USER",     "root"),
    "password": os.getenv("MYSQL_PASSWORD", "000000"),
    "database": os.getenv("MYSQL_DB",       "ml_app"),
    "charset":  "utf8mb4",
}

# 是否允许 SQLite 兜底 (生产环境可设为 False)
ALLOW_SQLITE_FALLBACK = True
SQLITE_PATH = os.path.join(BASE_DIR, "ml_app.db")

# ============================================================
# 训练数据文件路径
# ============================================================
SCORE_TRAIN_FILE  = os.path.join(DATA_DIR, "Score_train.csv")
HOUSE_TRAIN_FILE  = os.path.join(DATA_DIR, "House_Training.csv")
CANCER_TRAIN_FILE = os.path.join(DATA_DIR, "breast-cancer-train.txt")

# ============================================================
# 模型 / 元数据保存路径
# ============================================================
SCORE_MODEL_FILE        = os.path.join(MODEL_DIR, "score_model.pkl")
SCORE_META_FILE         = os.path.join(MODEL_DIR, "score_meta.json")

HOUSE_MODEL_FILE        = os.path.join(MODEL_DIR, "house_model.pkl")
HOUSE_META_FILE         = os.path.join(MODEL_DIR, "house_meta.json")

CANCER_MODEL_FILE       = os.path.join(MODEL_DIR, "cancer_model.pkl")
CANCER_META_FILE        = os.path.join(MODEL_DIR, "cancer_meta.json")

# ============================================================
# 业务常量
# ============================================================
N_CLUSTERS = 4   # 学生分群数量 (题目要求)
