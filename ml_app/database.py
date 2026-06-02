# -*- coding: utf-8 -*-
"""
database.py
数据库访问层
- 主用 MySQL (符合实训要求)
- 失败时自动回落到 SQLite，保证演示和评审顺畅
- 统一封装三张业务表的 CRUD
"""
import os
import sqlite3
from contextlib import contextmanager
import pandas as pd

import config

try:
    import pymysql
    pymysql.install_as_MySQLdb()
    HAS_MYSQL = True
except ImportError:
    HAS_MYSQL = False


# =============================================================================
# 连接管理
# =============================================================================
class DBManager:
    """统一数据库连接管理器"""

    def __init__(self):
        self.backend = None        # 'mysql' or 'sqlite'
        self.last_error = None
        self._init_backend()
        self._ensure_tables()

    # -------------------------------------------------------------------------
    def _init_backend(self):
        """优先 MySQL，失败时按配置回落 SQLite"""
        if HAS_MYSQL:
            try:
                conn = pymysql.connect(
                    host=config.DB_CONFIG["host"],
                    port=config.DB_CONFIG["port"],
                    user=config.DB_CONFIG["user"],
                    password=config.DB_CONFIG["password"],
                    charset=config.DB_CONFIG["charset"],
                    connect_timeout=3,
                )
                cur = conn.cursor()
                cur.execute(
                    f"CREATE DATABASE IF NOT EXISTS {config.DB_CONFIG['database']} "
                    "DEFAULT CHARACTER SET utf8mb4"
                )
                conn.commit()
                conn.close()
                self.backend = "mysql"
                return
            except Exception as e:
                self.last_error = f"MySQL 连接失败: {e}"

        if config.ALLOW_SQLITE_FALLBACK:
            self.backend = "sqlite"
        else:
            raise RuntimeError(self.last_error or "MySQL 不可用且未启用 SQLite 兜底")

    # -------------------------------------------------------------------------
    @contextmanager
    def connect(self):
        """获取数据库连接的上下文管理器"""
        if self.backend == "mysql":
            conn = pymysql.connect(
                host=config.DB_CONFIG["host"],
                port=config.DB_CONFIG["port"],
                user=config.DB_CONFIG["user"],
                password=config.DB_CONFIG["password"],
                database=config.DB_CONFIG["database"],
                charset=config.DB_CONFIG["charset"],
            )
        else:
            conn = sqlite3.connect(config.SQLITE_PATH)
            conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -------------------------------------------------------------------------
    def _ensure_tables(self):
        """启动时确保三张业务表存在 (兼容 MySQL / SQLite)"""
        if self.backend == "mysql":
            ddl = [
                """CREATE TABLE IF NOT EXISTS student_cluster (
                       sno VARCHAR(32) PRIMARY KEY,
                       chinese INT NOT NULL,
                       math INT NOT NULL,
                       cluster_id INT NOT NULL,
                       cluster_label VARCHAR(64) NOT NULL,
                       created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                   ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
                """CREATE TABLE IF NOT EXISTS house_price (
                       house_id VARCHAR(32) PRIMARY KEY,
                       house_age DECIMAL(6,2) NOT NULL,
                       distance_to_mrt DECIMAL(12,4) NOT NULL,
                       num_stores INT NOT NULL,
                       latitude DECIMAL(10,6) NOT NULL,
                       longitude DECIMAL(10,6) NOT NULL,
                       predicted_price DECIMAL(10,4) NOT NULL,
                       created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                   ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
                """CREATE TABLE IF NOT EXISTS cancer_diagnosis (
                       pno VARCHAR(32) PRIMARY KEY,
                       age VARCHAR(16) NOT NULL,
                       menopause VARCHAR(16) NOT NULL,
                       tumor_size VARCHAR(16) NOT NULL,
                       inv_nodes VARCHAR(16) NOT NULL,
                       node_caps VARCHAR(8) NOT NULL,
                       deg_malig INT NOT NULL,
                       breast VARCHAR(8) NOT NULL,
                       breast_quad VARCHAR(16) NOT NULL,
                       irradiat VARCHAR(8) NOT NULL,
                       diagnosis VARCHAR(32) NOT NULL,
                       risk_score DECIMAL(6,4) NOT NULL,
                       created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                   ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
            ]
        else:
            ddl = [
                """CREATE TABLE IF NOT EXISTS student_cluster (
                       sno TEXT PRIMARY KEY,
                       chinese INTEGER NOT NULL,
                       math INTEGER NOT NULL,
                       cluster_id INTEGER NOT NULL,
                       cluster_label TEXT NOT NULL,
                       created_at TEXT DEFAULT CURRENT_TIMESTAMP
                   )""",
                """CREATE TABLE IF NOT EXISTS house_price (
                       house_id TEXT PRIMARY KEY,
                       house_age REAL NOT NULL,
                       distance_to_mrt REAL NOT NULL,
                       num_stores INTEGER NOT NULL,
                       latitude REAL NOT NULL,
                       longitude REAL NOT NULL,
                       predicted_price REAL NOT NULL,
                       created_at TEXT DEFAULT CURRENT_TIMESTAMP
                   )""",
                """CREATE TABLE IF NOT EXISTS cancer_diagnosis (
                       pno TEXT PRIMARY KEY,
                       age TEXT NOT NULL,
                       menopause TEXT NOT NULL,
                       tumor_size TEXT NOT NULL,
                       inv_nodes TEXT NOT NULL,
                       node_caps TEXT NOT NULL,
                       deg_malig INTEGER NOT NULL,
                       breast TEXT NOT NULL,
                       breast_quad TEXT NOT NULL,
                       irradiat TEXT NOT NULL,
                       diagnosis TEXT NOT NULL,
                       risk_score REAL NOT NULL,
                       created_at TEXT DEFAULT CURRENT_TIMESTAMP
                   )""",
            ]
        with self.connect() as conn:
            cur = conn.cursor()
            for sql in ddl:
                cur.execute(sql)

    # -------------------------------------------------------------------------
    def _ph(self):
        """占位符: MySQL 用 %s，SQLite 用 ?"""
        return "%s" if self.backend == "mysql" else "?"

    @staticmethod
    def _clean_id(v):
        """统一编号格式: 既避免 '20003.0' 这种小数尾巴, 也避免 NaN"""
        if v is None:
            return ""
        if isinstance(v, float):
            if v != v:  # NaN
                return ""
            if v.is_integer():
                return str(int(v))
            return str(v)
        try:
            f = float(v)
            if f.is_integer():
                return str(int(f))
        except (ValueError, TypeError):
            pass
        return str(v).strip()

    # =========================================================================
    # 场景 1 学生分群
    # =========================================================================
    def upsert_students(self, rows):
        """rows: list of dict(sno, chinese, math, cluster_id, cluster_label)"""
        ph = self._ph()
        if self.backend == "mysql":
            sql = (
                "INSERT INTO student_cluster (sno, chinese, math, cluster_id, cluster_label) "
                f"VALUES ({ph},{ph},{ph},{ph},{ph}) "
                "ON DUPLICATE KEY UPDATE "
                "chinese=VALUES(chinese), math=VALUES(math), "
                "cluster_id=VALUES(cluster_id), cluster_label=VALUES(cluster_label)"
            )
        else:
            sql = (
                "INSERT INTO student_cluster (sno, chinese, math, cluster_id, cluster_label) "
                f"VALUES ({ph},{ph},{ph},{ph},{ph}) "
                "ON CONFLICT(sno) DO UPDATE SET "
                "chinese=excluded.chinese, math=excluded.math, "
                "cluster_id=excluded.cluster_id, cluster_label=excluded.cluster_label"
            )
        def _g(r, *keys):
            for k in keys:
                if k in r:
                    return r[k]
            raise KeyError(keys)
        data = [(self._clean_id(_g(r, "sno")),
                 int(_g(r, "chinese", "Chinese")),
                 int(_g(r, "math",    "Math")),
                 int(_g(r, "cluster_id")),
                 str(_g(r, "cluster_label"))) for r in rows]
        with self.connect() as conn:
            conn.cursor().executemany(sql, data)
        return len(data)

    def query_students_by_cluster(self, cluster_label=None):
        sql = "SELECT * FROM student_cluster"
        params = ()
        if cluster_label and cluster_label != "全部":
            sql += f" WHERE cluster_label = {self._ph()}"
            params = (cluster_label,)
        sql += " ORDER BY cluster_id, sno"
        with self.connect() as conn:
            return pd.read_sql(sql, conn, params=params)

    def query_student_by_sno(self, sno):
        sql = f"SELECT * FROM student_cluster WHERE sno = {self._ph()}"
        with self.connect() as conn:
            return pd.read_sql(sql, conn, params=(self._clean_id(sno),))

    # =========================================================================
    # 场景 2 房屋价格
    # =========================================================================
    def upsert_houses(self, rows):
        ph = self._ph()
        cols = "house_id, house_age, distance_to_mrt, num_stores, latitude, longitude, predicted_price"
        if self.backend == "mysql":
            sql = (
                f"INSERT INTO house_price ({cols}) "
                f"VALUES ({ph},{ph},{ph},{ph},{ph},{ph},{ph}) "
                "ON DUPLICATE KEY UPDATE "
                "house_age=VALUES(house_age), distance_to_mrt=VALUES(distance_to_mrt), "
                "num_stores=VALUES(num_stores), latitude=VALUES(latitude), "
                "longitude=VALUES(longitude), predicted_price=VALUES(predicted_price)"
            )
        else:
            sql = (
                f"INSERT INTO house_price ({cols}) "
                f"VALUES ({ph},{ph},{ph},{ph},{ph},{ph},{ph}) "
                "ON CONFLICT(house_id) DO UPDATE SET "
                "house_age=excluded.house_age, distance_to_mrt=excluded.distance_to_mrt, "
                "num_stores=excluded.num_stores, latitude=excluded.latitude, "
                "longitude=excluded.longitude, predicted_price=excluded.predicted_price"
            )
        data = [(self._clean_id(r["house_id"]), float(r["house_age"]),
                 float(r["distance_to_mrt"]), int(r["num_stores"]),
                 float(r["latitude"]), float(r["longitude"]),
                 float(r["predicted_price"])) for r in rows]
        with self.connect() as conn:
            conn.cursor().executemany(sql, data)
        return len(data)

    def query_all_houses(self):
        with self.connect() as conn:
            return pd.read_sql(
                "SELECT * FROM house_price ORDER BY house_id", conn)

    def query_house_by_id(self, house_id):
        sql = f"SELECT * FROM house_price WHERE house_id = {self._ph()}"
        with self.connect() as conn:
            return pd.read_sql(sql, conn, params=(self._clean_id(house_id),))

    # =========================================================================
    # 场景 3 癌症诊断
    # =========================================================================
    def upsert_cancers(self, rows):
        ph = self._ph()
        cols = ("pno, age, menopause, tumor_size, inv_nodes, node_caps, "
                "deg_malig, breast, breast_quad, irradiat, diagnosis, risk_score")
        placeholders = ",".join([ph] * 12)
        if self.backend == "mysql":
            sql = (
                f"INSERT INTO cancer_diagnosis ({cols}) VALUES ({placeholders}) "
                "ON DUPLICATE KEY UPDATE "
                "age=VALUES(age), menopause=VALUES(menopause), tumor_size=VALUES(tumor_size), "
                "inv_nodes=VALUES(inv_nodes), node_caps=VALUES(node_caps), "
                "deg_malig=VALUES(deg_malig), breast=VALUES(breast), "
                "breast_quad=VALUES(breast_quad), irradiat=VALUES(irradiat), "
                "diagnosis=VALUES(diagnosis), risk_score=VALUES(risk_score)"
            )
        else:
            sql = (
                f"INSERT INTO cancer_diagnosis ({cols}) VALUES ({placeholders}) "
                "ON CONFLICT(pno) DO UPDATE SET "
                "age=excluded.age, menopause=excluded.menopause, tumor_size=excluded.tumor_size, "
                "inv_nodes=excluded.inv_nodes, node_caps=excluded.node_caps, "
                "deg_malig=excluded.deg_malig, breast=excluded.breast, "
                "breast_quad=excluded.breast_quad, irradiat=excluded.irradiat, "
                "diagnosis=excluded.diagnosis, risk_score=excluded.risk_score"
            )
        data = [(self._clean_id(r["pno"]), str(r["age"]), str(r["menopause"]),
                 str(r["tumor_size"]), str(r["inv_nodes"]), str(r["node_caps"]),
                 int(r["deg_malig"]), str(r["breast"]), str(r["breast_quad"]),
                 str(r["irradiat"]), str(r["diagnosis"]),
                 float(r["risk_score"])) for r in rows]
        with self.connect() as conn:
            conn.cursor().executemany(sql, data)
        return len(data)

    def query_all_cancers(self):
        with self.connect() as conn:
            return pd.read_sql(
                "SELECT * FROM cancer_diagnosis ORDER BY pno", conn)

    def query_cancer_by_pno(self, pno):
        sql = f"SELECT * FROM cancer_diagnosis WHERE pno = {self._ph()}"
        with self.connect() as conn:
            return pd.read_sql(sql, conn, params=(self._clean_id(pno),))

    # =========================================================================
    # 管理工具
    # =========================================================================
    def count_table(self, table):
        with self.connect() as conn:
            cur = conn.cursor()
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            return cur.fetchone()[0]

    def truncate_table(self, table):
        with self.connect() as conn:
            cur = conn.cursor()
            if self.backend == "mysql":
                cur.execute(f"TRUNCATE TABLE {table}")
            else:
                cur.execute(f"DELETE FROM {table}")


# 单例
_db_singleton = None


def get_db():
    global _db_singleton
    if _db_singleton is None:
        _db_singleton = DBManager()
    return _db_singleton
