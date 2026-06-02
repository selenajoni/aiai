-- =============================================================================
-- ml_app —— 综合机器学习应用系统 数据库 DDL
-- 适用: MySQL 5.7+ / 8.0+
-- 使用方法:
--    mysql -u root -p < schema.sql
-- =============================================================================

CREATE DATABASE IF NOT EXISTS ml_app
    DEFAULT CHARACTER SET utf8mb4
    DEFAULT COLLATE utf8mb4_unicode_ci;

USE ml_app;

-- -----------------------------------------------------------------------------
-- 场景 1 学生分群
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS student_cluster;
CREATE TABLE student_cluster (
    sno          VARCHAR(32)  PRIMARY KEY              COMMENT '学生编号',
    chinese      INT          NOT NULL                 COMMENT '语文成绩',
    math         INT          NOT NULL                 COMMENT '数学成绩',
    cluster_id   INT          NOT NULL                 COMMENT '群体编号 0~3',
    cluster_label VARCHAR(64) NOT NULL                 COMMENT '群体标签 (中文描述)',
    created_at   DATETIME     DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_cluster_id (cluster_id),
    INDEX idx_cluster_label (cluster_label)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='场景1: 学生分群结果表';

-- -----------------------------------------------------------------------------
-- 场景 2 房屋价格预测
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS house_price;
CREATE TABLE house_price (
    house_id           VARCHAR(32)   PRIMARY KEY        COMMENT '房屋编号',
    house_age          DECIMAL(6,2)  NOT NULL           COMMENT '房龄(年)',
    distance_to_mrt    DECIMAL(12,4) NOT NULL           COMMENT '到最近捷运站距离(米)',
    num_stores         INT           NOT NULL           COMMENT '附近便利店数量',
    latitude           DECIMAL(10,6) NOT NULL           COMMENT '纬度',
    longitude          DECIMAL(10,6) NOT NULL           COMMENT '经度',
    predicted_price    DECIMAL(10,4) NOT NULL           COMMENT '预测房价(单位面积)',
    created_at         DATETIME      DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='场景2: 房屋价格预测结果表';

-- -----------------------------------------------------------------------------
-- 场景 3 癌症复发诊断
-- -----------------------------------------------------------------------------
DROP TABLE IF EXISTS cancer_diagnosis;
CREATE TABLE cancer_diagnosis (
    pno            VARCHAR(32)  PRIMARY KEY              COMMENT '病例编号',
    age            VARCHAR(16)  NOT NULL                 COMMENT '年龄段',
    menopause      VARCHAR(16)  NOT NULL                 COMMENT '更年期状态',
    tumor_size     VARCHAR(16)  NOT NULL                 COMMENT '肿瘤大小',
    inv_nodes      VARCHAR(16)  NOT NULL                 COMMENT '侵犯淋巴结数',
    node_caps      VARCHAR(8)   NOT NULL                 COMMENT '淋巴结包膜浸润',
    deg_malig      INT          NOT NULL                 COMMENT '恶性程度 1-3',
    breast         VARCHAR(8)   NOT NULL                 COMMENT '左乳/右乳',
    breast_quad    VARCHAR(16)  NOT NULL                 COMMENT '病灶象限',
    irradiat       VARCHAR(8)   NOT NULL                 COMMENT '是否放疗',
    diagnosis      VARCHAR(32)  NOT NULL                 COMMENT '诊断结果',
    risk_score     DECIMAL(6,4) NOT NULL                 COMMENT '复发概率',
    created_at     DATETIME     DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_diagnosis (diagnosis)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='场景3: 癌症复发诊断结果表';
