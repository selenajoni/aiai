import pymysql
try:
    conn = pymysql.connect(
        host="127.0.0.1", port=3306,
        user="root", password="000000",   # ← 填真实密码
        charset="utf8mb4"
    )
    print("✅ 连接成功!")
    conn.close()
except Exception as e:
    print("❌ 失败:", e)