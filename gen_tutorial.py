# -*- coding: utf-8 -*-
"""生成《机器学习应用平台 · 从零开始学习教程》Word 文档"""
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

doc = Document()

# ---------- 全局中文字体 ----------
def set_base_font(name="微软雅黑"):
    style = doc.styles["Normal"]
    style.font.name = name
    style.font.size = Pt(11)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), name)
set_base_font()

# ---------- 工具函数 ----------
def heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "微软雅黑"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        if level == 0:
            run.font.color.rgb = RGBColor(0x1e, 0x40, 0xaf)
    return h

def para(text, bold=False, color=None, size=11, italic=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    run.font.name = "微软雅黑"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    if color:
        run.font.color.rgb = color
    return p

def bullet(text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Inches(0.3 + 0.3 * level)
    run = p.add_run(text)
    run.font.size = Pt(11)
    run.font.name = "微软雅黑"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    return p

def shade(paragraph, fill="F1F5F9"):
    pPr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)

def code(text):
    """代码块: 等宽字体 + 浅灰底"""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.15)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    run.font.name = "Consolas"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    run.font.size = Pt(9.5)
    run.font.color.rgb = RGBColor(0x0f, 0x17, 0x2a)
    shade(p, "F3F4F6")
    return p

def note(text):
    """提示框: 浅蓝底"""
    p = doc.add_paragraph()
    run = p.add_run("💡 " + text)
    run.font.size = Pt(10.5)
    run.font.name = "微软雅黑"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    run.font.color.rgb = RGBColor(0x1e, 0x40, 0xaf)
    shade(p, "DBEAFE")
    return p

# =====================================================================
# 封面
# =====================================================================
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("智能机器学习应用平台")
r.font.size = Pt(26); r.bold = True
r.font.name = "微软雅黑"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
r.font.color.rgb = RGBColor(0x1e, 0x40, 0xaf)

t2 = doc.add_paragraph()
t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
r2 = t2.add_run("从零开始 · 代码逐段精讲教程")
r2.font.size = Pt(16); r2.font.name = "微软雅黑"
r2._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
r2.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

doc.add_paragraph()
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
rs = sub.add_run("适合零基础初学者 · 讲清楚每段代码做什么、为什么这样写\n"
                 "Python + scikit-learn + Streamlit + 数据库")
rs.font.size = Pt(11); rs.font.name = "微软雅黑"
rs._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
rs.font.color.rgb = RGBColor(0x64, 0x74, 0x8b)
doc.add_page_break()

# =====================================================================
# 第 0 章 阅读前必读
# =====================================================================
heading("写在最前面（一定要先读）", level=1)
para("如果你是第一次接触这种'多文件'的 Python 项目，可能会有这些疑问：")
bullet("为什么一个项目要分成 config.py、train_models.py、database.py、app.py 这么多文件？")
bullet("它们之间是怎么'连起来'的？")
bullet("为什么运行的时候只敲 streamlit run app.py，其他文件好像没去运行它们？")
bullet("__pycache__ 文件夹里的 train_models.pyc（带 c 的）又是什么？")
para("这份文档会先用'开餐厅'的比喻把这些讲明白（第一、二章），"
     "再带你逐个文件、逐段代码地读懂整个项目（第三章往后）。"
     "建议按顺序读，不要跳。", bold=True)
note("约定：灰色等宽字体的就是项目里的真实代码；蓝色框是重点提示。"
     "你不需要背代码，重点是理解'这段在干嘛、为什么要它'。")
doc.add_page_break()

# =====================================================================
# 第 1 章 项目总览
# =====================================================================
heading("第一章　这个项目到底在做什么", level=1)

heading("1.1 一句话概括", level=2)
para("这是一个网页版的'人工智能小平台'。打开网页后，它能完成三件事，"
     "正好对应机器学习里最基础的三类任务：")
bullet("场景一 · 学生分群：给一堆学生的语文/数学成绩，自动把他们分成 4 类（聚类）。")
bullet("场景二 · 房价预测：给房子的房龄、位置等信息，预测它的单价（回归）。")
bullet("场景三 · 癌症诊断：给病人的体检指标，判断癌症是否会复发（分类）。")
para("除了'预测'，它还能把结果存进数据库、再查出来、画成图表展示——"
     "也就是一个完整的'数据进、模型算、结果存、页面看'的闭环系统。")

heading("1.2 用到的几样'工具'（技术栈）", level=2)
para("先混个脸熟，后面会反复出现：")
bullet("Python：编程语言，整个项目用它写。")
bullet("scikit-learn（简称 sklearn）：机器学习算法库，真正的'AI 算法'在这里（KMeans、随机森林等）。")
bullet("pandas：处理表格数据的库（可以理解成'代码版的 Excel'）。注意：它不是算法，是'搬数据'的工具。")
bullet("Streamlit：把 Python 代码变成网页的库，不用懂前端 HTML 也能做出网页。")
bullet("数据库（MySQL / SQLite）：存数据的'仓库'。")
bullet("joblib：把训练好的模型'存成文件'，下次直接拿来用，不用重新训练。")
note("初学者最容易搞混的一点：pandas 是'数据处理工具'，scikit-learn 才是'机器学习算法'。"
     "老师评价里专门提到过这个，务必记牢。")
doc.add_page_break()

# =====================================================================
# 第 2 章 模块化与封装（核心概念）
# =====================================================================
heading("第二章　为什么分这么多文件？（封装 / 模块化）", level=1)

heading("2.1 一个比喻：开一家餐厅", level=2)
para("想象你要开餐厅。如果让一个人既当采购、又当厨师、又当服务员、又当收银，"
     "一旦哪里出问题，根本分不清是谁的责任，换人也很麻烦。聪明的做法是分工：")
bullet("采购部：负责进货（对应 config.py —— 管配置、管路径、管参数）。")
bullet("后厨：负责把食材做成菜（对应 train_models.py —— 把数据训练成模型、做预测）。")
bullet("仓库管理员：负责存货取货（对应 database.py —— 把结果存进数据库、查出来）。")
bullet("前台服务员：负责接待客人、上菜（对应 app.py —— 网页界面，和用户打交道）。")
para("每个文件只干一件事，互不干扰。这种'拆分 + 各管一摊'的做法，"
     "在编程里叫做模块化（Modularization）。", bold=True)

heading("2.2 什么是'封装'", level=2)
para("封装（Encapsulation）的意思是：把复杂的内部细节'包'起来，"
     "只对外露出一个简单的入口。")
para("举个项目里的真实例子。app.py 想预测房价时，只写了一行：")
code('out = tm.predict_house(df)')
para("它根本不需要知道'随机森林模型是怎么训练的、怎么标准化、怎么算出价格的'——"
     "这些复杂逻辑全被'封装'在 train_models.py 的 predict_house 函数里了。"
     "app.py 只管'点菜'，后厨怎么做菜它不用操心。这就是封装的好处：")
bullet("用起来简单：一行调用搞定。")
bullet("改起来安全：以后把随机森林换成别的算法，只改 train_models.py，app.py 一个字都不用动。")
bullet("好分工：写界面的人和写算法的人可以各写各的文件。")

heading("2.3 文件之间靠 import '连起来'", level=2)
para("分了文件，怎么互相调用？靠 import（导入）。看 app.py 最开头这几行：")
code("import config                 # 把 config.py 整个拿进来, 之后用 config.xxx\n"
     "import train_models as tm     # 把 train_models.py 拿进来, 起个小名叫 tm\n"
     "from database import get_db   # 只从 database.py 拿 get_db 这一个函数")
para("解释：")
bullet("import config：把 config.py 这个文件加载进来。之后 app.py 里写 config.DATA_DIR，"
       "就是在用 config.py 里定义的那个变量。")
bullet("import train_models as tm：同样是导入，as tm 是'起别名'，"
       "因为 train_models 太长，后面用 tm.predict_house() 更省事。")
bullet("from database import get_db：只把 database.py 里的 get_db 这一个函数拿过来用。")
note("一句话：import 就是'我要用另一个文件里写好的东西'。"
     "正是这些 import，把四个独立文件织成了一个完整程序。")

heading("2.4 为什么只运行 app.py，其他文件不用单独跑？", level=2)
para("这是初学者最常见的疑问。答案是：app.py 是整个程序的'入口'（entry point）。")
para("当你执行：")
code("streamlit run app.py")
para("发生的事情是这样的：")
bullet("1. Streamlit 启动 app.py。")
bullet("2. app.py 第一件事就是执行那些 import，于是 config.py、train_models.py、"
       "database.py 被自动加载进来。")
bullet("3. 用户在网页上点'预测'按钮时，app.py 才去调用 tm.predict_house()、"
       "db.upsert_houses() 这些别的文件里的函数。")
para("所以其他三个文件不是'不运行'，而是'被 app.py 调用着运行'。"
     "它们像零件库，自己不会动，等 app.py 这个'总指挥'来调用。", bold=True)

heading("2.5 if __name__ == \"__main__\": 是干嘛的", level=2)
para("你会发现 train_models.py 最后有这么一段：")
code('if __name__ == "__main__":\n'
     '    print("开始训练所有场景模型 …")\n'
     '    train_all()')
para("这是一个'开关'，作用是：'只有当我被当成主程序直接运行时，才执行下面这段'。")
bullet("当你单独运行 python train_models.py 时，__name__ 的值是 \"__main__\"，"
       "于是这段会执行——它会真的去训练所有模型。这就是为什么你可以单独跑它来训练。")
bullet("但当 app.py 用 import train_models 导入它时，__name__ 的值是 \"train_models\"（文件名），"
       "条件不成立，这段就不执行——只把里面的函数'定义'加载进来备用，不会自动开始训练。")
note("这个设计很巧妙：同一个文件，既能被别人 import 当'工具库'，"
     "又能自己单独运行当'训练脚本'。两不耽误。")

heading("2.6 那 __pycache__ 里的 train_models.pyc 是什么？", level=2)
para("你在文件夹里看到 __pycache__/train_models.cpython-313.pyc 这种带 .pyc 的文件，"
     "可能会疑惑。别担心，它不是你写的，也不用管它。")
bullet(".py 是你写的源代码（给人看的）。")
bullet(".pyc 是 Python 自动把 .py '编译'成的中间文件（给机器读的），"
       "目的是让下次 import 时加载更快。")
bullet("cpython-313 表示它是用 CPython 3.13 生成的。")
bullet("它是自动生成的缓存，删了也没事（下次运行会重新生成）。"
       "本项目已经在 .gitignore 里忽略了它，不会被提交到 Git。")
doc.add_page_break()

# =====================================================================
# 第 3 章 config.py
# =====================================================================
heading("第三章　config.py —— 项目的'设置中心'", level=1)
para("作用：把所有'可能要改的设置'集中放在一个地方——数据库账号密码、文件存在哪、"
     "分几个群等。以后要改设置，只动这一个文件，不用满项目找。")

heading("3.1 找到项目所在的文件夹", level=2)
code("BASE_DIR  = os.path.dirname(os.path.abspath(__file__))\n"
     "DATA_DIR  = os.path.join(BASE_DIR, \"data\")\n"
     "MODEL_DIR = os.path.join(BASE_DIR, \"models\")\n"
     "os.makedirs(MODEL_DIR, exist_ok=True)")
bullet("__file__ 是'当前这个文件的路径'，一层层算出项目根目录 BASE_DIR。")
bullet("DATA_DIR、MODEL_DIR：拼出'数据文件夹'和'模型文件夹'的完整路径。")
bullet("os.makedirs(..., exist_ok=True)：如果 models 文件夹不存在就创建，存在也不报错。")
note("为什么不直接写死路径 'D:/xxx/data'？因为换台电脑路径就变了。"
     "用 __file__ 动态算路径，项目拷到任何地方都能跑。这叫'可移植性'。")

heading("3.2 数据库配置", level=2)
code('DB_CONFIG = {\n'
     '    "host":     os.getenv("MYSQL_HOST", "127.0.0.1"),\n'
     '    "port":     int(os.getenv("MYSQL_PORT", 3306)),\n'
     '    "user":     os.getenv("MYSQL_USER", "root"),\n'
     '    "password": os.getenv("MYSQL_PASSWORD", "000000"),\n'
     '    "database": os.getenv("MYSQL_DB", "ml_app"),\n'
     '    "charset":  "utf8mb4",\n'
     '}')
bullet("这是连接 MySQL 数据库需要的信息：地址、端口、用户名、密码、数据库名。")
bullet("os.getenv(\"MYSQL_HOST\", \"127.0.0.1\")：先看系统环境变量里有没有设 MYSQL_HOST，"
       "有就用它，没有就用默认的 127.0.0.1（本机）。这样不用改代码也能换配置。")
bullet("charset utf8mb4：字符编码，支持中文和 emoji，避免中文乱码。")

heading("3.3 其余设置", level=2)
code('ALLOW_SQLITE_FALLBACK = True          # 连不上 MySQL 时, 允许用 SQLite 兜底\n'
     'SQLITE_PATH = os.path.join(BASE_DIR, "ml_app.db")\n'
     '\n'
     'SCORE_MODEL_FILE = os.path.join(MODEL_DIR, "score_model.pkl")  # 模型存哪\n'
     '# ... house / cancer 同理\n'
     '\n'
     'N_CLUSTERS = 4                        # 学生分成几群 (题目要求 4)')
bullet("ALLOW_SQLITE_FALLBACK：一个'保险开关'。如果没装 MySQL，程序会自动改用一个叫"
       "SQLite 的小型本地数据库（就是一个 .db 文件），保证项目随时能演示。")
bullet("各种 _FILE：规定训练好的模型存成哪个文件名。")
bullet("N_CLUSTERS = 4：把'分 4 群'这个数字单独拎出来当常量，"
       "以后想改成分 5 群，只改这一行。")
doc.add_page_break()

# =====================================================================
# 第 4 章 train_models.py
# =====================================================================
heading("第四章　train_models.py —— 机器学习的'大脑工厂'", level=1)
para("这是项目里最核心、最'AI'的文件。它干两件事："
     "（1）训练模型并挑出最好的；（2）提供'拿模型来预测'的函数给 app.py 调用。")

heading("4.1 机器学习的基本套路", level=2)
para("不管哪个场景，套路都一样，先记住这 4 步：")
bullet("准备数据：把 CSV 表格读进来，分成'特征 X'（输入）和'目标 y'（答案）。")
bullet("训练模型：用算法在数据上'学习'规律。")
bullet("评估对比：用指标打分，从多个算法里挑最好的。")
bullet("保存模型：把最好的模型存成 .pkl 文件，预测时直接加载。")

heading("4.2 场景一：学生分群（聚类）", level=2)
code('df = pd.read_csv(train_csv)                 # 1. 读成绩表\n'
     'X = df[["Chinese", "Math"]].values          # 取语文、数学两列作特征\n'
     'scaler = StandardScaler()\n'
     'Xs = scaler.fit_transform(X)                # 2. 标准化(把分数缩放到同一尺度)')
para("为什么要标准化？因为不同特征数值范围可能差很大，"
     "标准化后各特征'公平竞争'，聚类结果更准。")
code('km = KMeans(n_clusters=4, n_init=20, random_state=42)\n'
     'km_labels = km.fit_predict(Xs)              # K-Means 算法分群\n'
     'silhouette_score(Xs, km_labels)             # 用"轮廓系数"给分群效果打分')
bullet("KMeans：一种聚类算法，把数据分成 4 堆。")
bullet("random_state=42：固定随机种子。机器学习里有随机性，固定它能保证'每次运行结果一样'，"
       "便于复现和对比。42 只是个习惯用的数字，换成别的也行。")
bullet("silhouette_score（轮廓系数）：衡量'分得好不好'的指标，越接近 1 越好。")
para("代码还训练了第二种算法'层次聚类'做对比，最后用一行选出得分最高的：")
code('best_name = max(candidates, key=lambda k: candidates[k]["silhouette"])')
note("聚类是'无监督学习'——数据没有标准答案（不知道谁该分到哪群），"
     "所以只能用轮廓系数这类指标间接评估。")

heading("4.3 场景二：房价预测（回归）", level=2)
code('X_train, X_test, y_train, y_test = train_test_split(\n'
     '    X, y, test_size=0.2, random_state=42)   # 8:2 划分训练集/测试集')
para("关键概念：为什么要分训练集和测试集？")
bullet("训练集（80%）：给模型'学习'用的。")
bullet("测试集（20%）：藏起来'考试'用的，检验模型在没见过的数据上准不准。")
bullet("如果用学过的数据考试，分数会虚高（相当于'考试前偷看答案'），不可信。")
para("这里对比了线性回归、随机森林、梯度提升树三种算法，"
     "用'测试集 R²'（越接近 1 拟合越好）选最优：")
code('best_name = max(candidates, key=lambda k: candidates[k]["r2_test"])')

heading("4.4 场景三：癌症诊断（分类）", level=2)
para("分类要把病例判成'复发/不复发'两类。难点是原始数据有文字（如年龄段 '30-39'），"
     "需要先转成数字，代码用了一个小技巧把区间取中点：")
code('def _midpoint(rng):     # "30-39" -> 34.5\n'
     '    a, b = str(rng).split("-")\n'
     '    return (float(a) + float(b)) / 2.0')
para("然后用'流水线（Pipeline）'把'预处理 + 算法'打包，对比了逻辑回归、随机森林、"
     "梯度提升树、KNN 四种算法。选模型时用的是 F1 而不是准确率：")
bullet("因为正负样本不均衡时，光看准确率会'骗人'（比如全猜'不复发'也可能有高准确率）。")
bullet("F1 同时兼顾'查得全（召回率）'和'查得准（精确率）'，更可靠。")

heading("4.5 把模型'存下来'：序列化", level=2)
code('joblib.dump(bundle, config.HOUSE_MODEL_FILE)   # 存模型\n'
     '# ... 预测时 ...\n'
     'bundle = joblib.load(config.HOUSE_MODEL_FILE)   # 取模型')
para("训练很慢，但训练好的模型可以'存成文件'（叫序列化/pickle），"
     "下次直接加载就能用，不用每次重新训练。这就是 models/ 文件夹里那些 .pkl 文件的来历。")

heading("4.6 提供给界面调用的预测函数", level=2)
para("文件末尾定义了三个'对外接口'，这就是前面说的'封装'——"
     "app.py 只认这三个函数，内部细节一概不管：")
code('def predict_score(df):  ...   # 学生分群预测\n'
     'def predict_house(df):  ...   # 房价预测\n'
     'def predict_cancer(df): ...   # 癌症诊断预测')
doc.add_page_break()

# =====================================================================
# 第 5 章 database.py
# =====================================================================
heading("第五章　database.py —— 数据的'仓库管理员'", level=1)
para("作用：负责把预测结果存进数据库、再查出来。它把'怎么连数据库、怎么写 SQL'"
     "这些细节封装好，app.py 只要调用 db.upsert_houses(...) 就行。")

heading("5.1 MySQL 连不上？自动换 SQLite", level=2)
para("这是本项目一个很贴心的设计。开机时先试着连 MySQL，连不上就自动改用 SQLite："
     "（SQLite 是个不用安装、就是一个文件的小数据库）")
code('if HAS_MYSQL:\n'
     '    try:\n'
     '        conn = pymysql.connect(...)    # 试连 MySQL\n'
     '        self.backend = "mysql"\n'
     '    except Exception as e:\n'
     '        self.last_error = f"MySQL 连接失败: {e}"\n'
     'if config.ALLOW_SQLITE_FALLBACK:\n'
     '    self.backend = "sqlite"            # 兜底: 用本地 SQLite')
note("这叫'优雅降级'：理想情况用 MySQL，环境不具备时自动退而求其次，"
     "保证项目在任何电脑上都能演示，不会一开机就崩。")

heading("5.2 兼容两种数据库的小技巧", level=2)
para("MySQL 和 SQLite 的 SQL 写法有细微差别，比如'占位符'不同。代码用一个小函数统一处理：")
code('def _ph(self):\n'
     '    return "%s" if self.backend == "mysql" else "?"')
para("这样写一套代码就能同时适配两种数据库，不用写两遍。")

heading("5.3 增删查：以'存学生分群结果'为例", level=2)
code('def upsert_students(self, rows):\n'
     '    sql = "INSERT INTO student_cluster (...) VALUES (...) "\n'
     '          "ON DUPLICATE KEY UPDATE ..."   # 有则更新, 无则插入\n'
     '    cursor.executemany(sql, data)         # 批量写入')
bullet("upsert = update + insert：学号已存在就更新，不存在就新增，避免重复。")
bullet("executemany：一次性批量写很多条，比一条条写快得多。")
para("查询也类似，封装成 query_students_by_cluster()、query_student_by_sno() 等函数，"
     "app.py 直接调用即可。")
doc.add_page_break()

# =====================================================================
# 第 6 章 app.py
# =====================================================================
heading("第六章　app.py —— 用户看到的'网页界面'", level=1)
para("这是最长的文件，但别怕，它的结构很清晰：开头导入 + 全局设置，"
     "中间是一个个'页面函数'，末尾是入口 main()。")

heading("6.1 开头三件事", level=2)
code('import config\n'
     'import train_models as tm\n'
     'from database import get_db        # 把另外三个文件连进来\n'
     '\n'
     'st.set_page_config(page_title="智能机器学习应用平台", ...)  # 网页标题/布局\n'
     'st.markdown(CUSTOM_CSS, ...)       # 自定义样式美化页面')
para("CUSTOM_CSS 是一大段样式代码，作用是把默认朴素的网页变好看"
     "（蓝色渐变标题、卡片、徽章等）。不影响功能，纯为美观。")

heading("6.2 Streamlit 的核心思想：写 Python = 出网页控件", level=2)
para("Streamlit 最神奇的地方：你写一行 Python，页面上就出现一个控件。例如：")
code('st.title("标题")                       # 出现一个大标题\n'
     'name = st.text_input("学生编号")       # 出现一个输入框, 用户输入存进 name\n'
     'if st.button("预测"):                  # 出现一个按钮, 点了就执行 if 里的代码\n'
     '    st.success("完成!")               # 出现一条绿色成功提示')
note("不用懂 HTML/JavaScript，纯 Python 就能做网页，这是 Streamlit 受欢迎的原因。"
     "代价是：每次用户操作，整个脚本会从头到尾重新运行一遍（所以才需要把模型存成文件，避免重复训练）。")

heading("6.3 侧边栏导航 + 页面分发", level=2)
para("左侧用 st.radio 做了一个导航菜单，用户选哪个，就调用对应的页面函数。"
     "末尾的 main() 就是'总调度'：")
code('def main():\n'
     '    ensure_models()             # 确保模型已训练(没有就先训练)\n'
     '    page = sidebar_nav()        # 看用户选了哪个页面\n'
     '    if "场景一" in page:\n'
     '        page_scenario1()        # 调用对应页面函数\n'
     '    elif "场景二" in page:\n'
     '        page_scenario2()\n'
     '    ...\n'
     '\n'
     'if __name__ == "__main__":\n'
     '    main()')

heading("6.4 一个完整页面长什么样（以房价单条预测为例）", level=2)
para("逻辑就是'收集输入 → 调用模型 → 显示结果 → 存数据库'四步：")
code('with st.form("sc2_one"):              # 一个表单\n'
     '    hid = c1.text_input("房屋编号")\n'
     '    age = c2.number_input("房龄")\n'
     '    ...\n'
     '    submit = st.form_submit_button("预测价格")\n'
     'if submit:                            # 点了按钮\n'
     '    df = pd.DataFrame([{...}])         # 把输入打包成表格\n'
     '    out = tm.predict_house(df)         # 调用模型预测 (调 train_models)\n'
     '    price = out["predicted_price"][0]\n'
     '    st.markdown(f"预测单价: {price}")   # 显示结果\n'
     '    db.upsert_houses([...])            # 存数据库 (调 database)')
para("看到了吗？app.py 自己不算价格、不写 SQL，"
     "全是调用 tm.xxx 和 db.xxx——这就是分工与封装的威力。", bold=True)

heading("6.5 评估可视化与地图", level=2)
bullet("'模型管理与评估'页：画了肘部图、混淆矩阵、ROC 曲线、预测散点图，"
       "用 matplotlib 画图，st.pyplot() 显示到网页上。")
bullet("地图：用 folium + streamlit-folium 在地图上点选/标点。"
       "国内访问慢时可把底图换成高德地图瓦片。")
doc.add_page_break()

# =====================================================================
# 第 7 章 串起来
# =====================================================================
heading("第七章　把四个文件串起来看（数据流）", level=1)
para("以'用户预测一套房子的价格'为例，看四个文件如何配合：")
para("① 用户在网页填好信息点'预测'　→　发生在 app.py")
para("② app.py 调用 tm.predict_house(df)　→　进入 train_models.py")
para("③ train_models.py 用 joblib 加载 .pkl 模型，算出价格，返回给 app.py")
para("④ app.py 把价格显示在网页上")
para("⑤ app.py 调用 db.upsert_houses(...)　→　进入 database.py")
para("⑥ database.py 把结果写进 MySQL/SQLite")
para("⑦ 用户切到'数据查询'页　→　app.py 调用 db.query_all_houses() 读回展示")
para("（其中 config.py 在全程默默提供路径、数据库账号等配置。）", italic=True)
note("记住这条链：app.py（指挥）→ train_models.py（算）/ database.py（存）→ config.py（配置）。"
     "这就是整个项目的运转方式。")
doc.add_page_break()

# =====================================================================
# 第 8 章 名词小词典
# =====================================================================
heading("第八章　名词小词典（随时查）", level=1)
terms = [
    ("模块 / module", "一个 .py 文件就是一个模块，是代码的基本组织单位。"),
    ("import 导入", "在一个文件里使用另一个文件写好的功能。"),
    ("封装", "把复杂细节包起来，只露出简单入口（如 predict_house 函数）。"),
    ("入口 / entry point", "程序开始运行的那个文件，本项目是 app.py。"),
    ("特征 X / 目标 y", "X 是模型的输入(如成绩)，y 是要预测的答案(如是否复发)。"),
    ("训练集 / 测试集", "训练集给模型学习，测试集藏起来检验模型好坏。"),
    ("标准化", "把不同范围的数值缩放到同一尺度，让特征公平比较。"),
    ("聚类 / 回归 / 分类", "三类任务：分组 / 预测数值 / 判断类别。"),
    ("轮廓系数 / R² / F1", "三类任务各自的'打分指标'，分别用于聚类/回归/分类。"),
    ("序列化 / pickle / .pkl", "把训练好的模型存成文件，下次直接加载使用。"),
    ("__pycache__ / .pyc", "Python 自动生成的编译缓存，加快导入，无需理会。"),
    ("SQL / 数据库", "存取数据的语言和仓库。MySQL 是大型的，SQLite 是单文件小型的。"),
]
for name, desc in terms:
    p = doc.add_paragraph()
    r1 = p.add_run(name + "：")
    r1.bold = True; r1.font.name = "微软雅黑"
    r1._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    r1.font.color.rgb = RGBColor(0x1e, 0x40, 0xaf)
    r2 = p.add_run(desc)
    r2.font.name = "微软雅黑"
    r2._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
doc.add_page_break()

# =====================================================================
# 第 9 章 学习路线
# =====================================================================
heading("第九章　给你的学习路线建议", level=1)
para("按这个顺序学，由易到难，最有效：")
bullet("第 1 步：先把项目跑起来（streamlit run app.py），在网页上把每个功能都点一遍，建立整体印象。")
bullet("第 2 步：读 config.py（最短最简单），理解'配置集中管理'。")
bullet("第 3 步：读 database.py 的查询函数，理解'数据怎么存怎么取'。")
bullet("第 4 步：读 train_models.py 的场景一（聚类最简单），跟着 4 步套路走一遍。")
bullet("第 5 步：读 app.py 的一个页面函数（如 page_scenario2），看它如何串起前面所有部分。")
bullet("第 6 步：尝试做个小改动，比如把分群数从 4 改成 5（改 config.py 的 N_CLUSTERS），"
       "重新训练看效果。改了能跑通，说明你真懂了。")
para("")
para("答辩准备：老师可能会逐行问代码，重点准备——",
     bold=True)
bullet("能说清四个文件各自的职责（用第二章的餐厅比喻）。")
bullet("能解释为什么 pandas 不是算法、sklearn 才是算法。")
bullet("能讲清每个场景用了什么算法、为什么用那个指标选最优。")
bullet("能说明地图、评估图是怎么实现的。")
para("")
para("祝学习顺利！这个项目麻雀虽小五脏俱全，吃透它，机器学习应用开发就入门了。",
     bold=True, color=RGBColor(0x1e, 0x40, 0xaf))

# ---------- 保存 ----------
out_path = "/home/user/aiai/机器学习项目_从零开始学习教程.docx"
doc.save(out_path)
print("已生成:", out_path)
