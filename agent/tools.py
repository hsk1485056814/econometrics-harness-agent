"""
Agent 工具链：
1. inspect_data  : 探查数据目录、检索字段字典、预览表结构与缺失值
2. execute_python: 隔离执行 Python 代码，自动配置中文字体与环境变量，返回 stdout/stderr
"""
import os
import sys
import json
import tempfile
import subprocess
from pathlib import Path
import pandas as pd

from config import BASE_DIR, DATA_DIR, FIGURES_DIR, PYTHON_EXEC_TIMEOUT

# OpenAI Function Calling 标准工具声明（兼容 DeepSeek / Qwen / GLM）
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "inspect_data",
            "description": (
                "探查本地计量数据目录。可列出所有可用数据表、按中文或英文关键词检索字段字典(DATA_DICTIONARY.csv)、"
                "或查看某张 CSV 表的列名、数据类型、缺失率、行数与前 5 行样本。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list_files", "search_dictionary", "preview_table"],
                        "description": "操作类型：list_files(列出所有表), search_dictionary(按关键词查字段字典), preview_table(查看指定表结构与前5行)",
                    },
                    "query": {
                        "type": "string",
                        "description": "当 action=search_dictionary 时的检索关键词（如 '资产'、'盈余'、'Typrep'、'TFP'）；当 action=preview_table 时的表文件名（如 'FS_Combas.csv'）。",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute_python",
            "description": (
                "在本地 Python 环境中执行一段数据分析/计量建模/可视化代码，并返回标准输出(stdout)和报错信息(stderr)。"
                "环境变量 DATA_DIR 指向数据文件夹，FIGURES_DIR 指向图表保存文件夹。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "完整可运行的 Python 代码。务必使用 print() 输出你需要观察的统计量、检验结果和最终数值。",
                    }
                },
                "required": ["code"],
            },
        },
    },
]


def inspect_data(action: str, query: str = "") -> str:
    """探查数据文件与字段字典"""
    data_dir = Path(DATA_DIR)
    if not data_dir.exists():
        return f"错误：数据目录不存在 ({data_dir})，请先运行 data/generate_mock_csmar.py。"

    if action == "list_files":
        files = sorted(data_dir.glob("*.csv"))
        lines = [f"数据目录：{data_dir}", "可用 CSV 文件列表："]
        for f in files:
            try:
                df = pd.read_csv(f, nrows=2)
                # 快速统计总行数
                with open(f, "r", encoding="utf-8-sig", errors="ignore") as fp:
                    n_rows = sum(1 for _ in fp) - 1
                lines.append(f"- {f.name} | 行数: {n_rows} | 列数: {len(df.columns)} | 列名: {list(df.columns)}")
            except Exception as e:
                lines.append(f"- {f.name} | 读取失败: {e}")
        return "\n".join(lines)

    if action == "search_dictionary":
        dict_path = data_dir / "DATA_DICTIONARY.csv"
        if not dict_path.exists():
            return "未找到 DATA_DICTIONARY.csv，请使用 list_files 和 preview_table 查看各表。"
        df_dict = pd.read_csv(dict_path)
        if not query.strip():
            return df_dict.to_string(index=False)
        keywords = [k.strip() for k in query.replace("，", ",").replace(" ", ",").split(",") if k.strip()]
        mask = pd.Series(False, index=df_dict.index)
        for kw in keywords:
            row_hit = df_dict.astype(str).apply(lambda col: col.str.contains(kw, case=False, na=False)).any(axis=1)
            mask = mask | row_hit
        matched = df_dict[mask]
        if matched.empty:
            return f"在字段字典中未检索到与 '{query}' 匹配的记录。可用表：{df_dict['Table'].unique().tolist()}"
        return f"字段字典匹配结果（共 {len(matched)} 条）：\n" + matched.to_string(index=False)

    if action == "preview_table":
        filename = query.strip()
        if not filename.endswith(".csv"):
            filename += ".csv"
        fpath = data_dir / filename
        if not fpath.exists():
            return f"错误：未找到文件 {filename}。请先用 list_files 确认文件名。"
        df = pd.read_csv(fpath, dtype={"Stkcd": str})
        missing_pct = (df.isna().mean() * 100).round(2).to_dict()
        summary = [
            f"表名：{filename} | 形状：{df.shape[0]} 行 × {df.shape[1]} 列",
            f"数据类型：{df.dtypes.astype(str).to_dict()}",
            f"缺失率(%)：{missing_pct}",
            "前 5 行样本：",
            df.head(5).to_string(index=False),
        ]
        return "\n".join(summary)

    return f"不支持的操作类型：{action}"


def execute_python(code: str) -> str:
    """在子进程中安全执行 Python 代码，自动注入路径与中文字体配置"""
    prelude = f"""
import os, warnings
warnings.filterwarnings("ignore")
os.environ["MPLBACKEND"] = "Agg"
DATA_DIR = r"{str(DATA_DIR)}"
FIGURES_DIR = r"{str(FIGURES_DIR)}"
try:
    import matplotlib
    matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
except Exception:
    pass
"""
    full_code = prelude + "\n" + code

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", encoding="utf-8", delete=False, dir=str(BASE_DIR)
    ) as tmp:
        tmp.write(full_code)
        tmp_path = Path(tmp.name)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["DATA_DIR"] = str(DATA_DIR)
    env["FIGURES_DIR"] = str(FIGURES_DIR)

    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            cwd=str(BASE_DIR),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=PYTHON_EXEC_TIMEOUT,
        )
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        # 截断过长输出，避免浪费 Token
        if len(stdout) > 4500:
            stdout = stdout[:4500] + "\n...[stdout 已截断]..."
        if len(stderr) > 2500:
            stderr = stderr[:2500] + "\n...[stderr 已截断]..."

        result = {
            "exit_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }
        return json.dumps(result, ensure_ascii=False, indent=2)
    except subprocess.TimeoutExpired:
        return json.dumps(
            {"exit_code": -1, "stdout": "", "stderr": f"代码执行超时（超过 {PYTHON_EXEC_TIMEOUT} 秒），请优化代码性能或拆分计算。"},
            ensure_ascii=False,
        )
    except Exception as e:
        return json.dumps({"exit_code": -1, "stdout": "", "stderr": f"执行器异常: {e}"}, ensure_ascii=False)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def dispatch_tool(tool_name: str, arguments_json: str) -> str:
    """统一工具分发器"""
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as e:
        return f"工具参数 JSON 解析失败: {e}"

    if tool_name == "inspect_data":
        return inspect_data(action=args.get("action", "list_files"), query=args.get("query", ""))
    if tool_name == "execute_python":
        return execute_python(code=args.get("code", ""))
    return f"未知工具：{tool_name}"
