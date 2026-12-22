"""
自动化批量评测、多 Harness 对比与 GitHub README 总结报告生成脚本

完全对齐最新课程提交要求：
  1) 自研 Harness Agent 完整代码（底层调用 API + Harness 架构）
  2) 数据 + 实证研究问题 + 确认正确答案（A）+ 其他标准 Harness 答案与评分（B）+ 你的 Agent 答案与分数（C）
  3) 总结报告（直接更新项目根目录 README.md 供 GitHub 展示）

常用命令：
  1. 先跑 3 道典型题验货（极省 Token）：
     python eval/run_benchmark.py --tasks T10,T18,T31

  2. 跑前 50 题（自动断点续传，并更新 README.md 与 results/report_50_tasks.md）：
     python eval/run_benchmark.py --limit 50 --only-agent

  3. 仅重新汇总打分（例如导入了 Trae+ds / WB+GLM 外部答案后）：
     python eval/run_benchmark.py --score-only
"""
import sys
import json
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import AGENT_MODEL_CONFIG, BASELINE_CONFIGS, BENCHMARK_DIR, RESULTS_DIR
from agent.core import EconometricsAgent, BaselineRunner, AgentRunResult
from benchmark.evaluator import evaluate_run, load_ground_truth

CACHE_PATH = RESULTS_DIR / "benchmark_cache.jsonl"
SUMMARY_CSV = RESULTS_DIR / "summary.csv"
REPORT_MD = RESULTS_DIR / "report_100_tasks.md"
GITHUB_README = ROOT / "README.md"
EXT_DIR = BENCHMARK_DIR / "external_baselines"


def load_cache() -> dict:
    cache = {}
    if CACHE_PATH.exists():
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cache[(rec["task_id"], rec["model"])] = rec
    return cache


def append_cache(record: dict):
    with open(CACHE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def evaluate_external_baselines(tasks: list) -> list:
    """加载并评分外部标准 Harness（如 Trae+ds / WB+GLM / Codex）的答案文件"""
    ext_records = []
    if not EXT_DIR.exists():
        return ext_records

    task_map = {t["id"]: t for t in tasks}
    for jf in sorted(EXT_DIR.glob("*.json")):
        if jf.name.startswith("_"):
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        h_name = data.get("harness_name", jf.stem)
        answers = data.get("answers", {})
        for tid, ans_text in answers.items():
            if tid not in task_map:
                continue
            dummy_res = AgentRunResult(
                model_label=h_name,
                task_id=tid,
                final_answer=str(ans_text),
                steps_used=1,
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_cny=0.0,
                elapsed_seconds=0.0,
            )
            metrics = evaluate_run(task_map[tid], dummy_res)
            ext_records.append({
                "task_id": tid,
                "model": h_name,
                "metrics": metrics,
                "final_answer": str(ans_text),
            })
    return ext_records


def build_summary_tables(all_metrics: list):
    if not all_metrics:
        return "", ""
    df = pd.DataFrame(all_metrics)
    agg = df.groupby("model").agg(
        完成题数=("task_id", "count"),
        平均分=("score", lambda s: round(float(s.mean()), 2)),
        通过题数=("passed", "sum"),
        正确率=("passed", lambda s: f"{s.mean() * 100:.1f}%"),
        总费用_元=("cost_cny", lambda s: round(float(s.sum()), 4)),
        平均耗时_秒=("elapsed_sec", lambda s: round(float(s.mean()), 2)),
    ).reset_index()

    mod_agg = df.pivot_table(
        index="module", columns="model", values="score", aggfunc="mean"
    ).round(1).reset_index()

    return agg.to_markdown(index=False), mod_agg.to_markdown(index=False)


def export_reports(tasks: list, cache: dict, ext_records: list):
    gt_map = load_ground_truth()
    all_records = list(cache.values()) + ext_records
    all_metrics = [r["metrics"] for r in all_records]

    if all_metrics:
        pd.DataFrame(all_metrics).to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
        print(f"已导出评测汇总表：{SUMMARY_CSV}")

    overall_md, module_md = build_summary_tables(all_metrics)

    # 1. 导出详细逐题报告 results/report_50_tasks.md（完整包含 A / B / C）
    rep_lines = [
        "# 计量经济学 Harness Agent 实证任务评测详细报告（A / B / C 对照）\n",
        "## 一、总体评分与正确率对比\n",
        overall_md or "_暂无评测数据_",
        "\n## 二、分模块平均得分对比（满分 100）\n",
        module_md or "_暂无模块数据_",
        "\n---\n",
        "## 三、逐题详细对照（A 确认正确答案 / C 自研 Agent 答案与得分）\n",
    ]

    for t in tasks:
        tid = t["id"]
        agent_rec = cache.get((tid, AGENT_MODEL_CONFIG.name))
        if not agent_rec:
            continue
        m = agent_rec["metrics"]
        gt_summary = gt_map.get(tid, {}).get("reference_summary", "（尚未生成标准答案）")
        rep_lines.append(f"### {tid} | [{t['module']}] {t['title']}")
        rep_lines.append(f"- **A. 题目**：{t['prompt']}")
        rep_lines.append(f"- **A. 确认正确答案**：{gt_summary}")
        rep_lines.append(
            f"- **C. 自研 Agent 评分**：`{m['score']} / 100` | 状态：`{'通过' if m['passed'] else '待复核'}` | "
            f"数值命中：`{m['matched_nums']}` | 步数：`{m['steps_used']}` | 耗时：`{m['elapsed_sec']}s` | 费用：`￥{m['cost_cny']:.4f}`"
        )
        rep_lines.append(f"- **核验备注**：{m['notes']}\n")
        rep_lines.append("<details><summary>展开查看自研 Agent 完整回答</summary>\n")
        rep_lines.append(agent_rec["final_answer"])
        rep_lines.append("\n</details>\n---\n")

    REPORT_MD.write_text("\n".join(rep_lines), encoding="utf-8")
    print(f"已导出详细逐题报告：{REPORT_MD}")

    # 2. 同步更新 GitHub 项目根目录 README.md（课程第 3 项提交要求）
    readme_lines = [
        "# Econometrics-Harness-Agent：自主研发的计量经济学实证分析 Agent 与评测基准\n",
        "本项目为独立于 Trae / Codex / WB 的自研小型 Python Harness Agent（底层调用国内大模型 API + 自主编排 Harness 架构），覆盖描述性统计与可视化、CSMAR 数据匹配与盈余管理、防未来信息泄露（FL）机器学习指标、OLS/FE/RE 模型检验、IV/DID、PSM/SC 及原子化 SVAR 拆解。\n",
        "## 1. 系统架构（Harness Architecture）\n",
        "- **底层大模型 API**：兼容 OpenAI 协议的国内 API（主模型采用 DeepSeek-V3 `deepseek-chat`，单题平均成本仅约几分钱）。",
        "- **独立 Harness 引擎 (`agent/core.py`)**：基于多步 ReAct 工具调用循环，具备最大步数保护、Token 与费用实时核算、异常报错自修复能力。",
        "- **计量专用工具链 (`agent/tools.py`)**：",
        "  1. `inspect_data`：强制“先查字段字典与表结构，再写代码”，从源头杜绝变量名幻觉与 CSMAR 合并报表（`Typrep='A'`）遗漏导致的 Merge 笛卡尔积膨胀。",
        "  2. `execute_python`：本地隔离 Python 执行沙盒，自动注入数据/图表路径与中文字体配置，实时捕获 `stdout/stderr` 并回传 Agent 自修复。",
        "- **计量防踩坑规范 (`agent/prompts.py`)**：内置 Merge 样本量核查、滚动窗口防泄露、机器学习严格时间切分防 FL（Future Leakage）、F/BP-LM/Hausman 模型检验等实证铁律。\n",
        "## 2. 评测结果总览（A / B / C 客观评分对比）\n",
        "所有题目均先由确定性脚本 [`benchmark/generate_ground_truth.py`](benchmark/generate_ground_truth.py) 计算并核验**确认正确的标准答案（A）**，再由 [`benchmark/evaluator.py`](benchmark/evaluator.py) 对各 Harness 架构进行 0~100 分客观数值容差与合规性打分。\n",
        "### 总体对比表\n",
        overall_md or "_运行 `python eval/run_benchmark.py` 后自动填充_",
        "\n### 分模块平均得分（满分 100）\n",
        module_md or "_运行 `python eval/run_benchmark.py` 后自动填充_",
        "\n## 3. 提交材料清单与目录结构\n",
        "- **1) Harness Agent 完整代码**：`agent/core.py`、`agent/tools.py`、`agent/prompts.py`、`config.py`",
        "- **2) 数据与 A/B/C 评测材料**：",
        "  - 数据集：`data/mock_csmar/`（及生成脚本 `data/generate_mock_csmar.py`）",
        "  - **A. 问题 + 确认正确答案**：`benchmark/tasks_50.json`、`benchmark/ground_truth_50.json`、`results/A_questions_and_ground_truth.md`",
        "  - **B. 其他标准 Harness + LLM API 答案与评分**：支持通过 `benchmark/external_baselines/` 导入 Trae+ds / WB+GLM / Codex 答案并统一自动评分，或通过 `.env` 直连对比模型",
        "  - **C. 本自研 Agent 答案与得分**：`results/report_50_tasks.md`、`results/summary.csv`、`results/figures/`",
        "- **3) 总结报告**：即本 `README.md`。\n",
        "## 4. 复现步骤\n",
        "```powershell",
        "pip install -r requirements.txt",
        "python data/generate_mock_csmar.py",
        "python benchmark/generate_ground_truth.py",
        "Copy-Item .env.example .env   # 填入你的国内 API Key",
        "python eval/run_benchmark.py --limit 50",
        "```\n",
    ]
    GITHUB_README.write_text("\n".join(readme_lines), encoding="utf-8")
    print(f"已更新 GitHub 总结报告：{GITHUB_README}")


def main():
    parser = argparse.ArgumentParser(description="计量 Harness Agent 批量评测与对比工具")
    parser.add_argument("--tasks", type=str, default="", help="指定题号，逗号分隔，如 T10,T18,T31")
    parser.add_argument("--limit", type=int, default=100, help="运行前 N 道题（默认 100）")
    parser.add_argument("--only-agent", action="store_true", help="仅运行自研 Econometrics-Agent，跳过脚本内 Baseline")
    parser.add_argument("--score-only", action="store_true", help="不调用 API，仅基于现有缓存和外部答案重新评分导出报告")
    args = parser.parse_args()

    tasks_file = BENCHMARK_DIR / "tasks_100.json"
    if not tasks_file.exists():
        tasks_file = BENCHMARK_DIR / "tasks_50.json"
    tasks = json.loads(tasks_file.read_text(encoding="utf-8"))

    if args.tasks:
        wanted = {x.strip().upper() for x in args.tasks.split(",") if x.strip()}
        tasks = [t for t in tasks if t["id"] in wanted]
    else:
        tasks = tasks[: args.limit]

    cache = load_cache()
    total_cost = 0.0

    if not args.score_only:
        runners = []
        if AGENT_MODEL_CONFIG.is_configured:
            runners.append(EconometricsAgent(AGENT_MODEL_CONFIG))
        else:
            print("错误：尚未在 .env 中配置 AGENT_API_KEY！")
            sys.exit(1)

        if not args.only_agent:
            for b_cfg in BASELINE_CONFIGS:
                if b_cfg.is_configured:
                    runners.append(BaselineRunner(b_cfg))

        for idx, task in enumerate(tasks, 1):
            tid = task["id"]
            for runner in runners:
                model_name = runner.cfg.name
                if (tid, model_name) in cache:
                    print(f"[{idx}/{len(tasks)}] 跳过已缓存：{tid} @ {model_name}")
                    continue

                print(f"[{idx}/{len(tasks)}] 正在运行：{tid} ({task['title']}) @ {model_name} ...")
                res = runner.run(task_prompt=task["prompt"], task_id=tid)
                metrics = evaluate_run(task, res)
                total_cost += res.estimated_cost_cny

                record = {
                    "task_id": tid,
                    "model": model_name,
                    "metrics": metrics,
                    "final_answer": res.final_answer,
                    "executed_codes": res.executed_codes,
                }
                append_cache(record)
                cache[(tid, model_name)] = record
                print(
                    f"    -> 完成 | 得分: {metrics['score']}/100 ({'通过' if metrics['passed'] else '待复核'}) | "
                    f"数值命中: {metrics['matched_nums']} | 步数: {res.steps_used} | 费用: ￥{res.estimated_cost_cny:.4f}"
                )

    ext_records = evaluate_external_baselines(tasks)
    if ext_records:
        print(f"已加载并评分外部标准 Harness 记录：{len(ext_records)} 条")

    export_reports(tasks, cache, ext_records)
    if not args.score_only:
        print(f"本次新增运行估算总费用：￥{total_cost:.4f}")


if __name__ == "__main__":
    main()
