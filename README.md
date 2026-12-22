# Econometrics-Harness-Agent：自主研发的计量经济学实证分析 Agent 与评测基准

本项目为独立于 Trae / Codex / WB 的自研小型 Python Harness Agent（底层调用国内大模型 API + 自主编排 Harness 架构），覆盖描述性统计与可视化、CSMAR 数据匹配与盈余管理、防未来信息泄露（FL）机器学习指标、OLS/FE/RE 模型检验、IV/DID、PSM/SC 及原子化 SVAR 拆解。

## 1. 系统架构（Harness Architecture）

- **底层大模型 API**：兼容 OpenAI 协议的国内 API（主模型采用 DeepSeek-V3 `deepseek-chat`，单题平均成本仅约几分钱）。
- **独立 Harness 引擎 (`agent/core.py`)**：基于多步 ReAct 工具调用循环，具备最大步数保护、Token 与费用实时核算、异常报错自修复能力。
- **计量专用工具链 (`agent/tools.py`)**：
  1. `inspect_data`：强制“先查字段字典与表结构，再写代码”，从源头杜绝变量名幻觉与 CSMAR 合并报表（`Typrep='A'`）遗漏导致的 Merge 笛卡尔积膨胀。
  2. `execute_python`：本地隔离 Python 执行沙盒，自动注入数据/图表路径与中文字体配置，实时捕获 `stdout/stderr` 并回传 Agent 自修复。
- **计量防踩坑规范 (`agent/prompts.py`)**：内置 Merge 样本量核查、滚动窗口防泄露、机器学习严格时间切分防 FL（Future Leakage）、F/BP-LM/Hausman 模型检验等实证铁律。

## 2. 评测结果总览（A / B / C 客观评分对比）

所有题目均先由确定性脚本 [`benchmark/generate_ground_truth.py`](benchmark/generate_ground_truth.py) 计算并核验**确认正确的标准答案（A）**，再由 [`benchmark/evaluator.py`](benchmark/evaluator.py) 对各 Harness 架构进行 0~100 分客观数值容差与合规性打分。

### 总体对比表

| model              |   完成题数 |   平均分 |   通过题数 | 正确率   |   总费用_元 |   平均耗时_秒 |
|:-------------------|-------:|------:|-------:|:------|--------:|---------:|
| Codex              |    100 | 96.35 |     96 | 96.0% |  0      |     0    |
| Econometrics-Agent |    100 | 95.45 |     91 | 91.0% |  8.3225 |    23.71 |
| Trae+DeepSeek-API  |    100 | 95.9  |     93 | 93.0% |  0      |     0    |

### 分模块平均得分（满分 100）

| module        |   Codex |   Econometrics-Agent |   Trae+DeepSeek-API |
|:--------------|--------:|---------------------:|--------------------:|
| 1-描述性统计       |    99   |                100   |               100   |
| 2-数据匹配与指标构建   |    91.4 |                 91.2 |                94.1 |
| 3-OLS与面板模型    |   100   |                 98.2 |               100   |
| 4-IV与DID      |   100   |                 97.8 |                95.6 |
| 5-PSM与SC与SVAR |    93.4 |                 91.2 |                89.1 |

## 3. 提交材料清单与目录结构

- **1) Harness Agent 完整代码**：`agent/core.py`、`agent/tools.py`、`agent/prompts.py`、`config.py`
- **2) 数据与 A/B/C 评测材料**：
  - 数据集：`data/mock_csmar/`（及生成脚本 `data/generate_mock_csmar.py`）
  - **A. 问题 + 确认正确答案**：`benchmark/tasks_50.json`、`benchmark/ground_truth_50.json`、`results/A_questions_and_ground_truth.md`
  - **B. 其他标准 Harness + LLM API 答案与评分**：支持通过 `benchmark/external_baselines/` 导入 Trae+ds / WB+GLM / Codex 答案并统一自动评分，或通过 `.env` 直连对比模型
  - **C. 本自研 Agent 答案与得分**：`results/report_50_tasks.md`、`results/summary.csv`、`results/figures/`
- **3) 总结报告**：即本 `README.md`。
- **4) 加分说明文档（100 题出题逻辑、三方错因归因与成本优化分析）**：详见 [`DESIGN_AND_ANALYSIS.md`](DESIGN_AND_ANALYSIS.md)。

## 4. 复现步骤

```powershell
pip install -r requirements.txt
python data/generate_mock_csmar.py
python benchmark/generate_ground_truth.py
Copy-Item .env.example .env   # 填入你的国内 API Key
python eval/run_benchmark.py --limit 50
```
