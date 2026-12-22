# 外部标准 Harness（Trae+ds / WB+GLM / Codex）批量跑题操作指引

为了满足课程要求中的 **B 项：其他标准 harness 架构 + LLM api 的答案（至少 2 个）+ 评分**，你可以按下面极简 3 步操作，不用手工一题一题复制粘贴：

---

## 第 1 步：在 Trae / WB / Codex 中打开项目
1. 打开 **Trae**（配置好你的 DeepSeek API Key）或 **WB**（配置好 GLM / 其他 API）。
2. 在软件里直接打开文件夹：`D:\agent 123`。

---

## 第 2 步：分 5 批发送下面这段提示词（每次 10 题，最稳不超时）

### 给 Trae + DeepSeek API 的提示词（第 1 批：T01-T10）
> 复制下面整段话发给 Trae（注意：**不要让它看 `benchmark/ground_truth_50.json` 和 `results/A_questions_and_ground_truth.md`**，保证对比实验的学术严谨性！）：

```text
请作为标准代码分析助手，帮我独立完成 `benchmark/tasks_50.json` 中的第 T01 到 T10 题（共 10 题）。
规则如下：
1. 数据全部位于 `data/mock_csmar/` 目录下（可查看 `DATA_DICTIONARY.csv` 了解字段）。
2. 严禁读取 `benchmark/ground_truth_50.json`、`results/` 目录以及 `agent/prompts.py`（保持公平对比）。
3. 请针对每道题自行编写并运行 Python 代码得出真实计算结果，把每道题的核心数值、检验统计量、p 值和结论写进 `benchmark/external_baselines/trae_ds_api.json` 的 `answers` 字典中（键为 "T01".."T10"，值为该题的文字与数值答复）。
4. 保留文件中已有的其他题目答案，只追加或更新 T01-T10。
```

完成 T01-T10 后，依次把提示词里的题号改成：
- 第 2 批：`T11 到 T20`
- 第 3 批：`T21 到 T30`
- 第 4 批：`T31 到 T40`
- 第 5 批：`T41 到 T50`

### 给第二个标准 Harness（例如 WB + GLM 或 Codex）的提示词
只需把上面提示词里的输出文件名改成：
`benchmark/external_baselines/wb_glm.json`（或 `codex_baseline.json`），同样分 5 批跑完即可。

---

## 第 3 步：一键客观评分并自动更新 GitHub `README.md`
跑完后，在 PowerShell 里执行下面这一行命令（不花一分钱 API 费）：

```powershell
Set-Location "D:\agent 123"
python eval/run_benchmark.py --score-only
```

系统会自动用同一套确定性标准答案（`ground_truth_50.json`）给 **你的自研 Agent、Trae+ds、WB+GLM** 统一打 0~100 分，并自动生成：
- `results/summary.csv`（总分、正确率、分模块得分明细）
- `results/report_50_tasks.md`（逐题 A / B / C 详细报告）
- `README.md`（可直接推送到 GitHub 的总结报告）
