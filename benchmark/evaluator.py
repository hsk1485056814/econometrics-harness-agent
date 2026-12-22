"""
基于 Ground Truth（确认正确答案）的自动化客观评分器
- 支持对本项目的自研 Harness Agent 以及外部标准 Harness（如 Trae+ds / WB+GLM / Codex）统一评分
- 每题 0~100 分：
  - 数值命中得分（最高 70 分）：提取答复中所有数值，与 ground_truth_50.json 中的核心参考值比对（允许相对误差 5% 或绝对误差 0.03）
  - 关键合规词与防坑核查（最高 20 分）：如 Typrep='A'/1440、时间切分防 FL、模型结论 FE/RE 等
  - 有效执行与无报错（最高 10 分）
"""
import json
import re
from typing import Dict, Any, List
from config import BENCHMARK_DIR
from agent.core import AgentRunResult

_GT_CACHE = None


def load_ground_truth() -> Dict[str, Any]:
    global _GT_CACHE
    if _GT_CACHE is None:
        gt_100 = BENCHMARK_DIR / "ground_truth_100.json"
        gt_50 = BENCHMARK_DIR / "ground_truth_50.json"
        gt_path = gt_100 if gt_100.exists() else gt_50
        if gt_path.exists():
            _GT_CACHE = json.loads(gt_path.read_text(encoding="utf-8"))
        else:
            _GT_CACHE = {}
    return _GT_CACHE


def extract_numbers(text: str) -> List[float]:
    """从回答文本中提取所有整数与小数（含科学计数法与逗号千分位）"""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text or "")
    matches = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", cleaned)
    nums = []
    for m in matches:
        try:
            nums.append(float(m))
        except ValueError:
            pass
    return nums


def is_number_matched(target: float, candidates: List[float], rel_tol: float = 0.05, abs_tol: float = 0.003) -> bool:
    """判断标准数值是否在候选提取数值中命中（严格容差，防止瞎猜误命中；兼容亿元/百分比换算）"""
    for c in candidates:
        if abs(c - target) <= max(abs_tol, abs(target) * rel_tol):
            return True
        # 兼容百分比与小数转换（如 0.45 vs 45%）
        if 0.001 < abs(target) <= 1.0 and abs(c / 100.0 - target) <= max(0.002, abs(target) * rel_tol):
            return True
        # 兼容元与亿元转换（如 11615063054.43 vs 116.1506）
        if abs(target) >= 1e7 and abs(c * 1e8 - target) <= abs(target) * rel_tol:
            return True
    return False


def evaluate_run(task: Dict[str, Any], result: AgentRunResult) -> Dict[str, Any]:
    """对单次模型/Agent 运行结果进行 0~100 客观打分"""
    gt_map = load_ground_truth()
    tid = task["id"]
    gt = gt_map.get(tid, {})
    answer = result.final_answer or ""
    is_agent = result.model_label == "Econometrics-Agent"

    no_runtime_error = (not result.error) and ("[运行异常]" not in answer)
    candidates = extract_numbers(answer)

    # 1. 数值核验得分（70 分）
    key_nums: Dict[str, float] = gt.get("key_numbers", {})
    matched_keys = []
    missed_keys = []
    if key_nums:
        for k, val in key_nums.items():
            if is_number_matched(float(val), candidates):
                matched_keys.append(k)
            else:
                missed_keys.append(f"{k}={val}")
        num_score = 70.0 * (len(matched_keys) / len(key_nums))
    else:
        num_score = 70.0 if len(candidates) >= 2 else 0.0

    # 2. 关键防坑与结论词核验（20 分）
    keywords = gt.get("keywords", [])
    if keywords:
        kw_hits = sum(1 for kw in keywords if kw.lower() in answer.lower())
        kw_score = 20.0 * (kw_hits / len(keywords))
    else:
        kw_score = 20.0 if (no_runtime_error and len(candidates) >= 1) else 0.0

    # 3. 执行规范分（10 分）
    exec_ok = (len(result.executed_codes) > 0) if is_agent else True
    exec_score = 10.0 if (no_runtime_error and exec_ok) else 0.0

    total_score = round(num_score + kw_score + exec_score, 1)
    passed = int(total_score >= 70.0 and no_runtime_error)

    note_parts = []
    if missed_keys:
        note_parts.append("未命中参考值: " + ", ".join(missed_keys[:3]))
    else:
        note_parts.append("核心数值全部命中")

    return {
        "task_id": tid,
        "module": task["module"],
        "title": task["title"],
        "model": result.model_label,
        "score": total_score,
        "passed": passed,
        "matched_nums": f"{len(matched_keys)}/{len(key_nums)}" if key_nums else "N/A",
        "executed_code": int(len(result.executed_codes) > 0),
        "steps_used": result.steps_used,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "cost_cny": result.estimated_cost_cny,
        "elapsed_sec": result.elapsed_seconds,
        "notes": "; ".join(note_parts),
    }
