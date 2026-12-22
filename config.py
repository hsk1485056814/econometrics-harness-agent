"""
项目全局配置与成本核算模块
支持国内 OpenAI 兼容 API（DeepSeek / Qwen / GLM / Moonshot 等）
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 项目根目录
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "mock_csmar"
BENCHMARK_DIR = BASE_DIR / "benchmark"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# 确保输出目录存在
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# 加载 .env 文件
load_dotenv(BASE_DIR / ".env")


class ModelConfig:
    """单个模型接入配置"""

    def __init__(self, name: str, api_key: str, base_url: str, model: str):
        self.name = name
        self.api_key = api_key
        self.base_url = base_url
        self.model = model

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key) and not self.api_key.startswith("sk-your-")


# 主 Agent 模型配置
AGENT_MODEL_CONFIG = ModelConfig(
    name="Econometrics-Agent",
    api_key=os.getenv("AGENT_API_KEY", ""),
    base_url=os.getenv("AGENT_BASE_URL", "https://api.deepseek.com/v1"),
    model=os.getenv("AGENT_MODEL", "deepseek-chat"),
)

# 两个对比 Baseline 模型配置
BASELINE_CONFIGS = [
    ModelConfig(
        name=os.getenv("BASELINE1_NAME", "qwen-plus"),
        api_key=os.getenv("BASELINE1_API_KEY", ""),
        base_url=os.getenv("BASELINE1_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        model=os.getenv("BASELINE1_MODEL", "qwen-plus"),
    ),
    ModelConfig(
        name=os.getenv("BASELINE2_NAME", "glm-4-plus"),
        api_key=os.getenv("BASELINE2_API_KEY", ""),
        base_url=os.getenv("BASELINE2_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
        model=os.getenv("BASELINE2_MODEL", "glm-4-plus"),
    ),
]

# Agent 运行限制（防死循环与控成本）
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "8"))
PYTHON_EXEC_TIMEOUT = int(os.getenv("PYTHON_EXEC_TIMEOUT", "45"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.1"))

# 常见国内模型参考单价（单位：人民币元 / 百万 Token，仅用于估算成本）
PRICE_PER_MILLION_TOKENS = {
    "deepseek-chat": {"input": 2.0, "output": 8.0},
    "deepseek-reasoner": {"input": 4.0, "output": 16.0},
    "qwen-plus": {"input": 0.8, "output": 2.0},
    "qwen-coder-plus": {"input": 3.5, "output": 7.0},
    "glm-4-plus": {"input": 5.0, "output": 5.0},
    "default": {"input": 2.0, "output": 8.0},
}


def estimate_cost_cny(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    """估算单次调用的人民币费用"""
    pricing = PRICE_PER_MILLION_TOKENS.get(model_name, PRICE_PER_MILLION_TOKENS["default"])
    return (prompt_tokens * pricing["input"] + completion_tokens * pricing["output"]) / 1_000_000
