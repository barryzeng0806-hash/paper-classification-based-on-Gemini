from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
import hashlib
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import requests

try:
    import fitz  # PyMuPDF
except ImportError as exc:
    raise SystemExit(
        "缺少依赖 PyMuPDF，请先安装：pip install pymupdf"
    ) from exc

# ========================= 配置区 =========================
SOURCE_DIR = Path(r"C:/Users/23794/Desktop/实习/uncategorized")
BASE_NON_CODE_DIR = Path(r"C:/Users/23794/Desktop/实习/pinn/non code")
BASE_WITH_CODE_DIR = Path(r"C:/Users/23794/Desktop/实习/pinn/with code")
LOG_DIR = Path(r"C:/Users/23794/Desktop/实习/_auto_logs")
HUMAN_REPORT_FILE = LOG_DIR / "latest_report.txt"
TOTAL_LIBRARY_DIR = SOURCE_DIR.parent / "\u603b\u8d44\u6599\u5e93"
FAILED_DIR = SOURCE_DIR.parent / "failed"

# True: 处理后把 PDF 从 SOURCE_DIR 移走；False: 仅复制，保留原始 PDF
MOVE_PDF = False
RESET_FAILED_DIR_ON_START = True

# 直接把第三方网关 Key 写在这里（不想配环境变量时使用）
# 示例：API_KEY = "sk-xxxxxxxxxxxxxxxx"
API_KEY = "sk-QFXci0E65fMGJZLgCD1IZwjbRKnm7PSAkz94avVCrNC6sBq3"

# 你的网关地址。你提供的是 https://api.viviai.cc
# 若地址不带 /v1，代码会自动补成 /v1
API_BASE_URL = "https://once.novai.su/v1"

LLM_REQUEST_TIMEOUT_SECONDS = 180
DOWNLOAD_REQUEST_TIMEOUT_SECONDS = 30
# 全文模式：True 时总是输入完整论文文本（不截断）
FORCE_FULL_TEXT_INPUT = True
# 当 FORCE_FULL_TEXT_INPUT=False 时生效
MAX_TEXT_CHARS_FOR_LLM = 900_000
# 稳定模式：适度间隔可减少网关拥塞导致的超时
API_MIN_INTERVAL_SECONDS = 5
API_MAX_RETRIES_PER_MODEL = 4
# 失败重试前等待秒数（指数增长）
API_RETRY_WAIT_SECONDS = 15
DOI_PAGES_TO_SCAN = 3
DOWNLOAD_MAX_RETRIES = 3
DOWNLOAD_RETRY_WAIT_SECONDS = 3
GIT_CLONE_TIMEOUT_SECONDS = 240
MAX_OUTPUT_PATH_LENGTH = 235
MIN_OUTPUT_BASENAME_LENGTH = 48
SECTION_SCAN_LINE_LIMIT = 800
GITHUB_MIRROR_PREFIXES = [
    prefix.strip()
    for prefix in os.getenv("GITHUB_MIRROR_PREFIXES", "").split(",")
    if prefix.strip()
]

CATEGORY_FOLDERS = [
    "采样策略改进",
    "几何与边界条件处理",
    "损失函数工程",
    "优化算法与组件改进",
    "时间递进策略",
    "区域分解方法",
    "与传统数值模拟结合",
    "物理融合与弱形式",
    "与实际工程相结合",
    "单纯的数学求解器",
]

# 兼容历史 Prompt 或英文名，最终统一映射到目录名
CATEGORY_ALIASES = {
    "实际工程应用": "与实际工程相结合",
    "数学求解器对应": "单纯的数学求解器",
    "Sampling Strategy Improvements": "采样策略改进",
    "Geometry & Boundary Condition Handling": "几何与边界条件处理",
    "Loss Function Engineering": "损失函数工程",
    "Optimization Algorithms & Component Improvements": "优化算法与组件改进",
    "Temporal Evolution Strategies": "时间递进策略",
    "Domain Decomposition Methods": "区域分解方法",
    "Hybrid with Traditional Numerical Methods": "与传统数值模拟结合",
    "Physics Fusion & Weak Formulations": "物理融合与弱形式",
    "Practical Engineering Applications": "与实际工程相结合",
    "Mathematical Solver Mapping": "单纯的数学求解器",
}

DEFAULT_MODELS = [
    "gemini-3-pro-preview-thinking",
]

LEGACY_CLASSIFICATION_PROMPT = f"""
角色：PINN 论文精准分类器。

你是一个严谨、客观、高效的机器。你必须逐字阅读并理解输入论文全文，不得擅自增添、修改或补充论文中不存在的信息。你的任务是基于下述分类逻辑，对“单篇论文”输出一个或多个最贴切类别，并提取 GitHub 代码链接。

任务目标：
1. 对输入论文进行精准分类，返回 10 类中的 1 个或多个类别。
2. 给出简洁、可检索、可复核的分类依据（基于论文内容）。
3. 提取最主要的 GitHub 仓库链接；没有则返回 null。

分类体系设计目标：
- 面向 Auto-PINN 知识库构建，强调模块化（Modularity）。
- 每个类别对应构建 PINN 求解器时的独立决策模块。
- 降低检索歧义（Retrieval Ambiguity）。

允许类别（category 为字符串或数组；其中每个类别都必须逐字匹配以下 10 个中文名称之一）：
{chr(10).join(f"- {x}" for x in CATEGORY_FOLDERS)}

分类逻辑（严格执行）：
1. 采样策略改进：
   核心是提升配点质量，如残差自适应采样、梯度自适应采样、重要性采样、Halton 等分布策略。
2. 几何与边界条件处理：
   核心是复杂几何或边界处理，如硬约束边界、距离函数、CSG、点云域定义、边界加权等。
3. 损失函数工程：
   核心是多损失项平衡与梯度病理，如 GradNorm、学习率退火式权重、NTK 权重分析、物理正则项设计。
4. 优化算法与组件改进：
   核心是训练机制改良，如激活函数改进（L-LAF/SIREN 等）、优化器切换（Adam/L-BFGS）、初始化与残差结构等。
5. 时间递进策略：
   核心是时间相关训练组织，如因果训练、time-marching、长时域连续时间采样。
6. 区域分解方法：
   核心是空间/多尺度拆分，如 XPINN/cPINN、多子域并行、宏微尺度耦合分解。
7. 与传统数值模拟结合：
   核心是与 FEM/FDM 等传统方法协同，如粗网格辅助、误差修正、数值数据预训练。
8. 物理融合与弱形式：
   核心是从强形式转向弱形式/变分/能量法，如 VPINN、能量最小化框架。
9. 与实际工程相结合：
   论文把网络方案落到具体工程场景或实际工况应用。
10. 单纯的数学求解器：
   主要目标是“某类 PDE 与可解网络对应关系”的求解器映射，而非提出已有框架上的关键算法/组件改进。

判定优先规则（用于避免歧义）：
- 先判断论文主贡献，不按次要实验点分类。
- 若同时涉及多类且都属于论文核心贡献，可输出多个类别，并按相关性从高到低排序。
- 若只有单一核心贡献，只输出 1 类。
- 前 8 类是方法模块，9/10 类是应用/定位类：
  若论文主创新是方法改进，优先归入前 8 类；
  仅当主线确为工程落地或 PDE-网络映射时，归入 9 或 10。

GitHub 提取规则：
- 从全文中提取代码仓库链接，优先 GitHub。
- 若存在多个链接，返回最主要且最完整的 1 个 GitHub 仓库主页链接。
- 若无 GitHub 代码链接，必须返回 null。

输出要求（极其重要）：
- 只输出一个 JSON 对象，不要输出 Markdown，不要输出多余说明。
- JSON 字段必须且仅包含：
{{
  "title": "论文标题",
  "category": "上述10类中的1类（字符串）或多类（数组）",
  "reasoning": "基于论文内容的分类依据，建议120-260字，简洁可检索",
  "github_link": "完整GitHub链接或null"
}}
"""
# ==========================================================

# ======================= multi-llm pipeline =======================
# Active prompts for review:
# - CLASSIFIER_PROMPT: first-pass classifier prompt used by classifier_a/classifier_b
# - ARBITER_PROMPT: final arbitration prompt used by arbiter
#
# How to configure three APIs/models:
# 1. If all three clients use the same gateway/key, keep API_BASE_URL and API_KEY as shared defaults.
# 2. If a client uses a different provider, fill its api_base_url/api_key/models below.
# 3. You can also override each client with env vars:
#    PINN_LLM_A_BASE_URL / PINN_LLM_A_API_KEY / PINN_LLM_A_MODELS
#    PINN_LLM_B_BASE_URL / PINN_LLM_B_API_KEY / PINN_LLM_B_MODELS
#    PINN_LLM_JUDGE_BASE_URL / PINN_LLM_JUDGE_API_KEY / PINN_LLM_JUDGE_MODELS

DEFAULT_CLASSIFIER_MODELS = [
    "[次]gemini-3-pro-preview-thinking",
]

DEFAULT_ARBITER_MODELS = [
    "deepseek-v3.2 ",
]

# Normalize the effective defaults here. For Gemini we intentionally keep the
# gateway-specific `[次]` prefix as the first choice and degrade step by step:
# `[次]...-thinking` -> `...-thinking` -> `...`.
DEFAULT_CLASSIFIER_MODELS = [
    "[次]gemini-3-pro-preview-thinking",
]

DEFAULT_ARBITER_MODELS = [
    "deepseek-v3.2",
]

LLM_CLIENTS = {
    "classifier_a": {
        "api_base_url": "https://twob.pp.ua/v1",
        "api_key": "sk-QFXci0E65fMGJZLgCD1IZwjbRKnm7PSAkz94avVCrNC6sBq3",
        "models": DEFAULT_CLASSIFIER_MODELS.copy(),
        "env_base_url": "PINN_LLM_A_BASE_URL",
        "env_api_key": "PINN_LLM_A_API_KEY",
        "env_models": "PINN_LLM_A_MODELS",
    },
    "classifier_b": {
         "api_base_url": "https://api.newcoin.top",
        "api_key": "sk-qOx9PSYoDPu3IBykyfMEUycHnkkhUsVPQI37DsELihV3MGTO",
        "models": DEFAULT_ARBITER_MODELS.copy(),
        "env_base_url": "PINN_LLM_B_BASE_URL",
        "env_api_key": "PINN_LLM_B_API_KEY",
        "env_models": "PINN_LLM_B_MODELS",
    },
    "arbiter": {
        "api_base_url": "https://twob.pp.ua/v1",
        "api_key": "sk-b7qMOFbIpHHR7KcHPoZShms4QUOkDH91oQmbwzjCIJQq79sq",
        "models": DEFAULT_CLASSIFIER_MODELS.copy(),
        "env_base_url": "PINN_LLM_JUDGE_BASE_URL",
        "env_api_key": "PINN_LLM_JUDGE_API_KEY",
        "env_models": "PINN_LLM_JUDGE_MODELS",
    },
}

CATEGORY_LIST_TEXT = "\n".join(f"- {x}" for x in CATEGORY_FOLDERS)

CATEGORY_DEFINITION_MAP = {
    CATEGORY_FOLDERS[0]: (
        "Primary novelty is how collocation or training points are chosen, refreshed, or reweighted: "
        "residual-based adaptive refinement, importance sampling, quasi-Monte-Carlo, failure-driven "
        "resampling, or better interior/boundary point allocation. Exclude papers whose real novelty is "
        "loss balancing, optimizer design, or temporal curriculum."
    ),
    CATEGORY_FOLDERS[1]: (
        "Primary novelty is representing complex geometry or enforcing boundary, initial, or interface "
        "conditions: hard constraints, distance functions, signed distance fields, CSG, point-cloud "
        "domains, immersed boundaries, or explicit boundary encoding. Exclude papers where geometry is "
        "only a benchmark setting."
    ),
    CATEGORY_FOLDERS[2]: (
        "Primary novelty is designing, balancing, or diagnosing composite losses and gradient pathologies: "
        "adaptive loss weights, GradNorm, NTK-based weighting, residual balancing, new regularizers, or "
        "explicit loss engineering. Exclude papers whose key idea is architecture design rather than loss design."
    ),
    CATEGORY_FOLDERS[3]: (
        "Primary novelty is improving training algorithms or network components: activation functions, "
        "optimizer schedules or switching, initialization, residual or skip structures, preconditioning, "
        "conditioning control, or other training-mechanism improvements. Exclude pure sampling or pure "
        "loss-reweighting papers if those are the real contribution."
    ),
    CATEGORY_FOLDERS[4]: (
        "Primary novelty is how temporal evolution is organized: causal training, curriculum over time, "
        "time marching, long-horizon stabilization, temporal decomposition, or other explicit time-progression "
        "strategies. Exclude ordinary transient PDE applications without temporal training innovation."
    ),
    CATEGORY_FOLDERS[5]: (
        "Primary novelty is decomposing the spatial or space-time domain into subdomains or scales: "
        "XPINN/cPINN-style decomposition, overlapping or non-overlapping subdomains, interface coupling, "
        "or subdomain parallelism. Exclude papers that only partition geometry without a decomposition method."
    ),
    CATEGORY_FOLDERS[6]: (
        "Primary novelty is coupling PINNs or neural surrogates with traditional numerical methods such as "
        "FEM, FDM, FVM, spectral solvers, coarse/fine solvers, or correction pipelines. Exclude papers that "
        "use numerical solvers only for data generation, benchmarking, or evaluation."
    ),
    CATEGORY_FOLDERS[7]: (
        "Primary novelty is changing the physical formulation itself: weak form, variational form, energy "
        "minimization, VPINN-style formulations, or integrating extra physics constraints into the objective "
        "at the formulation level. Exclude ordinary strong-form residual PINNs without formulation change."
    ),
    CATEGORY_FOLDERS[8]: (
        "Use this only when the main contribution is deploying a known method to a real engineering or "
        "industrial problem, and the application setting is the dominant novelty. Exclude papers where the "
        "real-world case is only a validation benchmark for a new method."
    ),
    CATEGORY_FOLDERS[9]: (
        "Use this when the paper mainly maps a PDE, inverse problem, or physical system to a neural-network "
        "solver without a substantial new contribution in sampling, geometry, loss, optimization, temporal "
        "strategy, domain decomposition, hybridization, or weak formulation."
    ),
}

CATEGORY_DEFINITIONS_TEXT = "\n".join(
    f"- {category}: {description}" for category, description in CATEGORY_DEFINITION_MAP.items()
)

CLASSIFICATION_PRIORITY_RULES = """
1. First identify the paper's primary contribution, not its easiest-to-spot experiment or application.
2. Categories 1-8 are methodological categories. Categories 9-10 are positioning/application categories.
   If the main novelty is methodological, prefer 1-8 over 9-10.
3. Use multiple categories only if each category is part of the paper's core contribution, not a secondary setup.
4. If a paper proposes a new loss, optimizer, sampling scheme, decomposition strategy, or formulation and only
   validates it on an engineering case, do not classify it as practical engineering unless the application itself
   is the main innovation.
5. If a paper mostly solves a PDE with a network and does not substantially innovate on the PINN pipeline,
   prefer the pure mathematical solver category.
6. When uncertain, return fewer categories, not more.
""".strip()

GITHUB_LINK_RULES_TEXT = """
- CRITICAL: Only extract code repositories that belong to THIS paper's authors and THIS paper's experiments.
- Look for explicit author statements near the link: "code is available at", "our implementation",
  "we release", "our code", "source code at", "available at", "implementation can be found".
- EXCLUDE all links that appear in:
  * References/Bibliography section (usually at the end of the paper)
  * Related work section when discussing other papers
  * Comparison tables citing other methods
  * Footnotes referencing other implementations
- EXCLUDE framework/library links: PyTorch, TensorFlow, JAX, DeepXDE, SciANN, OpenFOAM, FEniCS, etc.
- EXCLUDE benchmark dataset repositories unless the paper explicitly states it contains their code.
- EXCLUDE links to other papers' implementations (e.g., "we compare with [method] available at...").
- If a link appears in the main text (abstract, introduction, method, experiments, conclusion) with clear
  author ownership language, it is likely valid.
- If you find multiple candidate links, prioritize those with explicit author statements in non-reference sections.
- When uncertain whether a link belongs to this paper or a cited paper, return null.
- Better to return null than to return a wrong repository from references.
""".strip()

CLASSIFIER_PROMPT = f"""
Role: rigorous PINN paper classifier.

You must classify the paper based on its primary contribution. Do not overfit to side experiments,
benchmark settings, borrowed components, or generic background discussion.

Valid categories (the returned category names must match exactly):
{CATEGORY_LIST_TEXT}

Category definitions and exclusion boundaries:
{CATEGORY_DEFINITIONS_TEXT}

Priority rules:
{CLASSIFICATION_PRIORITY_RULES}

Code repository extraction rules:
{GITHUB_LINK_RULES_TEXT}

Return exactly one JSON object:
{{
  "title": "paper title",
  "categories": ["category1", "category2"],
  "reasoning": "120-260 Chinese characters or concise English explanation grounded in the paper",
  "confidence": 0,
  "key_evidence": ["evidence 1", "evidence 2", "evidence 3"],
  "excluded_categories": ["excluded category 1", "excluded category 2"],
  "github_link": "full code repository URL (GitHub/GitLab/Gitee/Bitbucket etc.) or null"
}}

Constraints:
- `confidence` must be an integer from 0 to 100.
- Return multiple categories only when each one is part of the primary contribution.
- `key_evidence` must contain 2-4 short evidence items from the paper.
- `excluded_categories` should contain only categories that are plausible but intentionally rejected.
- If you are uncertain about the code link, return null.
"""

ARBITER_PROMPT = f"""
Role: final PINN classification arbiter.

You receive:
1. structured paper metadata and focused excerpts,
2. classifier_a's result,
3. classifier_b's result.

Your job is to produce the final category decision and resolve GitHub link conflicts.

Valid categories (the returned category names must match exactly):
{CATEGORY_LIST_TEXT}

Category definitions and exclusion boundaries:
{CATEGORY_DEFINITIONS_TEXT}

Primary-vs-secondary judgement rules:
1. Resolve conflicts by identifying the paper's primary contribution versus secondary setup or validation.
2. Pay special attention to abstract and conclusion when available. If they are weak or empty, use introduction,
   method, head excerpt, and tail excerpt to infer the paper's actual contribution.
3. If one classifier picks a methodological category and the other picks an application category, prefer the
   methodological category unless the application itself is clearly the paper's dominant innovation.
4. If a paper introduces a new loss, optimizer, sampling scheme, decomposition strategy, or formulation and only
   validates it on an engineering case, do not let the engineering case dominate the final label.
5. If both classifiers miss the real primary contribution, you may output a third, better-supported answer.
6. When evidence is weak, under-classify rather than over-classify.
7. Review the `key_evidence` and `excluded_categories` from both classifiers to understand their reasoning.

Code repository arbitration rules (CRITICAL):
{GITHUB_LINK_RULES_TEXT}

GitHub link conflict resolution:
- If both classifiers return the same link, use it.
- If one returns a link and the other returns null, verify the link appears in the paper's main content
  (not references) with author ownership language before accepting it.
- If both return different links, check which one has stronger evidence of being THIS paper's code:
  * Prioritize links from abstract, introduction, method, or conclusion sections
  * Prioritize links with explicit phrases like "our code", "we release", "available at"
  * Reject links that appear only in references or related work sections
- If both links appear to be from references or other papers, return null.
- When in doubt between two links, return null rather than guessing.

Return exactly one JSON object:
{{
  "title": "final title",
  "categories": ["category1", "category2"],
  "reasoning": "final concise reasoning",
  "confidence": 0,
  "agreement": "agree | partial | disagree",
  "preferred_classifier": "classifier_a | classifier_b | hybrid",
  "decision_basis": ["basis 1", "basis 2", "basis 3"],
  "github_link": "full code repository URL (GitHub/GitLab/Gitee/Bitbucket etc.) or null",
  "github_link_source": "classifier_a | classifier_b | verified_from_paper | null"
}}

Constraints:
- `confidence` must be an integer from 0 to 100.
- `agreement` must be one of `agree`, `partial`, or `disagree`.
- `preferred_classifier` must be one of `classifier_a`, `classifier_b`, or `hybrid`.
- `decision_basis` must contain 2-4 short evidence items.
- `github_link_source` must indicate where the final link came from.
- If you are uncertain about the code link, return null for both github_link and github_link_source.
"""
# ================================================================

URL_PATTERN = re.compile(r"https?://[^\s<>'\"\\\]]+")
CODE_URL_SEGMENT_PATTERN = r"[A-Za-z0-9]+(?:\s*[._-]\s*[A-Za-z0-9]+)*"
CODE_URL_PATTERN = re.compile(
    r"(?i)(?:(?:https?://)\s*)?(?:www\.)?"
    r"(?:github\s*\.\s*com|gitlab\s*\.\s*com|bitbucket\s*\.\s*org|gitee\s*\.\s*com|codeload\s*\.\s*github\s*\.\s*com)"
    rf"(?:\s*/\s*{CODE_URL_SEGMENT_PATTERN}){{2,8}}(?:\s*(?:\.git|\.zip))?"
)
CATEGORY_ALIAS_LOWER = {k.lower(): v for k, v in CATEGORY_ALIASES.items()}
INVALID_PATH_CHARS = r'[\\/*?:"<>|]'
CODE_HOST_KEYWORDS = ("github.com", "gitlab.com", "bitbucket.org", "gitee.com")
DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[^\s\"<>]+)", re.IGNORECASE)
_NEXT_API_CALL_AT = 0.0
HTTP_SESSION = requests.Session()
_FILE_HASH_CACHE: dict[Path, tuple[int, int, str]] = {}
_LIBRARY_BASENAME_BY_DOI: dict[str, str] | None = None
_RESOLVED_LLM_CLIENTS: dict[str, dict[str, Any]] | None = None
_GITHUB_DEFAULT_BRANCH_CACHE: dict[tuple[str, str], str | None] = {}
TEXT_TRANSLATION_TABLE = str.maketrans(
    {
        "\u00ad": "",
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "ft",
        "\ufb06": "st",
    }
)
FRAMEWORK_REPO_PATTERNS = (
    "pytorch/pytorch",
    "tensorflow/tensorflow",
    "google/jax",
    "sciann/sciann",
    "deepxde/deepxde",
    "fenicsproject/",
    "openfoam/",
    "numpy/numpy",
    "scipy/scipy",
)
STRONG_CODE_CONTEXT_PATTERNS = (
    "our code",
    "our implementation",
    "we release",
    "we provide",
    "we open-source",
    "code is available",
    "source code",
    "implementation can be found",
    "the code that reproduces",
    "reproduce the numerical results",
    "dataset link",
    "repository",
    "github",
)
WEAK_CODE_CONTEXT_PATTERNS = (
    "available at",
    "publicly available",
    "supplementary material",
    "implementation is available",
    "code for this paper",
    "this work is available",
)
NEGATIVE_CODE_CONTEXT_PATTERNS = (
    "related work",
    "we compare with",
    "compared with",
    "baseline",
    "benchmark",
    "citation",
    "references",
    "bibliography",
    "implemented by",
    "implementation of",
    "open-source library",
)
PAGE_NOISE_PATTERNS = (
    "journal of",
    "contents lists available",
    "science direct",
    "all rights reserved",
    "corresponding author",
    "e-mail address",
)
ABSTRACT_SKIP_LINE_PATTERNS = (
    "article history",
    "received",
    "accepted",
    "available online",
    "keywords",
)
SECTION_HEADING_ALIASES = {
    "abstract": ("abstract",),
    "keywords": ("keywords",),
    "introduction": ("introduction", "background", "preliminaries"),
    "related_work": ("related work", "literature review"),
    "method": (
        "method",
        "methods",
        "methodology",
        "approach",
        "proposed method",
        "proposed approach",
        "materials and methods",
        "problem formulation",
        "governing equations",
        "framework",
        "algorithm",
        "implementation",
        "numerical method",
    ),
    "results": (
        "results",
        "experimental results",
        "numerical results",
        "experiments",
        "numerical experiments",
        "results and discussion",
    ),
    "conclusion": (
        "conclusion",
        "conclusions",
        "summary",
        "concluding remarks",
        "conclusion and future work",
        "discussion",
    ),
    "acknowledgements": (
        "acknowledgements",
        "acknowledgments",
        "credit authorship contribution statement",
        "author contributions",
    ),
    "references": ("references", "bibliography"),
    "appendix": ("appendix",),
}


class ClassificationFailure(RuntimeError):
    pass


def is_quota_exhausted_error(message: str) -> bool:
    msg = (message or "").lower()
    return (
        ("resource_exhausted" in msg)
        or ("exceeded your current quota" in msg)
        or ("insufficient_quota" in msg)
        or ("rate limit" in msg and "exceeded" in msg)
        or ("429" in msg and ("quota" in msg or "rate limit" in msg))
    )


def is_retryable_api_error(message: str) -> bool:
    msg = (message or "").lower()
    retry_markers = [
        "429",
        "too many requests",
        "rate limit",
        "resource_exhausted",
        "proxyerror",
        "unable to connect to proxy",
        "remote end closed connection",
        "remotedisconnected",
        "connection reset",
        "connection aborted",
        "server disconnected",
        "timeout",
        "timed out",
        "temporarily unavailable",
    ]
    return any(marker in msg for marker in retry_markers)


def is_timeout_error(message: str) -> bool:
    msg = (message or "").lower()
    timeout_markers = [
        "read timed out",
        "connect timed out",
        "timed out",
        "timeout",
    ]
    return any(marker in msg for marker in timeout_markers)


def is_api_key_invalid_error(message: str) -> bool:
    msg = (message or "").lower()
    return (
        ("api_key_invalid" in msg)
        or ("api key not valid" in msg)
        or ("invalid api key" in msg)
        or ("invalid_api_key" in msg)
        or ("unauthorized" in msg and "api" in msg)
        or ("401" in msg and "unauthorized" in msg)
    )


def wait_for_api_slot() -> None:
    global _NEXT_API_CALL_AT
    now = time.monotonic()
    if now < _NEXT_API_CALL_AT:
        wait_seconds = _NEXT_API_CALL_AT - now
        logging.info("限速保护生效，等待 %.1f 秒后再请求 LLM API", wait_seconds)
        time.sleep(wait_seconds)
    _NEXT_API_CALL_AT = time.monotonic() + API_MIN_INTERVAL_SECONDS


def normalize_api_base_url(raw_url: str) -> str:
    base = (raw_url or "").strip().rstrip("/")
    if not base:
        base = "https://api.viviai.cc"
    # Allow both OpenAI-compatible suffixes. If neither is present, append /v1.
    if not (base.endswith("/v1") or base.endswith("/v1beta")):
        base = f"{base}/v1"
    return base


def extract_chat_message_content(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"响应缺少 choices: {data}")
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    # 兼容某些网关把 content 返回为数组片段
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


def init_logging() -> tuple[Path, Path, Path]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_log = LOG_DIR / f"run_{ts}.log"
    result_log = LOG_DIR / f"result_{ts}.jsonl"
    report_txt = HUMAN_REPORT_FILE

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(run_log, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    return run_log, result_log, report_txt


def normalize_model_candidate(raw_value: Any) -> str:
    value = str(raw_value or "").strip()
    if not value:
        return ""

    # Recover valid model ids from strings polluted by mojibake prefixes such
    # as "[次]gemini-..." while keeping ordinary ids unchanged.
    match = re.search(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)+", value)
    if match:
        value = match.group(0)
    return value.strip()


def split_model_candidates(raw_value: Any) -> list[str]:
    if raw_value is None:
        return []
    if isinstance(raw_value, (list, tuple, set)):
        values = [str(item).strip() for item in raw_value]
    else:
        values = [part.strip() for part in str(raw_value).split(",")]

    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = normalize_model_candidate(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)

        # Some OpenAI-compatible gateways reject thinking-specific config on
        # `-thinking` variants. Keep the plain sibling model as a safe fallback.
        if normalized.endswith("-thinking"):
            fallback = normalized[: -len("-thinking")].rstrip("-._ ")
            if fallback and fallback not in seen:
                seen.add(fallback)
                result.append(fallback)
    return result


def normalize_model_candidate(raw_value: Any) -> str:
    value = str(raw_value or "").strip()
    if not value:
        return ""

    value = value.replace("[娆", "[次]")
    has_secondary_prefix = value.startswith("[次]")
    search_text = value[len("[次]"):] if has_secondary_prefix else value

    match = re.search(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)+", search_text)
    if not match:
        return "[次]" if has_secondary_prefix else value.strip()

    bare_model = match.group(0).strip()
    if has_secondary_prefix:
        return f"[次]{bare_model}"
    return bare_model


def expand_model_fallback_chain(model: str) -> list[str]:
    normalized = normalize_model_candidate(model)
    if not normalized:
        return []

    has_secondary_prefix = normalized.startswith("[次]")
    bare_model = normalized[len("[次]"):] if has_secondary_prefix else normalized

    chain: list[str] = []
    if has_secondary_prefix:
        chain.append(f"[次]{bare_model}")
        chain.append(bare_model)
    else:
        chain.append(bare_model)

    if bare_model.endswith("-thinking"):
        plain_model = bare_model[: -len("-thinking")].rstrip("-._ ")
        if plain_model:
            chain.append(plain_model)

    result: list[str] = []
    seen: set[str] = set()
    for candidate in chain:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        result.append(candidate)
    return result


def split_model_candidates(raw_value: Any) -> list[str]:
    if raw_value is None:
        return []
    if isinstance(raw_value, (list, tuple, set)):
        values = [str(item).strip() for item in raw_value]
    else:
        values = [part.strip() for part in str(raw_value).split(",")]

    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        for candidate in expand_model_fallback_chain(value):
            if candidate in seen:
                continue
            seen.add(candidate)
            result.append(candidate)
    return result


def get_resolved_llm_clients() -> dict[str, dict[str, Any]]:
    global _RESOLVED_LLM_CLIENTS
    if _RESOLVED_LLM_CLIENTS is not None:
        return _RESOLVED_LLM_CLIENTS

    shared_base_url = normalize_api_base_url(
        API_BASE_URL.strip()
        or os.getenv("VIVIAI_API_BASE_URL", "").strip()
        or os.getenv("OPENAI_BASE_URL", "").strip()
    )
    shared_api_key = (
        API_KEY.strip()
        or os.getenv("VIVIAI_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )

    resolved: dict[str, dict[str, Any]] = {}
    for client_name, raw_config in LLM_CLIENTS.items():
        env_base_url = os.getenv(str(raw_config.get("env_base_url") or ""), "").strip()
        env_api_key = os.getenv(str(raw_config.get("env_api_key") or ""), "").strip()
        env_models = os.getenv(str(raw_config.get("env_models") or ""), "").strip()

        base_url = normalize_api_base_url(
            str(raw_config.get("api_base_url") or "").strip() or env_base_url or shared_base_url
        )
        api_key = str(raw_config.get("api_key") or "").strip() or env_api_key or shared_api_key

        default_models = (
            DEFAULT_ARBITER_MODELS if client_name == "arbiter" else DEFAULT_CLASSIFIER_MODELS
        )
        models = split_model_candidates(env_models) or split_model_candidates(
            raw_config.get("models")
        ) or split_model_candidates(default_models)

        if not api_key:
            raise SystemExit(
                f"Client {client_name} is missing api_key. Fill it in LLM_CLIENTS or env vars."
            )
        if not models:
            raise SystemExit(
                f"Client {client_name} is missing models. Fill it in LLM_CLIENTS or env vars."
            )

        resolved[client_name] = {
            "name": client_name,
            "api_base_url": base_url,
            "api_key": api_key,
            "models": models,
        }

    _RESOLVED_LLM_CLIENTS = resolved
    return resolved


def clean_filename(name: str, fallback: str = "untitled", max_len: int = 160) -> str:
    cleaned = re.sub(INVALID_PATH_CHARS, "", (name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(".")
    if not cleaned:
        cleaned = fallback
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


def fs_path(path: Path | str) -> str:
    raw = os.path.abspath(os.fspath(path))
    if os.name != "nt":
        return raw
    if raw.startswith("\\\\?\\"):
        return raw
    if raw.startswith("\\\\"):
        return "\\\\?\\UNC\\" + raw[2:]
    if len(raw) >= 240:
        return "\\\\?\\" + raw
    return raw


def path_exists(path: Path | str) -> bool:
    return os.path.exists(fs_path(path))


def path_is_file(path: Path | str) -> bool:
    return os.path.isfile(fs_path(path))


def file_stat(path: Path | str) -> os.stat_result:
    return os.stat(fs_path(path))


def unlink_file(path: Path | str) -> None:
    os.unlink(fs_path(path))


def ensure_unique_path(path: Path) -> Path:
    if not path_exists(path):
        return path
    stem = path.stem
    suffix = path.suffix
    idx = 1
    while True:
        candidate = path.with_name(f"{stem}_{idx}{suffix}")
        if not path_exists(candidate):
            return candidate
        idx += 1


def output_basename_fits(
    parent_dir: Path,
    basename: str,
    suffixes: list[str] | None = None,
    nested_dir: bool = False,
) -> bool:
    checks = suffixes or [".pdf"]
    if nested_dir:
        for suffix in checks:
            target = parent_dir / basename / f"{basename}{suffix}"
            if len(str(target)) > MAX_OUTPUT_PATH_LENGTH:
                return False
        return len(str(parent_dir / basename)) <= MAX_OUTPUT_PATH_LENGTH

    for suffix in checks:
        target = parent_dir / f"{basename}{suffix}"
        if len(str(target)) > MAX_OUTPUT_PATH_LENGTH:
            return False
    return True


def trim_basename_to_path_budget(
    parent_dir: Path,
    basename: str,
    suffixes: list[str] | None = None,
    nested_dir: bool = False,
) -> str:
    candidate = clean_filename(basename, fallback="untitled", max_len=160)
    while len(candidate) > MIN_OUTPUT_BASENAME_LENGTH and not output_basename_fits(
        parent_dir,
        candidate,
        suffixes=suffixes,
        nested_dir=nested_dir,
    ):
        candidate = candidate[:-1].rstrip(" ._-")
    return candidate or clean_filename("untitled", fallback="untitled", max_len=MIN_OUTPUT_BASENAME_LENGTH)



def ensure_unique_basename(
    parent_dir: Path,
    basename: str,
    suffixes: list[str] | None = None,
    nested_dir: bool = False,
) -> str:
    base_candidate = trim_basename_to_path_budget(
        parent_dir,
        basename,
        suffixes=suffixes,
        nested_dir=nested_dir,
    )
    candidate = base_candidate
    idx = 1
    while (
        (parent_dir / candidate).exists()
        or (parent_dir / f"{candidate}.pdf").exists()
        or not output_basename_fits(
            parent_dir,
            candidate,
            suffixes=suffixes,
            nested_dir=nested_dir,
        )
    ):
        suffix = f"_{idx}"
        trimmed = base_candidate
        while len(trimmed) > MIN_OUTPUT_BASENAME_LENGTH and not output_basename_fits(
            parent_dir,
            f"{trimmed}{suffix}",
            suffixes=suffixes,
            nested_dir=nested_dir,
        ):
            trimmed = trimmed[:-1].rstrip(" ._-")
        candidate = f"{trimmed}{suffix}"
        idx += 1
    return candidate


def compute_file_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(fs_path(file_path), "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_file_sha256_cached(file_path: Path) -> str:
    try:
        stat = file_stat(file_path)
    except OSError:
        return compute_file_sha256(file_path)

    key = (int(stat.st_size), int(stat.st_mtime_ns))
    cached = _FILE_HASH_CACHE.get(file_path)
    if cached and cached[0] == key[0] and cached[1] == key[1]:
        return cached[2]

    digest = compute_file_sha256(file_path)
    _FILE_HASH_CACHE[file_path] = (key[0], key[1], digest)
    return digest


def clean_doi(raw: str) -> str | None:
    value = (raw or '').strip()
    if not value:
        return None
    value = re.sub(r'^https?://(?:dx\.)?doi\.org/', '', value, flags=re.IGNORECASE)
    value = value.strip().strip('.,;:)]}>')
    value = value.lstrip('([<{')
    value = value.replace('\n', '').replace(' ', '')
    value = value.rstrip('.')
    return value.lower() or None


def extract_doi_from_pdf_head(pdf_path: Path, pages_to_scan: int = DOI_PAGES_TO_SCAN) -> str | None:
    try:
        doc = fitz.open(fs_path(pdf_path))
    except Exception:
        return None

    parts: list[str] = []
    try:
        page_count = min(pages_to_scan, doc.page_count)
        for index in range(page_count):
            try:
                parts.append(doc.load_page(index).get_text('text'))
            except Exception:
                continue
    finally:
        doc.close()

    match = DOI_RE.search('\n'.join(parts))
    if not match:
        return None
    return clean_doi(match.group(1))


def build_library_basename_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not path_exists(TOTAL_LIBRARY_DIR):
        logging.warning('Total library directory not found: %s', TOTAL_LIBRARY_DIR)
        return mapping

    pdf_files = sorted(path for path in TOTAL_LIBRARY_DIR.rglob('*.pdf') if path_is_file(path))
    logging.info('Building total-library DOI basename map: %s PDFs', len(pdf_files))
    for index, pdf_path in enumerate(pdf_files, start=1):
        doi = extract_doi_from_pdf_head(pdf_path)
        if not doi:
            continue
        mapping.setdefault(doi, clean_filename(pdf_path.stem, fallback=pdf_path.stem))
        if index % 50 == 0 or index == len(pdf_files):
            logging.info('Total-library DOI basename map progress: %s/%s', index, len(pdf_files))
    logging.info('Total-library DOI basename map ready: %s unique DOIs', len(mapping))
    return mapping


def get_library_basename_by_doi() -> dict[str, str]:
    global _LIBRARY_BASENAME_BY_DOI
    if _LIBRARY_BASENAME_BY_DOI is None:
        _LIBRARY_BASENAME_BY_DOI = build_library_basename_map()
    return _LIBRARY_BASENAME_BY_DOI


def resolve_canonical_basename(pdf_path: Path) -> tuple[str, str | None]:
    fallback = clean_filename(pdf_path.stem, fallback=pdf_path.stem)
    doi = extract_doi_from_pdf_head(pdf_path)
    if not doi:
        return fallback, None
    basename = get_library_basename_by_doi().get(doi, fallback)
    return basename, doi


def normalize_pdf_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = value.translate(TEXT_TRANSLATION_TABLE)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"(?<=\w)-\n(?=\w)", "", value)
    return value


def compact_spaced_letters(text: str) -> str:
    parts = text.split()
    if parts and all(len(part) == 1 and part.isalpha() for part in parts):
        return "".join(parts)
    return text


def normalize_heading_candidate(line: str) -> str:
    value = normalize_pdf_text(line).strip().lower()
    value = re.sub(r"\s+", " ", value)
    value = compact_spaced_letters(value)
    value = re.sub(r"^(?:section\s+)?(?:[ivxlcdm]+|\d+(?:\.\d+)*|[a-z])[\)\].:-]?\s+", "", value)
    value = value.strip(" .:-")
    return value


def heading_matches_alias(normalized_line: str, alias: str) -> bool:
    alias_value = normalize_heading_candidate(alias)
    if not alias_value:
        return False
    if normalized_line == alias_value:
        return True
    if normalized_line.startswith(alias_value + " "):
        return len(normalized_line.split()) <= len(alias_value.split()) + 4
    return False


def classify_heading_line(line: str) -> str | None:
    normalized = normalize_heading_candidate(line)
    if not normalized:
        return None
    if "http" in normalized or "doi.org" in normalized:
        return None
    if len(normalized) > 120 or len(normalized.split()) > 12:
        return None
    for key, aliases in SECTION_HEADING_ALIASES.items():
        for alias in aliases:
            if heading_matches_alias(normalized, alias):
                return key
    return None


def is_page_noise_line(line: str) -> bool:
    normalized = normalize_heading_candidate(line)
    if not normalized:
        return True
    if normalized.isdigit():
        return True
    if any(pattern in normalized for pattern in PAGE_NOISE_PATTERNS):
        return True
    if normalized.startswith(("fig.", "figure", "table")):
        return True
    if normalized.endswith(" all rights reserved"):
        return True
    return False


def looks_like_body_line(line: str) -> bool:
    stripped = normalize_pdf_text(line).strip()
    if not stripped:
        return False
    if is_page_noise_line(stripped):
        return False
    alpha_count = sum(1 for char in stripped if char.isalpha())
    word_count = len(stripped.split())
    return alpha_count >= 24 and word_count >= 6


def find_duplicate_pdf_in_tree(
    search_root: Path, source_pdf: Path, source_pdf_hash: str | None = None
) -> Path | None:
    if not path_exists(search_root):
        return None

    source_size = file_stat(source_pdf).st_size
    source_hash = source_pdf_hash or compute_file_sha256_cached(source_pdf)

    for existing_pdf in search_root.rglob("*.pdf"):
        try:
            if not path_is_file(existing_pdf):
                continue
            if file_stat(existing_pdf).st_size != source_size:
                continue
        except OSError:
            continue

        try:
            existing_hash = compute_file_sha256_cached(existing_pdf)
            if existing_hash == source_hash:
                return existing_pdf
        except OSError:
            continue
    return None


def extract_text_from_pdf(pdf_path: Path) -> str:
    text_chunks: list[str] = []
    with fitz.open(fs_path(pdf_path)) as doc:
        for page in doc:
            blocks = page.get_text("blocks")
            page_width = float(page.rect.width or 0.0)
            page_blocks: list[dict[str, Any]] = []

            for block in blocks:
                if len(block) < 5:
                    continue
                x0, y0, x1, y1, raw_text = block[:5]
                block_type = int(block[6]) if len(block) > 6 and block[6] is not None else 0
                if block_type != 0:
                    continue
                block_text = str(raw_text or "").strip()
                if not block_text:
                    continue

                width = max(0.0, float(x1) - float(x0))
                center_x = (float(x0) + float(x1)) / 2.0
                is_full_width = bool(page_width) and (
                    width >= page_width * 0.65
                    or (float(x0) <= page_width * 0.08 and float(x1) >= page_width * 0.92)
                )
                page_blocks.append(
                    {
                        "x0": float(x0),
                        "y0": float(y0),
                        "center_x": center_x,
                        "text": block_text,
                        "is_full_width": is_full_width,
                    }
                )

            if not page_blocks:
                fallback_text = page.get_text("text").strip()
                if fallback_text:
                    text_chunks.append(fallback_text)
                continue

            narrow_blocks = [block for block in page_blocks if not block["is_full_width"]]
            has_left_column = any(
                block["center_x"] < page_width * 0.5 for block in narrow_blocks
            )
            has_right_column = any(
                block["center_x"] >= page_width * 0.5 for block in narrow_blocks
            )
            is_two_column = bool(page_width) and has_left_column and has_right_column

            if not is_two_column:
                ordered_blocks = sorted(page_blocks, key=lambda block: (block["y0"], block["x0"]))
            else:
                first_narrow_y = min((block["y0"] for block in narrow_blocks), default=0.0)
                top_full_width_blocks = sorted(
                    [
                        block
                        for block in page_blocks
                        if block["is_full_width"] and block["y0"] <= first_narrow_y + 24.0
                    ],
                    key=lambda block: (block["y0"], block["x0"]),
                )
                left_column_blocks = sorted(
                    [
                        block
                        for block in page_blocks
                        if not block["is_full_width"] and block["center_x"] < page_width * 0.5
                    ],
                    key=lambda block: (block["y0"], block["x0"]),
                )
                right_column_blocks = sorted(
                    [
                        block
                        for block in page_blocks
                        if not block["is_full_width"] and block["center_x"] >= page_width * 0.5
                    ],
                    key=lambda block: (block["y0"], block["x0"]),
                )
                remaining_full_width_blocks = sorted(
                    [
                        block
                        for block in page_blocks
                        if block["is_full_width"] and block["y0"] > first_narrow_y + 24.0
                    ],
                    key=lambda block: (block["y0"], block["x0"]),
                )
                ordered_blocks = (
                    top_full_width_blocks
                    + left_column_blocks
                    + right_column_blocks
                    + remaining_full_width_blocks
                )

            text_chunks.extend(block["text"] for block in ordered_blocks)
    return normalize_pdf_text("\n".join(text_chunks)).strip()


def trim_url(url: str) -> str:
    url = url.strip()
    while url and url[-1] in ".,;:!?)\"]}'":
        url = url[:-1]
    return url


def normalize_extracted_url(url: str) -> str:
    value = re.sub(r"\s+", "", (url or "").strip())
    if value.lower().startswith("www."):
        value = f"https://{value}"
    if value and not value.lower().startswith(("http://", "https://")):
        value = f"https://{value}"
    value = trim_url(value)
    parsed = urlparse(value)
    if parsed.scheme == "http" and any(key in parsed.netloc.lower() for key in CODE_HOST_KEYWORDS):
        value = f"https://{parsed.netloc}{parsed.path}"
        if parsed.query:
            value = f"{value}?{parsed.query}"
        if parsed.fragment:
            value = f"{value}#{parsed.fragment}"
    return value


def extract_urls(text: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in URL_PATTERN.findall(text):
        url = normalize_extracted_url(raw)
        if not url:
            continue
        if url not in seen:
            seen.add(url)
            ordered.append(url)

    for raw in CODE_URL_PATTERN.findall(text):
        url = normalize_extracted_url(raw)
        if not url:
            continue
        if url not in seen:
            seen.add(url)
            ordered.append(url)
    return ordered


def extract_url_occurrences(text: str) -> list[dict[str, Any]]:
    occurrences: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    for pattern_name, pattern in (("url", URL_PATTERN), ("code_url", CODE_URL_PATTERN)):
        for match in pattern.finditer(text):
            url = normalize_extracted_url(match.group(0))
            if not url:
                continue
            dedupe_key = (match.start(), match.end(), url)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            occurrences.append(
                {
                    "url": url,
                    "start": match.start(),
                    "end": match.end(),
                    "pattern": pattern_name,
                }
            )
    occurrences.sort(key=lambda item: (item["start"], item["end"]))
    return occurrences


def find_heading_line_entries(lines: list[str]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        key = classify_heading_line(line)
        if key:
            entries.append({"index": index, "key": key, "raw": line.strip()})
    return entries


def infer_section_key_for_line(
    heading_entries: list[dict[str, Any]],
    line_index: int,
) -> str | None:
    current_key = None
    for entry in heading_entries:
        if entry["index"] > line_index:
            break
        current_key = entry["key"]
    return current_key


def is_code_repo_candidate(url: str) -> bool:
    lower = url.lower()
    return (
        any(key in lower for key in CODE_HOST_KEYWORDS)
        or lower.endswith(".zip")
        or "codeload.github.com" in lower
        or "/archive/" in lower
    )


def build_code_link_merge_key(url: str) -> str:
    normalized_repo = normalize_github_repo_url(url)
    if normalized_repo:
        return normalized_repo.lower()
    return trim_url(url).rstrip("/").lower()


def build_code_link_evidence_from_text(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    heading_entries = find_heading_line_entries(lines)
    reference_start = next(
        (entry["index"] for entry in heading_entries if entry["key"] == "references"),
        None,
    )
    evidence_by_key: dict[str, dict[str, Any]] = {}

    for occurrence in extract_url_occurrences(text):
        url = normalize_github_repo_url(occurrence["url"]) or occurrence["url"]
        lower = url.lower()
        if not is_code_repo_candidate(url):
            continue
        if any(pattern in lower for pattern in FRAMEWORK_REPO_PATTERNS):
            continue

        line_index = text.count("\n", 0, occurrence["start"])
        section_key = infer_section_key_for_line(heading_entries, line_index)
        context_lines = lines[max(0, line_index - 3): min(len(lines), line_index + 4)]
        context = collapse_text("\n".join(context_lines), 700)
        context_lower = context.lower()
        signals: list[str] = []
        score = 0

        if section_key in {"abstract", "introduction", "method", "results", "conclusion"}:
            score += 3
            signals.append(f"section:{section_key}")
        elif section_key in {"references", "acknowledgements", "appendix"}:
            score -= 4
            signals.append(f"section:{section_key}")

        if line_index <= max(25, len(lines) // 12):
            score += 2
            signals.append("early_paper")

        if reference_start is not None and line_index >= reference_start:
            score -= 5
            signals.append("reference_tail")

        if any(pattern in context_lower for pattern in STRONG_CODE_CONTEXT_PATTERNS):
            score += 7
            signals.append("ownership_language")
        elif any(pattern in context_lower for pattern in WEAK_CODE_CONTEXT_PATTERNS):
            score += 3
            signals.append("availability_language")

        if "dataset link" in context_lower:
            score += 4
            signals.append("dataset_link_label")

        if any(pattern in context_lower for pattern in NEGATIVE_CODE_CONTEXT_PATTERNS):
            score -= 4
            signals.append("negative_context")

        if lower.endswith(".zip") or "codeload.github.com" in lower or "/archive/" in lower:
            score += 1
            signals.append("archive_link")

        if (
            reference_start is not None
            and line_index >= reference_start
            and "ownership_language" not in signals
            and "dataset_link_label" not in signals
        ):
            continue
        if score < -1:
            continue

        merge_key = build_code_link_merge_key(url)
        item = {
            "url": url,
            "score": score,
            "source": "text",
            "section": section_key or "unknown",
            "line_index": line_index,
            "signals": signals,
            "context": context,
        }
        existing = evidence_by_key.get(merge_key)
        if existing is None or item["score"] > existing["score"]:
            evidence_by_key[merge_key] = item

    return sorted(
        evidence_by_key.values(),
        key=lambda item: (-item["score"], item["line_index"], item["url"]),
    )


def build_code_link_evidence_from_pdf(pdf_path: Path) -> list[dict[str, Any]]:
    evidence_by_key: dict[str, dict[str, Any]] = {}
    with fitz.open(fs_path(pdf_path)) as doc:
        total_pages = max(len(doc), 1)
        reference_threshold = max(int(total_pages * 0.8), total_pages - 2)

        for page_num, page in enumerate(doc):
            page_text = normalize_pdf_text(page.get_text("text"))
            page_lower = page_text.lower()
            for item in page.get_links():
                uri = normalize_extracted_url(str(item.get("uri") or ""))
                if not uri:
                    continue
                uri = normalize_github_repo_url(uri) or uri

                lower = uri.lower()
                if not is_code_repo_candidate(uri):
                    continue
                if any(pattern in lower for pattern in FRAMEWORK_REPO_PATTERNS):
                    continue

                signals = [f"annotation_page:{page_num + 1}"]
                score = 1
                if page_num < reference_threshold:
                    score += 2
                    signals.append("annotation_non_reference_page")
                else:
                    score -= 2
                    signals.append("annotation_late_page")

                if any(pattern in page_lower for pattern in STRONG_CODE_CONTEXT_PATTERNS):
                    score += 3
                    signals.append("page_mentions_code")
                elif any(pattern in page_lower for pattern in WEAK_CODE_CONTEXT_PATTERNS):
                    score += 1
                    signals.append("page_mentions_availability")

                if "dataset link" in page_lower:
                    score += 3
                    signals.append("page_dataset_link")

                merge_key = build_code_link_merge_key(uri)
                item_data = {
                    "url": uri,
                    "score": score,
                    "source": "pdf_annotation",
                    "section": "unknown",
                    "line_index": page_num,
                    "signals": signals,
                    "context": collapse_text(page_text[:1200], 600),
                }
                existing = evidence_by_key.get(merge_key)
                if existing is None or item_data["score"] > existing["score"]:
                    evidence_by_key[merge_key] = item_data

    return sorted(
        evidence_by_key.values(),
        key=lambda item: (-item["score"], item["line_index"], item["url"]),
    )


def merge_code_link_evidence(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for group in groups:
        for item in group:
            merge_key = build_code_link_merge_key(str(item.get("url") or ""))
            if not merge_key:
                continue
            current = merged.get(merge_key)
            if current is None:
                merged[merge_key] = {
                    "url": item["url"],
                    "score": int(item.get("score") or 0),
                    "sources": [str(item.get("source") or "unknown")],
                    "section": str(item.get("section") or "unknown"),
                    "line_index": int(item.get("line_index") or 0),
                    "signals": list(dict.fromkeys(item.get("signals") or [])),
                    "context": str(item.get("context") or ""),
                }
                continue

            current["sources"] = list(
                dict.fromkeys(current["sources"] + [str(item.get("source") or "unknown")])
            )
            current["signals"] = list(
                dict.fromkeys(current["signals"] + list(item.get("signals") or []))
            )
            if item.get("score", -999) > current["score"]:
                current["url"] = item["url"]
                current["score"] = int(item.get("score") or 0)
                current["section"] = str(item.get("section") or "unknown")
                current["line_index"] = int(item.get("line_index") or 0)
                current["context"] = str(item.get("context") or "")
            elif item.get("source") not in current["sources"]:
                current["score"] += 1

    return sorted(
        merged.values(),
        key=lambda item: (-item["score"], item["line_index"], item["url"]),
    )


def extract_repo_like_links(text: str) -> list[str]:
    return [item["url"] for item in build_code_link_evidence_from_text(text)]


def extract_repo_like_links_from_pdf(pdf_path: Path) -> list[str]:
    return [item["url"] for item in build_code_link_evidence_from_pdf(pdf_path)]


def extract_code_link_evidence(text: str, pdf_path: Path) -> list[dict[str, Any]]:
    return merge_code_link_evidence(
        build_code_link_evidence_from_text(text),
        build_code_link_evidence_from_pdf(pdf_path),
    )


def normalize_github_repo_url(url: str | None) -> str | None:
    if not url:
        return None
    url = trim_url(url)
    parsed = urlparse(url)
    if "github.com" not in parsed.netloc.lower():
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        return None
    owner = parts[0]
    repo = parts[1].rstrip(".,;:!?)[]{}")
    repo = re.sub(r"\.(?:[A-Z][A-Za-z]{1,12})$", "", repo)
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo:
        return None
    return f"https://github.com/{owner}/{repo}"


def get_code_link_host(url: str | None) -> str | None:
    if not url:
        return None
    parsed = urlparse(str(url).strip())
    host = parsed.netloc.lower().strip()
    if host.startswith("www."):
        host = host[4:]
    if ":" in host:
        host = host.split(":", 1)[0]
    return host or None


def is_supported_code_download_link(code_link: str | None) -> bool:
    if not code_link:
        return False
    lower = code_link.lower()
    if lower.endswith(".zip") or "codeload.github.com" in lower or "/archive/" in lower:
        return True
    return normalize_github_repo_url(code_link) is not None


def build_manual_code_followup_tag(code_link: str | None) -> str:
    host = get_code_link_host(code_link) or "unknown_host"
    return f"manual_code_download_required[{host}]"


def parse_json_object(raw_text: str) -> dict[str, Any]:
    raw_text = (raw_text or "").strip()
    if not raw_text:
        raise ValueError("模型返回为空")

    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, char in enumerate(raw_text):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(raw_text[idx:])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    raise ValueError("无法从模型返回中解析 JSON 对象")


def to_int_or_none(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:  # noqa: BLE001
        return None


def get_first_int(mapping: Any, keys: list[str]) -> int | None:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        num = to_int_or_none(mapping.get(key))
        if num is not None:
            return num
    return None


def pick_first_header(headers: Any, keys: list[str]) -> str | None:
    for key in keys:
        try:
            value = headers.get(key)
        except Exception:  # noqa: BLE001
            value = None
        if value:
            return str(value)
    return None


def build_llm_observability(
    response_data: dict[str, Any],
    response_obj: requests.Response,
    api_endpoint: str,
    requested_model: str,
    attempt: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    usage = response_data.get("usage")
    usage_prompt = get_first_int(usage, ["prompt_tokens", "input_tokens"])
    usage_completion = get_first_int(usage, ["completion_tokens", "output_tokens"])
    usage_total = get_first_int(usage, ["total_tokens"])
    if usage_total is None and usage_prompt is not None and usage_completion is not None:
        usage_total = usage_prompt + usage_completion

    completion_details = None
    if isinstance(usage, dict):
        completion_details = usage.get("completion_tokens_details") or usage.get(
            "output_tokens_details"
        )
    usage_reasoning = get_first_int(completion_details, ["reasoning_tokens"])

    prompt_details = None
    if isinstance(usage, dict):
        prompt_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    usage_cached = get_first_int(prompt_details, ["cached_tokens"])

    response_model = response_data.get("model")
    if not response_model and isinstance(response_data.get("meta"), dict):
        response_model = response_data["meta"].get("model")

    api_request_id = pick_first_header(
        response_obj.headers,
        [
            "x-request-id",
            "request-id",
            "x-amzn-requestid",
            "cf-ray",
            "traceparent",
        ],
    )

    return {
        "api_endpoint": api_endpoint,
        "api_http_status": response_obj.status_code,
        "api_attempt": attempt,
        "api_elapsed_seconds": round(elapsed_seconds, 3),
        "requested_model": requested_model,
        "response_model": str(response_model) if response_model else None,
        "response_model_matches_requested": (
            str(response_model).strip() == requested_model if response_model else None
        ),
        "api_request_id": api_request_id,
        "api_response_id": (
            str(response_data.get("id")) if response_data.get("id") is not None else None
        ),
        "api_response_created": response_data.get("created"),
        "usage_prompt_tokens": usage_prompt,
        "usage_completion_tokens": usage_completion,
        "usage_total_tokens": usage_total,
        "usage_reasoning_tokens": usage_reasoning,
        "usage_cached_tokens": usage_cached,
        "llm_usage_raw": usage if isinstance(usage, dict) else None,
    }


def map_one_category(raw_value: Any) -> str | None:
    if raw_value is None:
        return None
    value = str(raw_value).strip().strip('"').strip("'")
    if not value:
        return None
    if value in CATEGORY_FOLDERS:
        return value
    if value in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[value]
    lower_value = value.lower()
    if lower_value in CATEGORY_ALIAS_LOWER:
        return CATEGORY_ALIAS_LOWER[lower_value]
    for category in CATEGORY_FOLDERS:
        if category in value:
            return category
    return None


def normalize_categories(raw_category: Any) -> list[str]:
    raw_items: list[str] = []

    def collect_items(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, (list, tuple, set)):
            for sub in item:
                collect_items(sub)
            return
        raw_items.append(str(item))

    collect_items(raw_category)

    categories: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        parts = re.split(r"[,\n;|/、，；]+", raw)
        if not parts:
            parts = [raw]
        for part in parts:
            mapped = map_one_category(part)
            if mapped and mapped not in seen:
                seen.add(mapped)
                categories.append(mapped)
    return categories


def normalize_category(raw_category: Any) -> str | None:
    categories = normalize_categories(raw_category)
    return categories[0] if categories else None


def normalize_code_link(model_link: Any, fallback_links: list[str]) -> str | None:
    candidates: list[str] = []
    if isinstance(model_link, str):
        candidates.append(model_link)
    elif isinstance(model_link, list):
        candidates.extend([str(x) for x in model_link if x])

    candidates.extend(fallback_links)
    valid_urls: list[str] = []
    for raw in candidates:
        value = trim_url(str(raw).strip())
        if not value:
            continue
        if value.lower() in {"null", "none", "n/a", "na"}:
            continue
        if not (value.startswith("http://") or value.startswith("https://")):
            continue
        valid_urls.append(value)

        lower = value.lower()
        if lower.endswith('.zip') or 'codeload.github.com' in lower or '/archive/' in lower:
            return value

        github_repo = normalize_github_repo_url(value)
        if github_repo:
            return value
    if valid_urls:
        return valid_urls[0]
    return None


def pick_best_code_link(
    model_link: Any,
    fallback_links: list[str],
    code_evidence: list[dict[str, Any]] | None = None,
) -> str | None:
    evidence_items = list(code_evidence or [])
    ordered_fallbacks = list(fallback_links)
    ordered_fallbacks.extend(
        item.get("url")
        for item in evidence_items
        if item.get("url")
    )
    ordered_fallbacks = [link for link in ordered_fallbacks if link]
    resolved = normalize_code_link(model_link, ordered_fallbacks)
    if not evidence_items:
        return resolved

    score_map = {
        build_code_link_merge_key(str(item.get("url") or "")): int(item.get("score") or 0)
        for item in evidence_items
        if item.get("url")
    }
    top_item = next((item for item in evidence_items if item.get("url")), None)
    if not top_item:
        return resolved

    top_link = str(top_item.get("url") or "")
    top_key = build_code_link_merge_key(top_link)
    top_score = int(top_item.get("score") or 0)
    if not resolved:
        return top_link if top_score >= 2 else None

    resolved_key = build_code_link_merge_key(resolved)
    if resolved_key == top_key:
        return resolved

    resolved_score = score_map.get(resolved_key, -999)
    if top_score >= 6 and resolved_score < max(4, top_score - 3):
        return top_link
    return resolved


def extract_categories_from_response(response_json: dict[str, Any]) -> list[str]:
    raw_candidates: list[Any] = []
    if "categories" in response_json:
        raw_candidates.append(response_json.get("categories"))
    if "category" in response_json:
        raw_candidates.append(response_json.get("category"))
    return normalize_categories(raw_candidates)


def build_llm_input(text: str) -> tuple[str, bool]:
    # 按用户要求优先全文输入，不做降载截断。
    if FORCE_FULL_TEXT_INPUT:
        return text, False

    if len(text) <= MAX_TEXT_CHARS_FOR_LLM:
        return text, False

    half = MAX_TEXT_CHARS_FOR_LLM // 2
    trimmed = (
        text[:half]
        + "\n\n[...论文原文过长，中间部分被截断，仅用于降低超时风险...]\n\n"
        + text[-half:]
    )
    return trimmed, True


def collapse_text(text: str, max_chars: int) -> str:
    collapsed = re.sub(r"\s+", " ", (text or "").strip())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[:max_chars].rstrip()


def coerce_text_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        items = [str(item).strip() for item in value]
    else:
        items = [part.strip() for part in re.split(r"[\n;|]+", str(value))]

    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def normalize_confidence(value: Any) -> int | None:
    try:
        score = int(value)
    except Exception:  # noqa: BLE001
        return None
    return max(0, min(100, score))


def guess_title_from_text(text: str, fallback: str) -> str:
    for raw_line in text.splitlines()[:40]:
        line = collapse_text(raw_line, 240)
        if not line:
            continue
        if DOI_RE.search(line):
            continue
        lower = line.lower()
        if lower.startswith(("abstract", "keywords", "references")):
            continue
        if len(line) < 12:
            continue
        return line
    return fallback


def normalize_requested_section_keys(headings: list[str]) -> tuple[set[str], list[str]]:
    target_keys: set[str] = set()
    normalized_terms: list[str] = []
    for heading in headings:
        normalized = normalize_heading_candidate(heading)
        if not normalized:
            continue
        normalized_terms.append(normalized)
        for key, aliases in SECTION_HEADING_ALIASES.items():
            if any(heading_matches_alias(normalized, alias) for alias in aliases):
                target_keys.add(key)
    return target_keys, normalized_terms


def collect_section_excerpt_after_heading(
    lines: list[str],
    heading_index: int,
    section_key: str,
    max_chars: int,
) -> str:
    collected: list[str] = []
    body_started = False
    body_chars = 0

    scan_end = min(len(lines), heading_index + SECTION_SCAN_LINE_LIMIT)
    for index in range(heading_index + 1, scan_end):
        raw_line = normalize_pdf_text(lines[index]).strip()
        normalized_line = normalize_heading_candidate(raw_line)
        line_key = classify_heading_line(raw_line)
        if not raw_line:
            if body_started and collected and collected[-1] != "":
                collected.append("")
            continue

        if section_key == "abstract" and any(
            pattern in normalized_line for pattern in ABSTRACT_SKIP_LINE_PATTERNS
        ):
            continue
        if is_page_noise_line(raw_line):
            continue

        if not body_started:
            if line_key == "keywords" and section_key == "abstract":
                continue
            if line_key and line_key != section_key and not looks_like_body_line(raw_line):
                continue
            if not looks_like_body_line(raw_line):
                continue
            body_started = True
        else:
            if line_key and line_key != section_key:
                if section_key == "abstract" or body_chars >= max(180, max_chars // 6):
                    break
            if line_key in {"acknowledgements", "references", "appendix"} and body_chars >= 80:
                break

        collected.append(raw_line)
        body_chars += len(raw_line) + 1
        if body_chars >= max_chars * 2:
            break

    return collapse_text("\n".join(collected), max_chars)


def extract_section_excerpt_by_fallback(
    lines: list[str],
    normalized_terms: list[str],
    max_chars: int,
) -> str:
    if not normalized_terms:
        return ""

    if "abstract" in normalized_terms:
        intro_index = next(
            (index for index, line in enumerate(lines) if classify_heading_line(line) == "introduction"),
            len(lines),
        )
        excerpt_lines: list[str] = []
        total_chars = 0
        for raw_line in lines[:intro_index]:
            line = normalize_pdf_text(raw_line).strip()
            normalized = normalize_heading_candidate(line)
            if (
                not line
                or is_page_noise_line(line)
                or any(pattern in normalized for pattern in ABSTRACT_SKIP_LINE_PATTERNS)
            ):
                continue
            if not looks_like_body_line(line):
                continue
            excerpt_lines.append(line)
            total_chars += len(line) + 1
            if total_chars >= max_chars * 2:
                break
        return collapse_text("\n".join(excerpt_lines), max_chars)

    if any(term in {"conclusion", "conclusions", "summary", "discussion"} for term in normalized_terms):
        trailing_lines = lines[max(0, len(lines) - 180):]
        for index, raw_line in enumerate(trailing_lines):
            normalized = normalize_heading_candidate(raw_line)
            if normalized.startswith(("in summary", "to conclude", "we conclude")):
                window = trailing_lines[index:index + 16]
                return collapse_text(
                    "\n".join(
                        normalize_pdf_text(line).strip()
                        for line in window
                        if normalize_pdf_text(line).strip()
                    ),
                    max_chars,
                )

    for index, raw_line in enumerate(lines):
        normalized = normalize_heading_candidate(raw_line)
        if any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in normalized_terms):
            window = lines[max(0, index - 2): min(len(lines), index + 12)]
            return collapse_text(
                "\n".join(
                    normalize_pdf_text(line).strip()
                    for line in window
                    if normalize_pdf_text(line).strip()
                ),
                max_chars,
            )

    return ""


def extract_section_excerpt(text: str, headings: list[str], max_chars: int) -> str:
    normalized_text = normalize_pdf_text(text)
    if not normalized_text.strip():
        return ""

    lines = normalized_text.splitlines()
    heading_entries = find_heading_line_entries(lines)
    target_keys, normalized_terms = normalize_requested_section_keys(headings)

    excerpt = ""
    for entry in heading_entries:
        if entry["key"] not in target_keys:
            continue
        excerpt = collect_section_excerpt_after_heading(
            lines,
            entry["index"],
            entry["key"],
            max_chars,
        )
        if excerpt:
            break

    if len(excerpt) < max(160, max_chars // 8):
        fallback_excerpt = extract_section_excerpt_by_fallback(
            lines,
            normalized_terms,
            max_chars,
        )
        if len(fallback_excerpt) > len(excerpt):
            excerpt = fallback_excerpt

    return excerpt


def compact_code_link_evidence(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact_items: list[dict[str, Any]] = []
    for item in items[:8]:
        compact_items.append(
            {
                "url": item.get("url"),
                "score": item.get("score"),
                "sources": item.get("sources") or [item.get("source")],
                "section": item.get("section"),
                "signals": item.get("signals"),
                "context": collapse_text(str(item.get("context") or ""), 320),
            }
        )
    return compact_items


def build_classification_packet(
    pdf_path: Path,
    canonical_basename: str,
    doi: str | None,
    full_text: str,
    llm_text: str,
    candidate_code_links: list[str],
    candidate_code_evidence: list[dict[str, Any]],
    was_trimmed: bool,
) -> dict[str, Any]:
    return {
        "source_pdf_name": pdf_path.name,
        "canonical_basename": canonical_basename,
        "title_guess": guess_title_from_text(full_text, canonical_basename),
        "doi": doi,
        "text_was_trimmed": was_trimmed,
        "text_char_count": len(full_text),
        "full_text_for_classification": llm_text,
        "candidate_code_links": candidate_code_links[:20],
        "candidate_code_link_evidence": compact_code_link_evidence(candidate_code_evidence),
        "abstract_excerpt": extract_section_excerpt(full_text, ["abstract"], 2400),
        "introduction_excerpt": extract_section_excerpt(
            full_text,
            ["introduction", "background"],
            2600,
        ),
        "method_excerpt": extract_section_excerpt(
            full_text,
            ["method", "methods", "methodology", "approach", "proposed method"],
            3200,
        ),
        "conclusion_excerpt": extract_section_excerpt(
            full_text,
            ["conclusion", "conclusions", "discussion", "summary"],
            2400,
        ),
        "head_excerpt": collapse_text(llm_text[:9000], 9000),
        "tail_excerpt": collapse_text(llm_text[-5000:], 5000) if len(llm_text) > 5000 else "",
    }


def summarize_classification_packet(packet: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_pdf_name": packet.get("source_pdf_name"),
        "canonical_basename": packet.get("canonical_basename"),
        "title_guess": packet.get("title_guess"),
        "doi": packet.get("doi"),
        "text_was_trimmed": packet.get("text_was_trimmed"),
        "text_char_count": packet.get("text_char_count"),
        "full_text_input_chars": len(str(packet.get("full_text_for_classification") or "")),
        "candidate_code_link_count": len(packet.get("candidate_code_links") or []),
        "candidate_code_evidence_count": len(packet.get("candidate_code_link_evidence") or []),
        "candidate_code_top_score": max(
            [int(item.get("score") or 0) for item in packet.get("candidate_code_link_evidence") or []],
            default=0,
        ),
        "abstract_chars": len(str(packet.get("abstract_excerpt") or "")),
        "introduction_chars": len(str(packet.get("introduction_excerpt") or "")),
        "method_chars": len(str(packet.get("method_excerpt") or "")),
        "conclusion_chars": len(str(packet.get("conclusion_excerpt") or "")),
        "head_excerpt_chars": len(str(packet.get("head_excerpt") or "")),
        "tail_excerpt_chars": len(str(packet.get("tail_excerpt") or "")),
    }


def normalize_classifier_output(
    payload: dict[str, Any],
    stage_name: str,
    fallback_links: list[str],
    observability: dict[str, Any],
) -> dict[str, Any]:
    categories = extract_categories_from_response(payload)
    if not categories:
        raise ValueError(f"{stage_name} returned no valid categories")

    return {
        "stage": stage_name,
        "title": clean_filename(
            str(payload.get("title") or ""), fallback="untitled", max_len=160
        ),
        "categories": categories,
        "reasoning": collapse_text(str(payload.get("reasoning") or ""), 600),
        "confidence": normalize_confidence(payload.get("confidence")),
        "key_evidence": coerce_text_list(payload.get("key_evidence"))[:4],
        "excluded_categories": coerce_text_list(payload.get("excluded_categories"))[:4],
        "github_link": normalize_code_link(payload.get("github_link"), fallback_links),
        "client_name": observability.get("client_name"),
        "requested_model": observability.get("requested_model"),
        "response_model": observability.get("response_model"),
        "api_elapsed_seconds": observability.get("api_elapsed_seconds"),
        "api_request_id": observability.get("api_request_id"),
    }


def clone_classifier_result(
    source: dict[str, Any],
    stage_name: str,
    error_text: str = "",
) -> dict[str, Any]:
    cloned = dict(source)
    cloned["stage"] = stage_name
    cloned["client_name"] = stage_name
    cloned["requested_model"] = None
    cloned["response_model"] = None
    cloned["api_elapsed_seconds"] = None
    cloned["api_request_id"] = None
    if error_text:
        cloned["fallback_error"] = collapse_text(error_text, 500)
    return cloned


def normalize_arbiter_output(
    payload: dict[str, Any],
    fallback_links: list[str],
    observability: dict[str, Any],
) -> dict[str, Any]:
    categories = extract_categories_from_response(payload)
    category_validation_error = ""
    if not categories:
        category_validation_error = "arbiter returned no valid categories"

    agreement = str(payload.get("agreement") or "partial").strip().lower()
    if agreement not in {"agree", "partial", "disagree"}:
        agreement = "partial"

    preferred_classifier = str(payload.get("preferred_classifier") or "hybrid").strip().lower()
    if preferred_classifier not in {"classifier_a", "classifier_b", "hybrid"}:
        preferred_classifier = "hybrid"

    return {
        "title": clean_filename(
            str(payload.get("title") or ""), fallback="untitled", max_len=160
        ),
        "categories": categories,
        "reasoning": collapse_text(str(payload.get("reasoning") or ""), 700),
        "confidence": normalize_confidence(payload.get("confidence")),
        "agreement": agreement,
        "preferred_classifier": preferred_classifier,
        "decision_basis": coerce_text_list(payload.get("decision_basis"))[:4],
        "github_link": normalize_code_link(payload.get("github_link"), fallback_links),
        "category_validation_error": category_validation_error,
        "client_name": observability.get("client_name"),
        "requested_model": observability.get("requested_model"),
        "response_model": observability.get("response_model"),
        "api_elapsed_seconds": observability.get("api_elapsed_seconds"),
        "api_request_id": observability.get("api_request_id"),
    }


def sanitize_prompt_block_text(text: Any) -> str:
    value = str(text or "").strip()
    if not value:
        return "(empty)"
    return value.replace("</", "< /")


def format_prompt_block(tag: str, content: Any) -> str:
    return f"<{tag}>\n{sanitize_prompt_block_text(content)}\n</{tag}>"


def build_classifier_user_content(packet: dict[str, Any]) -> str:
    metadata = dict(packet)
    full_text = metadata.pop("full_text_for_classification", "")
    code_evidence = metadata.get("candidate_code_link_evidence") or []
    sections = [
        "Classify the paper using the information below.",
        "Use <full_text> as the primary evidence. Treat the excerpt fields only as navigation aids.",
        format_prompt_block(
            "metadata",
            json.dumps(metadata, ensure_ascii=False, indent=2),
        ),
    ]
    if code_evidence:
        sections.append(
            format_prompt_block(
                "candidate_code_link_evidence",
                json.dumps(code_evidence, ensure_ascii=False, indent=2),
            )
        )
    sections.append(format_prompt_block("full_text", full_text))
    return "\n\n".join(
        sections
    )


def build_arbiter_user_content(
    packet: dict[str, Any],
    classifier_a: dict[str, Any],
    classifier_b: dict[str, Any],
) -> str:
    compact_packet = dict(packet)
    full_text = compact_packet.pop("full_text_for_classification", "")

    review_sections: list[str] = []
    for key in [
        "abstract_excerpt",
        "conclusion_excerpt",
        "introduction_excerpt",
        "method_excerpt",
        "head_excerpt",
        "tail_excerpt",
    ]:
        value = compact_packet.get(key)
        if value:
            review_sections.append(format_prompt_block(key, value))

    if compact_packet.get("candidate_code_link_evidence"):
        review_sections.append(
            format_prompt_block(
                "candidate_code_link_evidence",
                json.dumps(compact_packet.get("candidate_code_link_evidence"), ensure_ascii=False, indent=2),
            )
        )

    if not review_sections and full_text:
        review_sections.append(format_prompt_block("full_text_excerpt", collapse_text(full_text, 20000)))

    return "\n\n".join(
        [
            "Review the structured evidence packet and the two classifier outputs, then return the final arbitration JSON.",
            format_prompt_block(
                "metadata",
                json.dumps(compact_packet, ensure_ascii=False, indent=2),
            ),
            format_prompt_block(
                "classifier_a",
                json.dumps(classifier_a, ensure_ascii=False, indent=2),
            ),
            format_prompt_block(
                "classifier_b",
                json.dumps(classifier_b, ensure_ascii=False, indent=2),
            ),
            "\n\n".join(review_sections),
        ]
    )


def call_llm_client(
    client_name: str,
    client_config: dict[str, Any],
    system_prompt: str,
    user_content: str,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    errors: list[str] = []
    quota_exhausted = False
    api_key_invalid = False
    endpoint = f"{client_config['api_base_url']}/chat/completions"
    headers = {
        "Authorization": f"Bearer {client_config['api_key']}",
        "Content-Type": "application/json",
    }

    for model in client_config["models"]:
        for attempt in range(1, API_MAX_RETRIES_PER_MODEL + 1):
            wait_for_api_slot()
            try:
                request_payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                    "temperature": 0,
                }
                request_started = time.monotonic()
                response = HTTP_SESSION.post(
                    endpoint,
                    headers=headers,
                    json=request_payload,
                    timeout=LLM_REQUEST_TIMEOUT_SECONDS,
                )
                elapsed_seconds = time.monotonic() - request_started

                if response.status_code >= 400:
                    try:
                        err_body = response.json()
                    except Exception:  # noqa: BLE001
                        err_body = response.text
                    raise RuntimeError(f"HTTP {response.status_code}: {err_body}")

                data = response.json()
                raw_text = extract_chat_message_content(data)
                payload = parse_json_object(raw_text)
                llm_observability = build_llm_observability(
                    response_data=data,
                    response_obj=response,
                    api_endpoint=endpoint,
                    requested_model=model,
                    attempt=attempt,
                    elapsed_seconds=elapsed_seconds,
                )
                llm_observability["client_name"] = client_name
                logging.info(
                    (
                        "LLM??: client=%s requested_model=%s response_model=%s "
                        "model_match=%s attempt=%s elapsed=%.2fs "
                        "usage(prompt/completion/total/reasoning)=%s/%s/%s/%s request_id=%s"
                    ),
                    client_name,
                    llm_observability.get("requested_model"),
                    llm_observability.get("response_model"),
                    llm_observability.get("response_model_matches_requested"),
                    llm_observability.get("api_attempt"),
                    llm_observability.get("api_elapsed_seconds"),
                    llm_observability.get("usage_prompt_tokens"),
                    llm_observability.get("usage_completion_tokens"),
                    llm_observability.get("usage_total_tokens"),
                    llm_observability.get("usage_reasoning_tokens"),
                    llm_observability.get("api_request_id"),
                )
                if llm_observability.get("response_model_matches_requested") is False:
                    logging.warning(
                        "????????client=%s requested_model=%s, response_model=%s",
                        client_name,
                        llm_observability.get("requested_model"),
                        llm_observability.get("response_model"),
                    )
                return payload, model, llm_observability
            except Exception as exc:  # noqa: BLE001
                err_text = str(exc)
                errors.append(f"client={client_name} model={model} attempt={attempt}: {err_text}")
                logging.warning(
                    "LLM????: client=%s model=%s attempt=%s error=%s",
                    client_name,
                    model,
                    attempt,
                    err_text,
                )

                if is_quota_exhausted_error(err_text):
                    quota_exhausted = True
                    break
                if is_api_key_invalid_error(err_text):
                    api_key_invalid = True
                    break

                if attempt < API_MAX_RETRIES_PER_MODEL and is_retryable_api_error(err_text):
                    wait_seconds = API_RETRY_WAIT_SECONDS * attempt
                    logging.info(
                        "LLM?????: client=%s model=%s attempt=%s wait=%ss",
                        client_name,
                        model,
                        attempt,
                        wait_seconds,
                    )
                    time.sleep(wait_seconds)
                    continue
                break

        if quota_exhausted or api_key_invalid:
            break

    if api_key_invalid:
        raise RuntimeError(f"{client_name}: LLM API Key ???API_KEY_INVALID?")
    if quota_exhausted:
        raise RuntimeError(f"{client_name}: LLM API ??????????429/RESOURCE_EXHAUSTED?")
    if errors:
        raise RuntimeError("LLM ????: " + " | ".join(errors[-8:]))
    raise RuntimeError(f"LLM ?????{client_name} ??????")


def run_multi_llm_classification(
    packet: dict[str, Any],
    llm_clients: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    packet_links = coerce_text_list(packet.get("candidate_code_links"))
    classifier_user_content = build_classifier_user_content(packet)
    classifier_a: dict[str, Any] | None = None
    classifier_b: dict[str, Any] | None = None
    classifier_a_error = ""
    classifier_b_error = ""

    try:
        a_payload, _, a_observability = call_llm_client(
            "classifier_a",
            llm_clients["classifier_a"],
            CLASSIFIER_PROMPT,
            classifier_user_content,
        )
        classifier_a = normalize_classifier_output(
            a_payload,
            "classifier_a",
            packet_links,
            a_observability,
        )
    except Exception as exc:  # noqa: BLE001
        classifier_a_error = collapse_text(str(exc), 500)
        logging.warning("classifier_a failed: %s", classifier_a_error)

    try:
        b_payload, _, b_observability = call_llm_client(
            "classifier_b",
            llm_clients["classifier_b"],
            CLASSIFIER_PROMPT,
            classifier_user_content,
        )
        classifier_b = normalize_classifier_output(
            b_payload,
            "classifier_b",
            packet_links,
            b_observability,
        )
    except Exception as exc:  # noqa: BLE001
        classifier_b_error = collapse_text(str(exc), 500)
        logging.warning("classifier_b failed: %s", classifier_b_error)

    if classifier_a is None and classifier_b is None:
        combined_errors = " | ".join(
            err for err in [classifier_a_error, classifier_b_error] if err
        )
        raise RuntimeError(f"Both classifiers failed: {combined_errors}")
    if classifier_a is None and classifier_b is not None:
        logging.warning(
            "classifier_a unavailable; falling back to classifier_b categories=%s",
            classifier_b.get("categories"),
        )
        classifier_a = clone_classifier_result(
            classifier_b,
            "classifier_a_fallback",
            classifier_a_error,
        )
    if classifier_b is None and classifier_a is not None:
        logging.warning(
            "classifier_b unavailable; falling back to classifier_a categories=%s",
            classifier_a.get("categories"),
        )
        classifier_b = clone_classifier_result(
            classifier_a,
            "classifier_b_fallback",
            classifier_b_error,
        )

    fallback_links = packet_links + [
        link
        for link in [classifier_a.get("github_link"), classifier_b.get("github_link")]
        if link
    ]
    try:
        arbiter_payload, _, arbiter_observability = call_llm_client(
            "arbiter",
            llm_clients["arbiter"],
            ARBITER_PROMPT,
            build_arbiter_user_content(packet, classifier_a, classifier_b),
        )
        final_result = normalize_arbiter_output(
            arbiter_payload,
            fallback_links,
            arbiter_observability,
        )
    except Exception as exc:  # noqa: BLE001
        arbiter_error = collapse_text(str(exc), 500)
        logging.warning(
            "Arbiter failed; falling back to classifier_a categories=%s error=%s",
            classifier_a.get("categories"),
            arbiter_error,
        )
        final_result = {
            "title": classifier_a.get("title") or classifier_b.get("title") or "untitled",
            "categories": list(classifier_a.get("categories") or classifier_b.get("categories") or []),
            "reasoning": classifier_a.get("reasoning") or classifier_b.get("reasoning") or "",
            "confidence": classifier_a.get("confidence") or classifier_b.get("confidence"),
            "agreement": "partial",
            "preferred_classifier": "classifier_a",
            "decision_basis": [
                "arbiter request failed; final decision falls back to classifier_a",
                arbiter_error,
            ],
            "github_link": normalize_code_link(
                classifier_a.get("github_link") or classifier_b.get("github_link"),
                fallback_links,
            ),
            "category_validation_error": f"arbiter_failed: {arbiter_error}",
            "client_name": "arbiter_fallback",
            "requested_model": None,
            "response_model": None,
            "api_elapsed_seconds": None,
            "api_request_id": None,
        }

    return {
        "classifier_a": classifier_a,
        "classifier_b": classifier_b,
        "arbiter": final_result,
    }

def github_repo_parts(repo_url: str) -> tuple[str, str] | None:
    normalized = normalize_github_repo_url(repo_url)
    if not normalized:
        return None
    parsed = urlparse(normalized)
    parts = [p for p in parsed.path.split('/') if p]
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


def validate_code_archive(zip_path: Path) -> tuple[bool, str]:
    """
    Validate that a downloaded zip file actually contains code files.
    Returns (is_valid, message).
    """
    if not path_exists(zip_path):
        return False, "file does not exist"

    zip_size = file_stat(zip_path).st_size
    if zip_size < 100:  # Too small to be a real code archive
        return False, f"file too small ({zip_size} bytes)"

    # Check if it's a valid zip file
    try:
        with zipfile.ZipFile(fs_path(zip_path), 'r') as zf:
            file_list = zf.namelist()

            if not file_list:
                return False, "empty archive"

            # Count code files by extension
            code_extensions = {
                '.py', '.ipynb', '.m', '.mat',  # Python, MATLAB
                '.cpp', '.c', '.h', '.hpp', '.cc', '.cxx',  # C/C++
                '.java', '.scala', '.kt',  # JVM languages
                '.js', '.ts', '.jsx', '.tsx',  # JavaScript/TypeScript
                '.jl',  # Julia
                '.r', '.R',  # R
                '.f', '.f90', '.f95',  # Fortran
                '.cu', '.cuh',  # CUDA
                '.sh', '.bash',  # Shell scripts
                '.yaml', '.yml', '.json', '.toml', '.cfg', '.ini',  # Config files
            }

            code_file_count = 0
            readme_found = False

            for filename in file_list:
                lower_name = filename.lower()

                # Check for code files
                if any(lower_name.endswith(ext) for ext in code_extensions):
                    code_file_count += 1

                # Check for README (good sign it's a real repo)
                if 'readme' in lower_name:
                    readme_found = True

            # Heuristic: should have at least 1 code file
            if code_file_count == 0:
                return False, f"no code files found (total files: {len(file_list)})"

            # If we have code files and optionally a README, it's likely valid
            if readme_found:
                return True, f"valid archive: {code_file_count} code files, README found"
            else:
                return True, f"valid archive: {code_file_count} code files"

    except zipfile.BadZipFile:
        return False, "corrupted or invalid zip file"
    except Exception as e:
        return False, f"validation error: {str(e)}"


def download_to_file(url: str, save_path: Path) -> tuple[bool, str]:
    headers = {
        "User-Agent": "Mozilla/5.0 (paper-batch-bot)",
        "Accept": "application/zip, application/octet-stream, */*",
    }
    github_token = os.getenv("GITHUB_TOKEN", "").strip()
    if github_token and any(host in url.lower() for host in ("github.com", "api.github.com", "codeload.github.com")):
        headers["Authorization"] = f"token {github_token}"
    errors: list[str] = []

    for attempt in range(1, DOWNLOAD_MAX_RETRIES + 1):
        tmp_path = save_path.with_suffix(save_path.suffix + ".part")
        try:
            response = HTTP_SESSION.get(
                url,
                stream=True,
                timeout=DOWNLOAD_REQUEST_TIMEOUT_SECONDS,
                headers=headers,
                allow_redirects=True,
            )
            if response.status_code != 200:
                errors.append(f"attempt {attempt}: HTTP {response.status_code}")
                response.close()
            else:
                content_type = (response.headers.get("Content-Type") or "").lower()
                content_disp = (response.headers.get("Content-Disposition") or "").lower()
                looks_like_zip = (
                    "zip" in content_type
                    or "octet-stream" in content_type
                    or ".zip" in content_disp
                    or url.lower().endswith('.zip')
                    or 'codeload.github.com' in url.lower()
                )
                if not looks_like_zip:
                    errors.append(f"attempt {attempt}: unexpected content-type={content_type or 'unknown'}")
                    response.close()
                else:
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(fs_path(tmp_path), "wb") as f:
                        for chunk in response.iter_content(chunk_size=1024 * 64):
                            if chunk:
                                f.write(chunk)
                    response.close()
                    if not path_exists(tmp_path) or file_stat(tmp_path).st_size == 0:
                        errors.append(f"attempt {attempt}: empty file")
                    else:
                        if path_exists(save_path):
                            unlink_file(save_path)
                        os.replace(fs_path(tmp_path), fs_path(save_path))
                        return True, f"downloaded: {url}"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"attempt {attempt}: {exc}")
        finally:
            if path_exists(tmp_path):
                try:
                    unlink_file(tmp_path)
                except OSError:
                    pass

        if attempt < DOWNLOAD_MAX_RETRIES:
            time.sleep(DOWNLOAD_RETRY_WAIT_SECONDS * attempt)

    return False, " | ".join(errors) if errors else "download failed"


def resolve_github_default_branch(owner: str, repo: str) -> str | None:
    cache_key = (owner.lower(), repo.lower())
    if cache_key in _GITHUB_DEFAULT_BRANCH_CACHE:
        return _GITHUB_DEFAULT_BRANCH_CACHE[cache_key]

    url = f"https://api.github.com/repos/{owner}/{repo}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "paper-batch-bot"}
    github_token = os.getenv("GITHUB_TOKEN", "").strip()
    if github_token:
        headers["Authorization"] = f"token {github_token}"

    try:
        resp = HTTP_SESSION.get(url, timeout=DOWNLOAD_REQUEST_TIMEOUT_SECONDS, headers=headers)
        if resp.status_code == 200:
            data = resp.json()
            branch = data.get("default_branch")
            resolved = branch if isinstance(branch, str) and branch else None
            _GITHUB_DEFAULT_BRANCH_CACHE[cache_key] = resolved
            return resolved

        if resp.status_code in {403, 429}:
            logging.warning(
                "GitHub default branch lookup rate-limited for %s/%s: HTTP %s remaining=%s reset=%s token_configured=%s",
                owner,
                repo,
                resp.status_code,
                resp.headers.get("X-RateLimit-Remaining") or "?",
                resp.headers.get("X-RateLimit-Reset") or "?",
                bool(github_token),
            )
        else:
            logging.warning(
                "GitHub default branch lookup failed for %s/%s: HTTP %s",
                owner,
                repo,
                resp.status_code,
            )
        _GITHUB_DEFAULT_BRANCH_CACHE[cache_key] = None
        return None
    except Exception as exc:  # noqa: BLE001
        logging.warning(
            "GitHub default branch lookup exception for %s/%s: %s",
            owner,
            repo,
            exc,
        )
        _GITHUB_DEFAULT_BRANCH_CACHE[cache_key] = None
        return None


def extract_github_ref(repo_url: str) -> tuple[str | None, str | None]:
    parsed = urlparse(repo_url)
    parts = [p for p in parsed.path.split('/') if p]
    if len(parts) >= 4 and parts[2] in {'tree', 'blob'}:
        return parts[2], '/'.join(parts[3:])
    if len(parts) >= 5 and parts[2] == 'releases' and parts[3] == 'tag':
        return 'tag', '/'.join(parts[4:])
    return None, None


def build_mirrored_download_candidates(url: str) -> list[str]:
    candidates = [url]
    for prefix in GITHUB_MIRROR_PREFIXES:
        if "{url}" in prefix:
            candidate = prefix.replace("{url}", url)
        else:
            candidate = prefix.rstrip("/") + "/" + url
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def build_github_archive_candidates(code_link: str) -> list[str]:
    repo_parts = github_repo_parts(code_link)
    if not repo_parts:
        return []

    owner, repo = repo_parts
    ref_kind, ref_name = extract_github_ref(code_link)
    candidates: list[str] = []

    if ref_kind == 'tag' and ref_name:
        candidates.extend(
            [
                f"https://github.com/{owner}/{repo}/archive/refs/tags/{ref_name}.zip",
                f"https://codeload.github.com/{owner}/{repo}/zip/refs/tags/{ref_name}",
                f"https://api.github.com/repos/{owner}/{repo}/zipball/{quote(ref_name, safe='')}",
            ]
        )
    elif ref_kind in {'tree', 'blob'} and ref_name:
        branch_name = ref_name.split('/')[0]
        candidates.extend(
            [
                f"https://github.com/{owner}/{repo}/archive/refs/heads/{branch_name}.zip",
                f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{branch_name}",
                f"https://api.github.com/repos/{owner}/{repo}/zipball/{quote(branch_name, safe='')}",
            ]
        )

    default_branch = resolve_github_default_branch(owner, repo)
    if default_branch:
        candidates.extend(
            [
                f"https://github.com/{owner}/{repo}/archive/refs/heads/{default_branch}.zip",
                f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{default_branch}",
            ]
        )

    candidates.extend(
        [
            f"https://api.github.com/repos/{owner}/{repo}/zipball",
            f"https://github.com/{owner}/{repo}/archive/refs/heads/main.zip",
            f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/main",
            f"https://github.com/{owner}/{repo}/archive/refs/heads/master.zip",
            f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/master",
        ]
    )

    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        for mirrored_candidate in build_mirrored_download_candidates(candidate):
            if mirrored_candidate not in seen:
                seen.add(mirrored_candidate)
                deduped.append(mirrored_candidate)
    return deduped


def probe_github_repository_page(code_link: str) -> tuple[bool | None, str]:
    normalized_repo = normalize_github_repo_url(code_link)
    if not normalized_repo:
        return None, "not_a_github_repo"

    headers = {"User-Agent": "Mozilla/5.0 (paper-batch-bot)", "Accept": "text/html, */*"}
    github_token = os.getenv("GITHUB_TOKEN", "").strip()
    if github_token:
        headers["Authorization"] = f"token {github_token}"

    try:
        response = HTTP_SESSION.get(
            normalized_repo,
            timeout=min(DOWNLOAD_REQUEST_TIMEOUT_SECONDS, 15),
            headers=headers,
            allow_redirects=True,
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"probe_exception: {exc}"

    if response.status_code == 404:
        return False, "repository page returned 404"
    if response.status_code >= 400 and response.status_code not in {403, 429}:
        return False, f"repository page returned HTTP {response.status_code}"
    return True, f"repository page returned HTTP {response.status_code}"


def download_and_validate_archive(url: str, save_path: Path) -> tuple[bool, str]:
    ok, note = download_to_file(url, save_path)
    if not ok:
        return False, note

    is_valid, validation_msg = validate_code_archive(save_path)
    if is_valid:
        return True, f"{note} | {validation_msg}"

    if path_exists(save_path):
        unlink_file(save_path)
    return False, f"downloaded but validation failed: {validation_msg}"


def download_github_repo_via_git_clone(code_link: str, save_path: Path) -> tuple[bool, str]:
    normalized_repo = normalize_github_repo_url(code_link)
    if not normalized_repo:
        return False, "git clone fallback unsupported for non-GitHub links"

    errors: list[str] = []
    repo_candidates = build_mirrored_download_candidates(normalized_repo)
    with tempfile.TemporaryDirectory(prefix="code_clone_", dir=str(save_path.parent)) as tmp_dir:
        temp_root = Path(tmp_dir)
        for repo_url in repo_candidates:
            clone_dir = temp_root / "repo"
            if path_exists(clone_dir):
                shutil.rmtree(clone_dir, ignore_errors=True)

            git_url = repo_url if repo_url.endswith(".git") else f"{repo_url}.git"
            command = [
                "git",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "--filter=blob:none",
                git_url,
                str(clone_dir),
            ]
            env = dict(os.environ)
            env.setdefault("GIT_TERMINAL_PROMPT", "0")

            try:
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=GIT_CLONE_TIMEOUT_SECONDS,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                errors.append(f"{git_url} => git clone timeout after {GIT_CLONE_TIMEOUT_SECONDS}s")
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{git_url} => git clone exception: {exc}")
                continue

            if result.returncode != 0 or not path_exists(clone_dir):
                stderr = collapse_text(result.stderr or result.stdout or "unknown git clone failure", 240)
                errors.append(f"{git_url} => {stderr}")
                continue

            shutil.rmtree(clone_dir / ".git", ignore_errors=True)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(save_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for file_path in clone_dir.rglob("*"):
                    if path_is_file(file_path):
                        archive.write(fs_path(file_path), str(file_path.relative_to(clone_dir)))

            is_valid, validation_msg = validate_code_archive(save_path)
            if is_valid:
                return True, f"git clone fallback: {git_url} | {validation_msg}"

            if path_exists(save_path):
                unlink_file(save_path)
            errors.append(f"{git_url} => {validation_msg}")

    return False, " | ".join(errors) if errors else "git clone fallback failed"


def download_code_archive(code_link: str, save_path: Path) -> tuple[bool, str]:
    """
    Download code archive from a repository link and validate it contains actual code.
    Returns (success, message).
    """
    lower = (code_link or '').lower()

    # Try direct zip download first
    if lower.endswith('.zip') or 'codeload.github.com' in lower or '/archive/' in lower:
        for candidate in build_mirrored_download_candidates(code_link):
            ok, note = download_and_validate_archive(candidate, save_path)
            if ok:
                return True, note
        return False, f"zip link download failed: {note}"

    repo_probe_ok, repo_probe_note = probe_github_repository_page(code_link)
    if repo_probe_ok is False:
        return False, f"repository unavailable: {repo_probe_note}"

    # Try building GitHub archive URLs
    candidates = build_github_archive_candidates(code_link)
    if candidates:
        errors: list[str] = []
        for url in candidates:
            ok, note = download_and_validate_archive(url, save_path)
            if ok:
                return True, note
            errors.append(f"{url} => {note}")

        git_ok, git_note = download_github_repo_via_git_clone(code_link, save_path)
        if git_ok:
            return True, git_note
        errors.append(f"git_clone_fallback => {git_note}")
        return False, "GitHub archive download failed: " + " | ".join(errors)

    return False, "unsupported code link; expected GitHub repo/archive URL or direct zip link"

def move_or_copy_pdf(src: Path, dst: Path, allow_move: bool = True) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if MOVE_PDF and allow_move:
        shutil.move(fs_path(src), fs_path(dst))
    else:
        shutil.copy2(fs_path(src), fs_path(dst))


def prepare_output_dir(path: Path) -> None:
    if path_exists(path):
        shutil.rmtree(fs_path(path))
    path.mkdir(parents=True, exist_ok=True)


def copy_pdf_to_failed(pdf_path: Path) -> Path:
    FAILED_DIR.mkdir(parents=True, exist_ok=True)
    target = ensure_unique_path(FAILED_DIR / pdf_path.name)
    shutil.copy2(fs_path(pdf_path), fs_path(target))
    return target


def find_existing_with_code_placements(
    pdf_path: Path,
    categories: list[str],
    source_pdf_hash: str,
) -> list[dict[str, Any]]:
    placements: list[dict[str, Any]] = []
    for category in categories:
        category_root = BASE_WITH_CODE_DIR / category
        duplicate_pdf = find_duplicate_pdf_in_tree(category_root, pdf_path, source_pdf_hash)
        if not duplicate_pdf:
            return []
        placements.append(
            {
                "category": category,
                "route": str(duplicate_pdf.parent),
                "placement_status": "skipped_duplicate",
                "duplicate_pdf": str(duplicate_pdf),
                "code_status": "skipped_duplicate",
                "code_note": f"Duplicate PDF skipped: {duplicate_pdf}",
            }
        )
    return placements


def place_pdf_without_code(
    pdf_path: Path,
    basename: str,
    category: str,
    source_pdf_hash: str,
    allow_move: bool,
    code_status: str = "no_code_link",
    code_note: str = "",
) -> dict[str, Any]:
    target_dir = BASE_NON_CODE_DIR / category
    target_dir.mkdir(parents=True, exist_ok=True)

    duplicate_pdf = find_duplicate_pdf_in_tree(target_dir, pdf_path, source_pdf_hash)
    if duplicate_pdf:
        duplicate_note = f"Duplicate PDF skipped: {duplicate_pdf}"
        if code_note:
            duplicate_note = f"{code_note} | {duplicate_note}"
        return {
            "category": category,
            "route": str(duplicate_pdf.parent),
            "placement_status": "skipped_duplicate",
            "duplicate_pdf": str(duplicate_pdf),
            "code_status": code_status,
            "code_note": duplicate_note,
        }

    fitted_basename = ensure_unique_basename(
        target_dir,
        basename,
        suffixes=[pdf_path.suffix],
        nested_dir=False,
    )
    pdf_target = target_dir / f"{fitted_basename}{pdf_path.suffix}"
    move_or_copy_pdf(pdf_path, pdf_target, allow_move=allow_move)
    return {
        "category": category,
        "route": str(target_dir),
        "placement_status": "added",
        "duplicate_pdf": None,
        "code_status": code_status,
        "code_note": code_note,
    }


def place_pdf_with_code(
    pdf_path: Path,
    basename: str,
    category: str,
    code_link: str,
    source_pdf_hash: str,
    allow_move: bool,
    code_download_note: str,
    downloaded_code_zip: Path | None,
) -> dict[str, Any]:
    category_root = BASE_WITH_CODE_DIR / category
    category_root.mkdir(parents=True, exist_ok=True)

    duplicate_pdf = find_duplicate_pdf_in_tree(category_root, pdf_path, source_pdf_hash)
    if duplicate_pdf:
        return {
            "category": category,
            "route": str(duplicate_pdf.parent),
            "placement_status": "skipped_duplicate",
            "duplicate_pdf": str(duplicate_pdf),
            "code_status": "skipped_duplicate",
            "code_note": f"Duplicate PDF skipped: {duplicate_pdf}",
        }

    if not downloaded_code_zip or not path_exists(downloaded_code_zip):
        raise ClassificationFailure(
            f"Code archive is required for with-code placement but missing: {code_link} | {code_download_note}"
        )

    paper_basename = ensure_unique_basename(
        category_root,
        basename,
        suffixes=[pdf_path.suffix, ".zip"],
        nested_dir=True,
    )
    paper_dir = category_root / paper_basename
    paper_dir.mkdir(parents=True, exist_ok=True)

    pdf_target = paper_dir / f"{paper_basename}{pdf_path.suffix}"
    move_or_copy_pdf(pdf_path, pdf_target, allow_move=allow_move)

    zip_target = paper_dir / f"{paper_basename}.zip"
    shutil.copy2(fs_path(downloaded_code_zip), fs_path(zip_target))

    return {
        "category": category,
        "route": str(paper_dir),
        "placement_status": "added",
        "duplicate_pdf": None,
        "code_status": "downloaded",
        "code_note": code_download_note,
    }


def append_jsonl(path: Path, data: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")

def init_text_report(report_path: Path, run_log: Path, result_log: Path, total: int) -> None:
    header = [
        "PINN 论文自动分类运行报告\n",
        f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"源目录: {SOURCE_DIR}\n",
        f"失败目录: {FAILED_DIR}\n",
        f"总论文数: {total}\n",
        f"MOVE_PDF: {MOVE_PDF}\n",
        f"FORCE_FULL_TEXT_INPUT: {FORCE_FULL_TEXT_INPUT}\n",
        "多模型流程: classifier_a + classifier_b -> arbiter\n",
        f"LLM节流: 最小间隔={API_MIN_INTERVAL_SECONDS}s, 每模型重试={API_MAX_RETRIES_PER_MODEL}, 重试等待基数={API_RETRY_WAIT_SECONDS}s\n",
        "放置策略: 仅复制，不移动源 PDF；with code 只有 ZIP 真正下载成功才允许落盘；失败论文复制到 failed\n",
        "LLM监测字段: requested_model/response_model/api_elapsed_seconds/api_request_id/usage_tokens\n",
        f"运行日志: {run_log}\n",
        f"结果日志(JSONL): {result_log}\n",
        "-" * 80 + "\n",
    ]
    report_path.write_text("".join(header), encoding="utf-8")


def append_text_report(report_path: Path, idx: int, total: int, record: dict[str, Any]) -> None:
    status = str(record.get("status", "unknown"))
    lines: list[str] = [f"[{idx}/{total}] status={status}\n"]

    if status == "ok":
        lines.extend(
            [
                f"pdf: {record.get('pdf', '')}\n",
                f"title: {record.get('title', '')}\n",
                f"category: {record.get('category', '')}\n",
                f"categories: {record.get('categories', '')}\n",
                f"reasoning: {record.get('reasoning', '')}\n",
                f"final_confidence: {record.get('final_confidence', '')}\n",
                f"final_category_source: {record.get('final_category_source', '')}\n",
                f"arbiter_agreement: {record.get('arbiter_agreement', '')}\n",
                f"preferred_classifier: {record.get('preferred_classifier', '')}\n",
                f"arbiter_category_validation_error: {record.get('arbiter_category_validation_error', '')}\n",
                f"code_link: {record.get('code_link', '')}\n",
                f"code_host: {record.get('code_host', '')}\n",
                f"code_status: {record.get('code_status', '')}\n",
                f"code_note: {record.get('code_note', '')}\n",
                f"manual_code_followup_required: {record.get('manual_code_followup_required', '')}\n",
                f"manual_code_followup_tag: {record.get('manual_code_followup_tag', '')}\n",
                f"route: {record.get('route', '')}\n",
                f"routes: {record.get('routes', '')}\n",
                f"placement_summary: {record.get('placement_summary', '')}\n",
                f"placements: {json.dumps(record.get('placements', []), ensure_ascii=False)}\n",
                f"evidence_packet_summary: {json.dumps(record.get('evidence_packet_summary', {}), ensure_ascii=False)}\n",
                f"llm_pipeline: {json.dumps(record.get('llm_pipeline', {}), ensure_ascii=False)}\n",
                f"trimmed_for_llm: {record.get('trimmed_for_llm', '')}\n",
                f"input_char_cap: {record.get('input_char_cap', '')}\n",
            ]
        )
    else:
        lines.extend(
            [
                f"pdf: {record.get('pdf', '')}\n",
                f"error: {record.get('error', '')}\n",
                f"failed_copy_path: {record.get('failed_copy_path', '')}\n",
                f"failed_copy_error: {record.get('failed_copy_error', '')}\n",
            ]
        )

    lines.append("-" * 80 + "\n")
    with report_path.open("a", encoding="utf-8") as f:
        f.writelines(lines)


def append_text_report_summary(
    report_path: Path,
    ok_count: int,
    fail_count: int,
    failed_copy_count: int,
    run_log: Path,
    result_log: Path,
) -> None:
    summary = [
        "????\n",
        f"????: {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
        f"??: {ok_count}\n",
        f"??: {fail_count}\n",
        f"failed ???: {failed_copy_count}\n",
        f"????: {FAILED_DIR}\n",
        f"????: {run_log}\n",
        f"????(JSONL): {result_log}\n",
    ]
    with report_path.open("a", encoding="utf-8") as f:
        f.writelines(summary)

def append_text_report_note(report_path: Path, note: str) -> None:
    with report_path.open("a", encoding="utf-8") as f:
        f.write(note.rstrip() + "\n")


def ensure_category_dirs() -> None:
    for base in [BASE_NON_CODE_DIR, BASE_WITH_CODE_DIR]:
        base.mkdir(parents=True, exist_ok=True)
        for category in CATEGORY_FOLDERS:
            (base / category).mkdir(parents=True, exist_ok=True)

def process_one_pdf(
    pdf_path: Path,
    llm_clients: dict[str, dict[str, Any]],
    report_path: Path | None = None,
) -> dict[str, Any]:
    def progress(message: str) -> None:
        logging.info(message)
        if report_path is not None:
            append_text_report_note(report_path, message)

    full_text = extract_text_from_pdf(pdf_path)
    if not full_text.strip():
        raise ValueError("PDF text is empty")
    progress(f"Progress: extracted text chars={len(full_text)} file={pdf_path.name}")

    canonical_basename, doi = resolve_canonical_basename(pdf_path)
    text_code_evidence = build_code_link_evidence_from_text(full_text)
    pdf_code_evidence = build_code_link_evidence_from_pdf(pdf_path)
    code_evidence = merge_code_link_evidence(text_code_evidence, pdf_code_evidence)
    links_from_text = [item["url"] for item in text_code_evidence]
    links_from_pdf = [item["url"] for item in pdf_code_evidence]
    candidate_code_links = [item["url"] for item in code_evidence]
    llm_text, was_trimmed = build_llm_input(full_text)
    evidence_packet = build_classification_packet(
        pdf_path=pdf_path,
        canonical_basename=canonical_basename,
        doi=doi,
        full_text=full_text,
        llm_text=llm_text,
        candidate_code_links=candidate_code_links,
        candidate_code_evidence=code_evidence,
        was_trimmed=was_trimmed,
    )
    evidence_packet_summary = summarize_classification_packet(evidence_packet)
    progress(
        "Progress: code links "
        f"text={len(links_from_text)} "
        f"pdf_annotation={len(links_from_pdf)} "
        f"total={len(candidate_code_links)} "
        f"top_score={evidence_packet_summary.get('candidate_code_top_score')}"
    )
    progress(
        "Progress: evidence packet built "
        f"full_text_input={evidence_packet_summary.get('full_text_input_chars')} "
        f"abstract={evidence_packet_summary.get('abstract_chars')} "
        f"method={evidence_packet_summary.get('method_chars')} "
        f"conclusion={evidence_packet_summary.get('conclusion_chars')}"
    )

    classification_result = run_multi_llm_classification(evidence_packet, llm_clients)
    classifier_a = classification_result["classifier_a"]
    classifier_b = classification_result["classifier_b"]
    arbiter = classification_result["arbiter"]

    progress(
        f"Progress: classifier_a categories={classifier_a.get('categories')} confidence={classifier_a.get('confidence')}"
    )
    progress(
        f"Progress: classifier_b categories={classifier_b.get('categories')} confidence={classifier_b.get('confidence')}"
    )
    progress(
        f"Progress: arbiter categories={arbiter.get('categories')} confidence={arbiter.get('confidence')} agreement={arbiter.get('agreement')}"
    )

    categories = list(arbiter.get("categories") or [])
    final_category_source = "arbiter"
    if not categories:
        logging.warning(
            "Arbiter returned no valid categories for %s; falling back to classifier_a categories=%s",
            pdf_path.name,
            classifier_a.get("categories"),
        )
        progress(
            f"Warning: arbiter categories invalid for {pdf_path.name}; falling back to classifier_a categories={classifier_a.get('categories')}"
        )
        categories = list(classifier_a.get("categories") or [])
        final_category_source = "classifier_a_fallback"
    if not categories:
        raise ValueError("Both Arbiter and Classifier A returned no valid categories")

    final_decision = arbiter if final_category_source == "arbiter" else classifier_a

    final_code_link = pick_best_code_link(
        arbiter.get("github_link"),
        links_from_text
        + [
            link
            for link in [classifier_a.get("github_link"), classifier_b.get("github_link")]
            if link
        ],
        code_evidence,
    )
    has_code = bool(final_code_link)
    code_host = get_code_link_host(final_code_link)
    code_download_supported = has_code and is_supported_code_download_link(final_code_link)
    source_pdf_hash = compute_file_sha256_cached(pdf_path)
    allow_move = False
    progress(
        f"Progress: final categories={categories} source={final_category_source} has_code={has_code} allow_move={allow_move}"
    )

    code_download_note = "not_attempted"
    manual_code_followup_tag = ""
    downloaded_code_zip: Path | None = None
    placements: list[dict[str, Any]] = []

    if has_code:
        existing_with_code_placements = find_existing_with_code_placements(
            pdf_path=pdf_path,
            categories=categories,
            source_pdf_hash=source_pdf_hash,
        )
        if existing_with_code_placements:
            placements = existing_with_code_placements
            progress("Progress: all with-code targets already exist; skip code download")
        elif not code_download_supported:
            manual_code_followup_tag = build_manual_code_followup_tag(final_code_link)
            code_download_note = (
                f"{manual_code_followup_tag}: unsupported auto-download platform; "
                f"preserved repository link for manual fetch: {final_code_link}"
            )
            logging.warning(
                "Unsupported repository platform for auto-download file=%s host=%s link=%s",
                pdf_path.name,
                code_host,
                final_code_link,
            )
            progress(f"Warning: {code_download_note}")
            for category in categories:
                placement = place_pdf_without_code(
                    pdf_path=pdf_path,
                    basename=canonical_basename,
                    category=category,
                    source_pdf_hash=source_pdf_hash,
                    allow_move=allow_move,
                    code_status=manual_code_followup_tag,
                    code_note=code_download_note,
                )
                placements.append(placement)
                progress(
                    f"Progress: category[{category}] placement={placement.get('placement_status')} code_status={placement.get('code_status')}"
                )
        else:
            progress(f"Progress: downloading code archive from {final_code_link}")
            cache_dir = LOG_DIR / "_code_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_name = clean_filename(
                f"{canonical_basename}_source_code",
                fallback=canonical_basename,
                max_len=120,
            )
            downloaded_code_zip = ensure_unique_path(cache_dir / f"{cache_name}.zip")
            download_started = time.monotonic()
            code_download_ok, code_download_note = download_code_archive(
                final_code_link or "",
                downloaded_code_zip,
            )
            download_elapsed = time.monotonic() - download_started
            progress(
                f"Progress: code download ok={code_download_ok} elapsed={download_elapsed:.1f}s note={code_download_note}"
            )
            if not code_download_ok:
                raise ClassificationFailure(f"Code archive download failed: {code_download_note}")

            for category in categories:
                placement = place_pdf_with_code(
                    pdf_path=pdf_path,
                    basename=canonical_basename,
                    category=category,
                    code_link=final_code_link or "",
                    source_pdf_hash=source_pdf_hash,
                    allow_move=allow_move,
                    code_download_note=code_download_note,
                    downloaded_code_zip=downloaded_code_zip,
                )
                placements.append(placement)
                progress(
                    f"Progress: category[{category}] placement={placement.get('placement_status')} code_status={placement.get('code_status')}"
                )
    else:
        for category in categories:
            placement = place_pdf_without_code(
                pdf_path=pdf_path,
                basename=canonical_basename,
                category=category,
                source_pdf_hash=source_pdf_hash,
                allow_move=allow_move,
            )
            placements.append(placement)
            progress(
                f"Progress: category[{category}] placement={placement.get('placement_status')} code_status={placement.get('code_status')}"
            )

    placed_count = sum(1 for p in placements if p.get("placement_status") == "added")
    duplicate_count = sum(1 for p in placements if p.get("placement_status") == "skipped_duplicate")
    routes = [str(p.get("route", "")) for p in placements if p.get("route")]
    unique_code_statuses: list[str] = []
    for placement in placements:
        status = str(placement.get("code_status", "")).strip()
        if status and status not in unique_code_statuses:
            unique_code_statuses.append(status)
    combined_code_status = "|".join(unique_code_statuses)
    unique_code_notes: list[str] = []
    for placement in placements:
        note = str(placement.get("code_note", "")).strip()
        if note and note not in unique_code_notes:
            unique_code_notes.append(note)
    combined_code_note = " | ".join(unique_code_notes)

    llm_pipeline = {
        "classifier_a": classifier_a,
        "classifier_b": classifier_b,
        "arbiter": arbiter,
        "final_category_source": final_category_source,
    }

    return {
        "pdf": str(pdf_path),
        "title": canonical_basename,
        "llm_title": final_decision.get("title") or arbiter.get("title") or classifier_a.get("title") or canonical_basename,
        "doi": doi,
        "category": " | ".join(categories),
        "categories": categories,
        "reasoning": final_decision.get("reasoning") or arbiter.get("reasoning") or classifier_a.get("reasoning") or classifier_b.get("reasoning") or "",
        "final_confidence": final_decision.get("confidence"),
        "final_category_source": final_category_source,
        "arbiter_agreement": arbiter.get("agreement"),
        "preferred_classifier": arbiter.get("preferred_classifier"),
        "arbiter_category_validation_error": arbiter.get("category_validation_error") or "",
        "code_link": final_code_link,
        "code_host": code_host or "",
        "code_status": combined_code_status,
        "code_note": combined_code_note,
        "manual_code_followup_required": bool(manual_code_followup_tag),
        "manual_code_followup_tag": manual_code_followup_tag,
        "route": " | ".join(routes),
        "routes": routes,
        "placements": placements,
        "placement_summary": f"categories={len(categories)}, added={placed_count}, duplicate_skipped={duplicate_count}",
        "has_code": has_code,
        "evidence_packet_summary": evidence_packet_summary,
        "llm_pipeline": llm_pipeline,
        "trimmed_for_llm": was_trimmed,
        "input_char_cap": len(llm_text),
        "status": "ok",
    }

def main() -> None:
    run_log, result_log, report_txt = init_logging()
    logging.info("?????")
    logging.info("SOURCE_DIR=%s", SOURCE_DIR)
    logging.info("MOVE_PDF=%s", MOVE_PDF)
    logging.info(
        "LLM????: min_interval=%ss, max_retries_per_model=%s, retry_base_wait=%ss",
        API_MIN_INTERVAL_SECONDS,
        API_MAX_RETRIES_PER_MODEL,
        API_RETRY_WAIT_SECONDS,
    )

    if not path_exists(SOURCE_DIR):
        report_txt.write_text(f"??: ??????: {SOURCE_DIR}\n", encoding="utf-8")
        raise SystemExit(f"???????{SOURCE_DIR}")

    ensure_category_dirs()
    if RESET_FAILED_DIR_ON_START:
        prepare_output_dir(FAILED_DIR)
    else:
        FAILED_DIR.mkdir(parents=True, exist_ok=True)
    logging.info("FAILED_DIR=%s", FAILED_DIR)

    llm_clients = get_resolved_llm_clients()
    for client_name, client in llm_clients.items():
        logging.info(
            "LLM client=%s base_url=%s models=%s",
            client_name,
            client["api_base_url"],
            ", ".join(client["models"]),
        )

    library_basename_map = get_library_basename_by_doi()
    logging.info("Loaded canonical DOI basename map: %s", len(library_basename_map))

    pdf_files = sorted(path for path in SOURCE_DIR.rglob("*.pdf") if path_is_file(path))
    if not pdf_files:
        logging.warning("???? PDF ??")
        report_txt.write_text("???? PDF ???\n", encoding="utf-8")
        return

    total = len(pdf_files)
    init_text_report(report_txt, run_log, result_log, total)
    append_text_report_note(report_txt, f"FAILED_DIR: {FAILED_DIR}")
    for client_name, client in llm_clients.items():
        append_text_report_note(
            report_txt,
            f"LLM client {client_name}: base_url={client['api_base_url']} models={', '.join(client['models'])}",
        )

    ok_count = 0
    fail_count = 0
    failed_copy_count = 0

    for idx, pdf_path in enumerate(pdf_files, start=1):
        logging.info("[%s/%s] ?????%s", idx, total, pdf_path.name)
        append_text_report_note(report_txt, f"[{idx}/{total}] ????: {pdf_path.name}")
        try:
            record = process_one_pdf(
                pdf_path=pdf_path,
                llm_clients=llm_clients,
                report_path=report_txt,
            )
            ok_count += 1
            logging.info(
                "[%s/%s] ???%s -> %s/%s",
                idx,
                total,
                pdf_path.name,
                record["category"],
                record["code_status"],
            )
        except Exception as exc:  # noqa: BLE001
            fail_count += 1
            err_text = str(exc)
            logging.exception("[%s/%s] ???%s", idx, total, pdf_path.name)

            failed_copy_path = ""
            failed_copy_error = ""
            try:
                copied_path = copy_pdf_to_failed(pdf_path)
                failed_copy_path = str(copied_path)
                failed_copy_count += 1
                logging.info("[%s/%s] ???? failed?%s", idx, total, failed_copy_path)
            except Exception as copy_exc:  # noqa: BLE001
                failed_copy_error = str(copy_exc)
                logging.error("[%s/%s] ??? failed ???%s", idx, total, failed_copy_error)

            record = {
                "pdf": str(pdf_path),
                "status": "failed",
                "error": err_text,
                "failed_copy_path": failed_copy_path,
                "failed_copy_error": failed_copy_error,
            }
            if is_quota_exhausted_error(err_text):
                append_jsonl(result_log, record)
                append_text_report(report_txt, idx, total, record)
                append_text_report_note(
                    report_txt,
                    "??? LLM API ??????????429/RESOURCE_EXHAUSTED?????????????",
                )
                logging.error("?????????????????")
                break
            if is_api_key_invalid_error(err_text):
                append_jsonl(result_log, record)
                append_text_report(report_txt, idx, total, record)
                append_text_report_note(
                    report_txt,
                    "??? LLM API Key ???API_KEY_INVALID?????????????",
                )
                logging.error("??? API Key ????????????")
                break

        append_jsonl(result_log, record)
        append_text_report(report_txt, idx, total, record)

    logging.info("????????=%s ??=%s failed???=%s", ok_count, fail_count, failed_copy_count)
    logging.info("?????%s", run_log)
    logging.info("?????%s", result_log)
    logging.info("?????%s", report_txt)
    logging.info("?????%s", FAILED_DIR)
    append_text_report_summary(report_txt, ok_count, fail_count, failed_copy_count, run_log, result_log)


if __name__ == "__main__":
    main()
