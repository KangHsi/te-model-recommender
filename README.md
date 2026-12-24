# te-model-recommender

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](#为什么用它)
[![Tests](https://img.shields.io/badge/tests-101%20passing-brightgreen.svg)](#开发与测试)
[![LLM](https://img.shields.io/badge/LLM-OpenAI--compatible-6f42c1.svg)](#llm-配置)
[![Catalog](https://img.shields.io/badge/catalog-40%20models-informational.svg)](#模型目录与刷新)

**用一句话描述你要做什么，得到应该调用的 TokenEase（TE）模型——以及为什么。**

`te-model-recommender` 是一个命令行工具：它把你的自然语言需求（中文或英文）交给你自己的 LLM，由 LLM 完成意图识别、候选打分排序与推荐理由生成；工具的职责是提供**只含目录事实的候选卡片**，并对 LLM 的输出做**结构校验与防幻觉处理**。不内置模型、不依赖第三方包、不需要额外服务。

```console
$ te-model-recommend recommend "生成一个 9:16 竖屏口播视频，30 秒，带配音" --top-k 3
Prompt: 生成一个9:16竖屏口播视频，30秒，带配音
Intent: output_modality=video task=text2video duration=30s aspect_ratio=9:16 needs_audio summary=...
LLM: gpt-4o-mini @ https://api.openai.com/v1
Catalog: 40 models

1. `bytedance/seedance-2-5` (Seedance 2.5) — 9.20/10 — 支持 30 秒（4–30 秒范围）、9:16 比例与原生音频生成；6 种任务覆盖最全。
2. `bytedance/seedance-2-6` (Seedance 2.6) — 8.60/10 — 支持 30 秒、9:16 与原生音频；支持视频编辑与延长，但时长上限 30 秒。
3. `pixverse/pixverse-v7` (PixVerse V7) — 8.10/10 — 支持 3–60 秒、9:16 与音频选项，时长范围最宽。
```

> [!NOTE]
> 上面的分数与理由来自本地 mock LLM 端点（示例用途），真实结果取决于你配置的 LLM。`catalog list` 不需要 LLM。

## 目录

- [为什么用它](#为什么用它)
- [Quickstart](#quickstart)
- [LLM 配置](#llm-配置)
- [CLI 参考](#cli-参考)
- [JSON 输出](#json-输出)
- [模型目录与刷新](#模型目录与刷新)
- [工作原理](#工作原理)
- [局限性与隐私](#局限性与隐私)
- [FAQ / 排错](#faq--排错)
- [开发与测试](#开发与测试)
- [项目结构](#项目结构)
- [Roadmap 与贡献](#roadmap-与贡献)

## 为什么用它

- **让 LLM 做它擅长的事**。意图识别、候选打分排序、推荐理由都由你配置的 LLM 完成，而不是一套写死的关键词规则或权重公式。换一个更强的模型，推荐质量随之提升。
- **LLM 只看到事实**。每个候选模型被写成一张只含目录事实的卡片（模态、能力开关、上下文长度、`ops` 参数规格、价格摘要）；提示词要求理由只能引用卡片内容。
- **代码兜底防幻觉**。LLM 只返回 `slug + score + reason`；模型名、厂商、输出模态一律由目录快照回填，未知 slug 被丢弃，重复项合并，分数截断到 `0–10`，同分按 slug 稳定排序，结果截断到 `top_k`。
- **覆盖 TE 模型目录的全部模型**。内置快照包含 `te model list` / `te model inspect` 能看到的全部模型——当前 40 个，按输出模态分为 `text 19 / image 4 / video 11 / audio 4 / embedding 2`；每个模态内的**所有**模型都会进入该模态的候选卡片，没有写死的模型清单。
- **任何 OpenAI-compatible 端点都能用**。OpenAI、Azure 兼容网关、本地 vLLM / Ollama 的 OpenAI 接口等，只用 Python 标准库 `urllib` 调用 `POST {base_url}/chat/completions`。
- **零第三方依赖、Python 3.9+**。安装只需要 Python 本身；101 个 `unittest` 用例全部离线运行（本地 mock HTTP 服务器），不需要真实 API key。
- **中英文 prompt 都支持**，并对常见“硬负例”做了明确的提示词引导（见[工作原理](#工作原理)）。
- **可选推理强度**。通过 `--llm-reasoning-effort low|medium|high` 把 `reasoning_effort` 传给支持的模型。

## Quickstart

### 方式一：让 AI Agent 一键安装

把 [AGENT_INSTALL.md](AGENT_INSTALL.md) 里的 prompt 整段复制给 Claude Code / Codex / Cursor / Gemini CLI 等编码 Agent。它会非交互完成：检查 Python ≥ 3.9 → `git clone` → 运行 `install.sh`（创建 `.venv` 并 `pip install -e .`）→ 检查或询问你的 LLM 配置 → 跑一次 `recommend` 验收并汇报用法。

### 方式二：手动 3 步

```sh
# 1. 获取并安装（POSIX sh，幂等、无需 root；也可直接 pip install -e .）
git clone https://github.com/KangHsi/te-model-recommender.git
cd te-model-recommender && sh install.sh

# 2. 配置你自己的 OpenAI-compatible LLM（见下表；也可用 --llm-api-key 等参数）
export RECOMMENDER_LLM_API_KEY="sk-..."
# 可选：export RECOMMENDER_LLM_BASE_URL=https://api.openai.com/v1
# 可选：export RECOMMENDER_LLM_MODEL=gpt-4o-mini

# 3. 运行
.venv/bin/te-model-recommend recommend "生成一个 9:16 竖屏口播视频，30 秒，带配音" --top-k 3
```

### 方式三：免安装直接跑

```sh
git clone https://github.com/KangHsi/te-model-recommender.git
cd te-model-recommender
export RECOMMENDER_LLM_API_KEY="sk-..."   # 或 OPENAI_API_KEY
python3 -m te_model_recommender recommend "写一段 Python 代码，帮我 debug 这个报错"
python3 -m te_model_recommender catalog list --json   # 不需要 LLM，确认 40 个模型
```

### 方式四：curl 管道安装

```sh
curl -fsSL https://raw.githubusercontent.com/KangHsi/te-model-recommender/main/install.sh | sh
```

> [!TIP]
> 远程执行脚本前可以先下载并审阅：`curl -fsSLO https://raw.githubusercontent.com/KangHsi/te-model-recommender/main/install.sh && less install.sh && sh install.sh`。

`install.sh` 的行为与可覆盖的环境变量：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TE_MODEL_RECOMMENDER_DIR` | `~/.local/share/te-model-recommender` | 不在仓库内时克隆到的目录（`curl \| sh` 场景） |
| `TE_MODEL_RECOMMENDER_REPO` | 本仓库 GitHub URL | `git clone` 的来源 |
| `PYTHON` | `python3` | 使用的 Python 解释器（需 ≥ 3.9） |
| `TE_MODEL_RECOMMENDER_SKIP_VENV=1` | 未设置 | 不建 `.venv`、不 pip 安装，仅验证 `python3 -m te_model_recommender` |
| `TE_MODEL_RECOMMENDER_NO_CLONE=1` | 未设置 | 不在仓库内时直接报错，不克隆 |

> [!NOTE]
> 脚本不需要 root，不打印、不询问、不保存任何 API key；可重复执行（已存在的仓库与 `.venv` 会被复用）。在旧版 pip 上 `pip install -e .` 失败时会自动尝试升级 venv 内的 pip 后重试，仍失败则回退到 `python3 -m te_model_recommender` 并给出提示。

### 快速版 LLM 环境变量

| 变量 | 说明 | 默认 |
| --- | --- | --- |
| `RECOMMENDER_LLM_API_KEY`（或 `OPENAI_API_KEY`） | API key，必填；不会打印/落盘 | 无 |
| `RECOMMENDER_LLM_BASE_URL`（或 `OPENAI_BASE_URL`） | OpenAI-compatible 服务地址 | `https://api.openai.com/v1` |
| `RECOMMENDER_LLM_MODEL`（或 `OPENAI_MODEL`） | 模型名 | `gpt-4o-mini` |
| `RECOMMENDER_LLM_TIMEOUT` | 单次请求超时（秒） | `60` |
| `RECOMMENDER_LLM_REASONING_EFFORT`（或 `OPENAI_REASONING_EFFORT`） | 推理强度 `low` / `medium` / `high`（`off` / `none` / 空 = 不发送该字段） | 不发送 |

完整参数（`--llm-*` 覆盖环境变量）见 [LLM 配置](#llm-配置)。

## LLM 配置

命令行参数优先于环境变量；环境变量优先读取 `RECOMMENDER_LLM_*`，未设置时回退到通行的 `OPENAI_*`：

| 命令行参数 | 环境变量（优先级从高到低） | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--llm-model` | `RECOMMENDER_LLM_MODEL` → `OPENAI_MODEL` | `gpt-4o-mini` | 传给 `/chat/completions` 的模型名 |
| `--llm-base-url` | `RECOMMENDER_LLM_BASE_URL` → `OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible 服务的 base URL |
| `--llm-api-key` | `RECOMMENDER_LLM_API_KEY` → `OPENAI_API_KEY` | 无（必填） | 以 `Authorization: Bearer <key>` 发送；不会打印或写入磁盘 |
| `--llm-timeout` | `RECOMMENDER_LLM_TIMEOUT` | `60`（秒） | 单次请求超时 |
| `--llm-reasoning-effort` | `RECOMMENDER_LLM_REASONING_EFFORT` → `OPENAI_REASONING_EFFORT` | 不发送 | 推理强度：`low` / `medium` / `high`（也接受 `off` / `none` / 空字符串表示不发送）。配置后在请求体中带上 `"reasoning_effort": "<level>"`；未配置时请求体完全不含该字段，兼容不支持它的端点。非法值报错并退出码 2 |

要点：

- 请求形如 `POST {base_url}/chat/completions`，只使用 Python 标准库 `urllib.request`，不引入第三方依赖。
- 推理强度示例：`--llm-reasoning-effort high` 或 `export RECOMMENDER_LLM_REASONING_EFFORT=high`；`--json` 输出的 `llm.reasoning_effort` 显示解析后的值（未配置为 `null`），`llm` 中不含任何密钥。
- 缺少 API key 时会给出可操作的错误提示（说明可用 `--llm-api-key` 或环境变量配置），退出码 2。
- HTTP 错误、超时、非 JSON 响应会给出清晰错误（退出码 1）；LLM 返回内容不是合法 JSON 时会重试一次，仍失败再报错。

任意 OpenAI-compatible 服务示例：

```sh
# 本地 vLLM / Ollama 的 OpenAI 兼容接口
python3 -m te_model_recommender recommend "text to speech for a product intro" \
  --llm-base-url http://localhost:8000/v1 --llm-model my-model --llm-api-key sk-local
```

## CLI 参考

顶层：`te-model-recommend`（`pip install -e .` 后）或 `python3 -m te_model_recommender`。

| 命令 | 作用 |
| --- | --- |
| `recommend <prompt…>` | 调用你的 LLM：意图抽取 → 候选排序 → 校验 → 输出推荐与理由 |
| `catalog list` | 列出内置目录快照的全部模型（按输出模态分组），不需要 LLM |
| `catalog refresh` | 用本机 `te` CLI 的只读命令重新生成目录快照，不需要 LLM |

全局选项：`--version`、`--catalog PATH`（指定目录快照 JSON，默认包内 `te_model_recommender/data/catalog.json`；也可用环境变量 `TE_MODEL_RECOMMENDER_CATALOG`）。

### `recommend <prompt> [--top-k N] [--json] [--llm-* 选项]`

- `<prompt>`：一个或多个词（会被空格拼接），中文或英文。
- `--top-k N`：默认 3，范围 1–10（超出会被 clamp 到 1 或 10）。
- `--json`：输出结构化 JSON（见 [JSON 输出](#json-输出)）。
- `--llm-model` / `--llm-base-url` / `--llm-api-key` / `--llm-timeout` / `--llm-reasoning-effort`：见 [LLM 配置](#llm-配置)。

人读输出示例（本地 mock LLM 端点，非真实付费调用）：

```text
Prompt: 生成一个9:16竖屏口播视频，30秒，带配音
Intent: output_modality=video task=text2video duration=30s aspect_ratio=9:16 needs_audio summary=...
LLM: gpt-4o-mini @ https://api.openai.com/v1
Catalog: 40 models

1. `bytedance/seedance-2-5` (Seedance 2.5) — 9.20/10 — 支持 30 秒（4–30 秒范围）、9:16 比例与原生音频生成；6 种任务覆盖最全。
2. `bytedance/seedance-2-6` (Seedance 2.6) — 8.60/10 — 支持 30 秒、9:16 与原生音频；支持视频编辑与延长，但时长上限 30 秒。
3. `pixverse/pixverse-v7` (PixVerse V7) — 8.10/10 — 支持 3–60 秒、9:16 与音频选项，时长范围最宽。
```

有校验告警时（例如 LLM 返回了候选池外的 slug），人读输出会额外打印 `Note: ignored unknown slugs: ...`；配置了推理强度时 `LLM:` 行会显示 `(reasoning_effort=high)`。

### `catalog list [--json]`

按输出模态分组列出全部模型及计数（当前 40 个：`text=19, image=4, video=11, audio=4, embedding=2`）。`--json` 输出：

```json
{
  "catalog_size": 40,
  "generated_at": "2026-12-24T07:03:55+00:00",
  "complete": true,
  "output_modalities": {"audio": 4, "embedding": 2, "image": 4, "text": 19, "video": 11},
  "models": [
    {"slug": "google/veo-3.1", "display_name": "Veo 3.1", "vendor": "google",
     "output_modalities": ["video"], "input_modalities": ["text", "image"],
     "released_at": "2025-10-15", "provider_count": 2}
  ]
}
```

### `catalog refresh [--output PATH] [--te-bin PATH] [--timeout N] [--workers N] [--json]`

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--output PATH` | 包内 `te_model_recommender/data/catalog.json` | 快照输出路径 |
| `--te-bin PATH` | 环境变量 `TE_BIN` → 默认安装路径 → `PATH` | `te` CLI 可执行文件 |
| `--timeout N` | `60` | 单条 `te` 命令超时（秒） |
| `--workers N` | `8` | 并发调用 `te model inspect` 的线程数 |
| `--json` | — | 输出 JSON 摘要 |

用本机 `te` CLI 的免费只读命令重新生成目录快照（只执行下列命令，不修改 TE 配置或登录状态）：

- `te model list -l 100 --json --non-interactive`
- `te model inspect <slug> --json --non-interactive`（逐个、并发、带超时）

写入时先写 `*.tmp` 再原子替换目标文件。字段裁剪规则见 [模型目录与刷新](#模型目录与刷新)。

### 退出码

| 退出码 | 含义 |
| --- | --- |
| `0` | 成功 |
| `1` | LLM 请求失败（HTTP 错误 / 超时 / 非 JSON 响应）、LLM 输出无法得到可用推荐、`te` CLI 执行失败、`catalog refresh` 时 `te model list` 失败 |
| `2` | 用法或配置错误：空 prompt、缺少 LLM API key、`--llm-reasoning-effort` 非法值、缺少子命令 |
| `3` | `catalog refresh` 写出的快照不完整（某个 `te model inspect` 失败；快照仍会写出并在 `failed_inspects` 中标记） |

## JSON 输出

`recommend --json` 输出稳定结构（同分按 slug 排序，字段集合固定）：

```json
{
  "prompt": "生成一个9:16竖屏口播视频，30秒，带配音",
  "intent": {
    "output_modality": "video",
    "task": "text2video",
    "constraints": {
      "duration_seconds": 30,
      "resolution": null,
      "aspect_ratio": "9:16",
      "output_format": null,
      "input_media": [],
      "needs_audio": true,
      "needs_audio_reference": false,
      "long_context": false,
      "long_context_tokens": null,
      "language": null,
      "other": []
    },
    "preferences": {"cost": "balanced", "speed": null, "quality": null, "explicit_models": [], "notes": null},
    "summary": "30s 9:16 talking-head video with voiceover"
  },
  "catalog_size": 40,
  "recommendations": [
    {
      "rank": 1,
      "slug": "bytedance/seedance-2-5",
      "display_name": "Seedance 2.5",
      "vendor": "ByteDance Seed",
      "output_modalities": ["video"],
      "score": 9.2,
      "reason": "支持 30 秒（4–30 秒范围）、9:16 比例与原生音频生成；6 种任务覆盖最全。"
    }
  ],
  "llm": {"model": "gpt-4o-mini", "base_url": "https://api.openai.com/v1", "timeout": 60.0, "reasoning_effort": null, "pipeline": "two-stage"},
  "validation": {"dropped_unknown_slugs": [], "duplicates_merged": 0, "invalid_entries": 0, "missing_scores": 0},
  "notes": []
}
```

| 字段 | 说明 |
| --- | --- |
| `prompt` | 原样回显的 prompt |
| `intent` | LLM 抽取并规范化后的意图：`output_modality`、`task`、`constraints`、`preferences`、`summary`；LLM 额外返回的顶层字段会放进 `intent.extra`（若存在） |
| `catalog_size` | 当前目录快照的模型数（当前 40） |
| `recommendations[]` | `rank`（从 1 连续编号）/ `slug` / `display_name` / `vendor` / `output_modalities` / `score`（0–10，两位小数，降序）/ `reason` |
| `llm` | 非敏感信息：`model`、`base_url`、`timeout`、`reasoning_effort`、`pipeline`；不包含 API key |
| `validation` | 防幻觉校验统计：`dropped_unknown_slugs`、`duplicates_merged`、`invalid_entries`、`missing_scores` |
| `notes` | 自然语言说明，如 `ignored unknown slugs: ...` |

- `display_name` / `vendor` / `output_modalities` 来自目录快照，不采用 LLM 的输出。
- `intent.constraints` 与 `intent.preferences` 的字段是稳定的；`intent.constraints.other` 收纳 LLM 返回的额外约束。

## 模型目录与刷新

内置快照 `te_model_recommender/data/catalog.json` 约 210 KB，包含 40 个模型：`text 19`、`image 4`、`video 11`、`audio 4`、`embedding 2`。

**快照包含的字段**（`catalog refresh` 的白名单裁剪字段）：

- 基础字段：`slug / display_name / vendor{slug,name} / summary / description / input_modalities / output_modalities / released_at / provider_count`
- 文本模型字段（存在才写）：`context_length / max_output_tokens / supports_tool_calling / supports_reasoning / supports_streaming / supported_protocols / recommended_coding_agents`
- `providers[]`：`slug / display_name / is_default / pricing_mode / pricing_detail / badges / context_length / supported_protocols`
- `generation.op_task_types{op}`：`params[]`（`name / type / required / allowed / min / max / min_cnt / max_cnt / default / is_media`，关键参数保留截断的 `comment`）、`output[]`（`name / type / media / required / min_cnt / max_cnt`）与 `constraints`
- `pricing_detail` 体积保护：`rates_usd` 超过 40 个键时只保留最便宜 12 条 + 最贵 4 条并写 `rates_usd_truncated: true` 与 `rates_usd_count`；`server_tool_prices_usd` 超过 20 个键时截断并写 `server_tool_prices_usd_truncated: true`
- 顶层：`schema_version`、`generated_at`、`source`、`total`、`count`、`complete`、`failed_inspects`、`models[]`（按 slug 排序）

**失败处理**（不静默丢模型）：

- 某个 `te model inspect` 失败（非 0 退出 / 超时 / 空输出 / 非 JSON / 裁剪异常）时，快照仍写入来自 `te model list` 的降级记录（`slug / display_name / vendor / summary / input_modalities / output_modalities / released_at / provider_count`，`description: ""`、`providers: []`、`generation: {}`），并标记 `_inspect_failed: true`；
- 顶层 `complete = (failed_inspects 为空) and (total == count)`，`failed_inspects[]` 记录 `{slug, error}`；
- CLI 输出 `WARNING: incomplete snapshot; failed inspects:` 并以退出码 3 结束（快照仍写出，`--json` 摘要照常输出）；
- `te model list` 本身失败时直接报错（退出码 1），不生成/不覆盖快照。

**安全**：错误摘要只保留不含 token/secret/authorization/api_key/password 的行并截断；快照只包含上述白名单字段，不含任何密钥。

> [!TIP]
> 推荐时只读这份快照，不访问网络上的模型目录。TE 目录更新后重新执行 `catalog refresh` 即可；不需要 `te` CLI 也能使用 `catalog list` 和 `recommend`。

## 工作原理

一句话：**目录快照 → 你的 LLM 把 prompt 解析成结构化意图 → 按意图的输出模态取出该模态全部模型的紧凑能力卡片 → 你的 LLM 对候选打分/排序/写理由 → 代码做结构校验与防幻觉处理 → 输出。**

```mermaid
flowchart TD
    A["prompt（中文 / 英文）"] --> B["① 意图抽取 · LLM 调用 1（temperature=0）"]
    B --> C["intent: output_modality / task / constraints / preferences / summary"]
    D[("catalog.json<br/>40 个模型")] --> E["② 候选准备：该 output_modality 的全部模型 → 能力卡片"]
    C --> E
    E --> F["③ 排序打分 · LLM 调用 2（temperature=0.2）<br/>发送 prompt + intent + cards + top_k"]
    F --> G["recommendations: 每条含 slug、score、reason"]
    G --> H["④ 校验 / 防幻觉：丢弃未知 slug · 去重 · clamp 0–10<br/>按 score 降序 + slug 升序 · 截断 top_k · 目录字段回填"]
    H --> I["JSON / 人读输出：rank, slug, score 0–10, reason"]
```

推荐固定进行两次 LLM 调用（`POST {base_url}/chat/completions`；若配置了 `--llm-reasoning-effort` / `RECOMMENDER_LLM_REASONING_EFFORT`，两个请求体都带 `reasoning_effort`）。

### ① 意图抽取（`prompts.py`、`pipeline.extract_intent`）

输入是用户 prompt 和固定的系统提示词 `prompts.INTENT_SYSTEM_PROMPT`。LLM 返回严格 JSON：

```json
{
  "output_modality": "text | image | video | audio | embedding",
  "task": "coding | agent | reasoning | multimodal_understanding | text2image | image2image | text2video | image2video | first_last_frame | reference2video | videoedit | videoextend | tts | voice_clone | embedding | ...",
  "constraints": {
    "duration_seconds": null, "resolution": null, "aspect_ratio": null, "output_format": null,
    "input_media": [], "needs_audio": false, "needs_audio_reference": false,
    "long_context": false, "long_context_tokens": null, "language": null, "other": []
  },
  "preferences": {"cost": null, "speed": null, "quality": null, "explicit_models": [], "notes": null},
  "summary": "一句话概括用户需求"
}
```

提示词要求中英文 prompt 都能处理，并明确常见硬负例：

| prompt | 意图 |
| --- | --- |
| 写视频脚本 / 分镜文稿 / 海报文案 / 广告语 | `text`（不是 `video` / `image`） |
| 分析图片、读 PDF、总结文档 | `text`，`input_media` 含 `image` / 文档输入 |
| 把文字转成语音、TTS、配音 | `audio` |
| 向量 / RAG / 语义检索 | `embedding` |
| 视频请求里提到“配音 / 旁白” | 仍是 `video`，`needs_audio=true` |

约束只抽取 prompt 明确说到的内容。拿到 LLM 返回后，`normalize_intent()` 只做结构规范化：`output_modality` 统一小写并校验是五个枚举之一；为 `constraints` / `preferences` 的每个键补默认值；容忍 `duration` → `duration_seconds` 等别名；把非列表的 `input_media` / `explicit_models` 包成列表；字符串 `"true"` 转布尔；未知的 constraint 键并入 `constraints.other`；其余顶层未知键放进 `intent.extra`。`output_modality` 非法或 JSON 不可解析时自动重试一次（最多两次），仍失败报错。

### ② 候选准备（`cards.py`）

按 intent 的 `output_modality`，从快照取出 `output_modalities` 含该模态的**全部**模型（`catalog.models_by_output(modality)`），为每个模型生成一张紧凑能力卡片（`build_card`），只包含快照里的事实：

- `slug / display_name / vendor / input_modalities / output_modalities / summary / description`（截断到约 320 字符）
- `released_at / provider_count / pricing`（价格摘要：`per_million_tokens` 显示 `$prompt / $completion per 1M tokens`；`rate_card` 显示 `$rate per unit`；`token_media` 显示每 1M 输出图像 token 的价格；`formula` 等显示计价模式）
- 文本模型：`context_length / max_output_tokens / supports_tool_calling / supports_reasoning / supports_streaming / recommended_coding_agents / supported_protocols`
- 媒体模型：`ops` —— 每个 `op_task_types` 的 `outputs`、`params` 规格（如 `duration range(4..30) default=5`、`resolution =[480p, 720p, 1080p, 4k]`、`aspect_ratio =[16:9, 9:16]`、`generate_audio default=True`、`first_frame_url required`、`last_frame_url required`、`image_urls … media`），以及 `constraint_count`

卡片按 slug 排序，超长的 `allowed` 列表只展示首尾若干项加省略号，保证候选列表体积可控。

### ③ 排序打分（`prompts.RANKING_SYSTEM_PROMPT`、`pipeline.rank_candidates`）

把原始 prompt、规范化后的 intent、`top_k` 和候选卡片 JSON 一起发给 LLM（`temperature=0.2`），要求只返回：

```json
{"recommendations": [{"slug": "<候选卡片里的 slug>", "score": 0.0, "reason": "与用户 prompt 同语言、基于卡片事实的 1–2 句理由"}]}
```

提示词要求：最多 `top_k` 个、按分数从高到低；只能使用候选卡片里的 slug；理由必须与用户 prompt 同语言且只引用该模型卡片中的事实，不能编造；对不满足硬约束（缺少对应 op、时长/分辨率/比例不支持、需要图片/文件输入但模型没有、没有音频选项等）的模型应明显降分或不推荐；用户显式提到模型或厂商时可以加分，但不得为此破坏硬约束；价格/速度/质量偏好需参考，但任务相关性优先。

> [!NOTE]
> 排序、打分和理由生成全部由 LLM 完成，工具内没有任何手写权重公式或关键词规则引擎。

### ④ 校验与防幻觉（`pipeline.reconcile_recommendations`）

代码不信任 LLM 的结构性输出，只做以下处理：

| 处理 | 说明 |
| --- | --- |
| 丢弃未知 slug | 不在本次候选池中的 slug 被忽略，记录到 `validation.dropped_unknown_slugs` 与 `notes` |
| 去重 | 同一 slug 出现多次时合并：取较高分、保留更长的理由，计数 `validation.duplicates_merged` |
| 分数校验 | 非数值 / 布尔分数记 `validation.missing_scores` 并按 0 处理；数值 clamp 到 `[0, 10]`，输出保留两位小数 |
| 合法值校验 | 非对象条目、空 slug 记 `validation.invalid_entries` 并跳过；接受 `{"recommendations": [...]}`、裸数组，以及 ```` ```json ```` 围栏 / 前后带说明文字的回复 |
| 排序 | 先按分数降序，分数相同按 slug 字典序升序（稳定 tie-break），再截断到 `top_k` |
| 编号 | `rank` 重新从 1 连续编号到 N |
| 目录字段填充 | `display_name / vendor / output_modalities` 一律取自目录快照，即使 LLM 返回了这些字段也会被忽略/覆盖 |
| 空结果重试 | LLM 返回空列表或全部条目非法时重试一次；仍为空则抛出清晰错误（退出码 1） |

### 如何保证覆盖全部模型

- **动态读取**：每次调用都从 `catalog.json` 的 `models[]` 动态构建目录，不写死模型清单或数量；新增/下线模型只需 `catalog refresh`。
- **按 `output_modalities` 分域**：`text / image / video / audio / embedding` 五域直接由快照字段判定；每个域内**全部**模型都会作为候选卡片进入排序调用（`cards.candidate_models`），不会因为模型名称或规则而被静默排除。
- **测试兜底**：`tests/test_pipeline.py::test_five_modalities_cover_all_40_models` 验证五个模态的排序调用分别收到 19 / 4 / 11 / 4 / 2 张卡片，合计正好覆盖 40 个模型且互不遗漏；`tests/test_cards.py` 验证每张卡片只引用目录事实；`tests/test_catalog.py` 断言当前快照 40 个模型、五域计数、必需字段齐全、无密钥串。

### 典型用例（mock LLM 示例）

| prompt | 意图（output_modality / task） | 推荐（top-1） |
| --- | --- | --- |
| 写一段 Python 代码，帮我 debug 这个报错，支持工具调用的 agent | text / coding | `deepseek/deepseek-v4.1-flash` |
| 生成一个 9:16 竖屏口播视频，30 秒，带配音 | video / text2video | `bytedance/seedance-2-5` |
| 设计一张 4K 竖版海报，主题是新品发布会 | image / text2image | `openai/gpt-image-2.6-flare` |
| 把这张图的背景换成海滩 | image / image2image | `google/nano-banana-3` |
| 用这段文字做一段 TTS 配音，中文女声 | audio / tts | `elevenlabs/eleven-v4` |
| 做一个 RAG 知识库，需要文本向量和语义检索 | embedding | `openai/text-embedding-3-small` |
| 帮我写一个视频脚本，分镜文案，30 秒（硬负例） | text / writing | 文本模型（不会推荐 video 模型） |
| 写一个海报文案，广告语，要有冲击力（硬负例） | text / writing | 文本模型（不会推荐 image 模型） |
| 分析这张图片里有什么，读这份 PDF 并总结 | text / multimodal_understanding | 支持图片与文件输入的文本模型 |

真实使用时，理由文字与分数取决于你配置的 LLM；工具的校验层会保证 slug 一定来自候选池、字段一定来自目录。

## 局限性与隐私

**局限**

- **需要你自己的 LLM**：`recommend` 依赖一个可用的 OpenAI-compatible 端点与 API key；没有 key 时会给出配置提示（退出码 2），不会退回内置规则。
- **延迟与成本**：每次推荐进行两次 LLM 调用（意图 + 排序），候选越多排序请求的 prompt 越长；`--llm-timeout` 默认 60 秒，可调。
- **LLM 可能出错**：例如返回不存在的 slug、重复 slug、越界分数、编造能力或不满足约束的高分。工具用“丢弃未知 slug / 去重 / clamp / 按 slug 稳定排序 / 目录字段回填 / 空结果重试”兜底，但无法验证理由中的自然语言陈述；比例与时长等硬约束的遵守依赖排序提示词与卡片中提供的 `params` 规格，必要时请阅读理由或核对卡片字段。
- **目录快照是时点数据**：TE 新增/下线模型需要 `catalog refresh`；测试断言当前快照为 40 个模型，若目录数量变化需同步更新 `tests/test_catalog.py`。
- **`--top-k` 上限 10**：超出会被 clamp 到 1–10。
- **中英文以外的 prompt**：提示词针对中英文优化，其他语言仍可工作但理由语言与抽取质量取决于模型能力。

**隐私**

- 用户 prompt 会发送给你配置的 LLM 端点；请按该服务的数据政策评估是否能发送敏感内容（例如不要在 prompt 中粘贴机密数据）。工具自身不保存 prompt 或 LLM 回复，不写日志文件。
- API key 只放在请求头里，不会打印、写入输出 JSON 或快照。
- 目录快照只包含 `te` CLI 公开模型目录的元数据（模型名、模态、能力参数、价格描述等），不含账号信息、密钥或调用记录；`catalog refresh` 的错误信息会先过滤 token 关键字的行。
- 除你配置的 LLM 端点外，工具不发起其他网络请求；不收集、不上传遥测数据。

## FAQ / 排错

**缺少 API key，退出码 2**
```
error: No LLM API key configured. Pass --llm-api-key, or set the RECOMMENDER_LLM_API_KEY (or OPENAI_API_KEY) environment variable to the key for your OpenAI-compatible endpoint.
```
设置 `RECOMMENDER_LLM_API_KEY`（或 `OPENAI_API_KEY`），或在命令行传 `--llm-api-key`。注意环境变量只在 `export` 之后的同一个 shell 中生效。

**`Invalid reasoning effort 'extreme'`，退出码 2**
`--llm-reasoning-effort` / `RECOMMENDER_LLM_REASONING_EFFORT` / `OPENAI_REASONING_EFFORT` 只接受 `low`、`medium`、`high`（或 `off` / `none` / 空表示不发送该字段）。

**`LLM request failed with HTTP 401 ...`，退出码 1**
检查 base URL、模型名与 API key 是否匹配你使用的端点；有些服务要求 key 与 base URL 属于同一账号/区域。

**`LLM did not return valid JSON after 2 attempt(s)`，退出码 1**
某些模型在系统提示下可能输出非 JSON 内容。工具已自动重试一次；可尝试换一个指令遵循能力更强的模型，或降低 `--llm-reasoning-effort`。

**`LLM returned no usable recommendations ...`，退出码 1**
LLM 返回的 slug 全部不在候选池中，或返回了空列表。检查模型是否能遵循“只能使用候选卡片里的 slug”的要求；`--json` 下的 `validation.dropped_unknown_slugs` 会列出被丢弃的 slug。

**`catalog refresh` 报找不到 `te`**
刷新目录快照需要本机安装 TokenEase CLI（`te`）。用 `--te-bin /path/to/te` 或环境变量 `TE_BIN` 指定路径。`catalog list` 和 `recommend` 不依赖 `te`，只读内置快照。

**`catalog refresh` 退出码 3**
快照写出了，但至少一个 `te model inspect` 失败。查看 `catalog list --json` 的 `complete` 与 `failed_inspects`；失败模型会以 `_inspect_failed: true` 保留在快照里，不会被静默丢弃。

**`pip install -e .` 失败或旧版 pip 报 `editable mode currently requires a setuptools-based build`**
项目没有任何第三方运行时依赖，可以直接在仓库目录运行 `python3 -m te_model_recommender COMMAND`，无需安装。`install.sh` 会在首次安装失败时自动尝试升级 venv 内的 pip 并重试；仍失败会自动回退到 `python3 -m te_model_recommender` 方式并给出提示。

**`install.sh` 在仓库外直接跑时报错**
`curl ... | sh` 或 `sh -s < install.sh` 在仓库外运行时，脚本会克隆到 `TE_MODEL_RECOMMENDER_DIR`（默认 `~/.local/share/te-model-recommender`）。若设置了 `TE_MODEL_RECOMMENDER_NO_CLONE=1` 则会直接报错；去掉该变量或先手动 `git clone` 后进入目录执行。

**想用自己的网关 / 本地模型**
任何 OpenAI-compatible 服务都可以：`export RECOMMENDER_LLM_BASE_URL=http://localhost:8000/v1`、`export RECOMMENDER_LLM_MODEL=my-model`、`export RECOMMENDER_LLM_API_KEY=...`（本地服务可随意填一个非空值）。也可以逐次传 `--llm-base-url` / `--llm-model` / `--llm-api-key`。

**`--catalog` 或 `TE_MODEL_RECOMMENDER_CATALOG`**
指向其他目录快照 JSON 文件（例如 `catalog refresh --output ./catalog.json` 的产物），用于离线替换或测试。

## 开发与测试

```sh
python3 -m unittest discover -s tests -v
```

共 101 个用例，全部离线（不连接真实 LLM、不需要 API key；`recommend` 用本地 mock OpenAI-compatible HTTP 服务器，`catalog refresh` 用 mock `te` 脚本）：

- `tests/test_catalog.py`：40 个模型与 5 大输出模态计数、必需字段、快照完整、无密钥、op 元数据保留。
- `tests/test_cards.py`：能力卡片只引用目录事实、包含 duration/resolution/aspect_ratio/音频/首尾帧等关键参数、文本模型字段完整、整体体积可控、40 个模型全部有卡片、五模态候选覆盖 40 个模型。
- `tests/test_llm_client.py`：默认值、环境变量优先级、flag 覆盖、API key 不进输出、缺 key 错误可操作；`--llm-reasoning-effort` / `RECOMMENDER_LLM_REASONING_EFFORT` / `OPENAI_REASONING_EFFORT` 优先级与非法值报错；配置 effort 时请求体含 `reasoning_effort`、未配置时不含；请求体（model/messages/temperature）与 `Authorization: Bearer` 头；HTTP 错误 / 连接错误 / 非 JSON 响应；JSON 解析支持纯 JSON、```` ```json ```` 围栏、前后杂文本、字符串内含花括号；非法 JSON 重试一次成功与两次失败。
- `tests/test_pipeline.py`：意图规范化与非法模态重试；排序请求只带对应输出模态的卡片；五模态合计覆盖 40 个模型；排序/`top_k` 截断/未知 slug 丢弃/重复去重/catalog 字段回填/稳定 tie-break/分数 clamp；硬负例与中英文 prompt 端到端；空结果两次后报错；LLM 返回的 display_name/vendor/output_modalities 不被信任。
- `tests/test_cli.py`：`recommend --json` 与人读输出（mock LLM 服务器）、环境变量与 flag 优先级、`OPENAI_*` 回退、缺 key 退出码与提示、HTTP 错误、非法 JSON、`--top-k`、未知 slug 提示；`catalog list` / `catalog refresh`（mock `te`，含 inspect 失败路径与 `--catalog` 临时快照）。
- `tests/test_install_docs.py`：`sh -n install.sh`、脚本安全/幂等约束、`SKIP_VENV` 在临时副本中不建 `.venv` 且不触碰已有 `.venv`、`AGENT_INSTALL.md` 与 README Quickstart 的关键内容检查。

## 项目结构

```
te-model-recommender/
├── install.sh                     # POSIX sh 一键安装脚本（幂等、无需 root、不打印/保存密钥）
├── AGENT_INSTALL.md               # 给 AI 编码 Agent 的一键安装 prompt 与验收清单
├── pyproject.toml                 # setuptools 打包，console script te-model-recommend，requires-python >=3.9，无运行时依赖
├── README.md
├── te_model_recommender/
│   ├── __init__.py                # 导出 Catalog / load_catalog / ChatClient / LLMConfig / recommend_llm / __version__
│   ├── __main__.py                # python3 -m te_model_recommender 入口
│   ├── cli.py                     # argparse：recommend（LLM 选项）/ catalog list / catalog refresh
│   ├── llm_client.py              # 标准库 urllib 的 OpenAI-compatible 客户端：LLMConfig 解析、chat、JSON 解析与重试、错误类型
│   ├── prompts.py                 # 两阶段系统提示词与消息构造
│   ├── cards.py                   # 目录模型 → 紧凑能力卡片（只含快照事实）
│   ├── pipeline.py                # 两阶段编排：extract_intent / rank_candidates / reconcile_recommendations / recommend_llm
│   ├── catalog.py                 # Catalog 类 + 元数据派生（model_ops / op_param / duration_supported / resolution_supported / ratio_supported / token_price / provider_badges …）
│   ├── catalog_refresh.py         # run_te（只读 te 命令）/ compact_model 白名单 / 失败保留 / fetch_catalog / refresh_catalog
│   └── data/catalog.json          # 内置目录快照（40 个模型，约 210 KB）
└── tests/
    ├── base.py                    # unittest 基类 CatalogTestCase
    ├── mock_llm.py                # 本地 mock OpenAI-compatible HTTP 服务器（离线测试用）
    ├── test_catalog.py
    ├── test_cards.py
    ├── test_llm_client.py
    ├── test_pipeline.py
    ├── test_cli.py
    └── test_install_docs.py
```

模块依赖是单向的：`llm_client` 与 `prompts` 不依赖其他包内模块；`cards` 依赖 `catalog`；`pipeline` 依赖 `cards`、`llm_client`、`prompts`、`catalog`；`cli` 依赖 `pipeline`、`llm_client`、`catalog_refresh`。核心逻辑都在 `pipeline.recommend_llm` 与 `catalog_refresh.refresh_catalog`，既可以通过 CLI 以子进程运行，也可以作为库函数 import：

```python
from te_model_recommender.catalog import load_catalog
from te_model_recommender.llm_client import ChatClient, LLMConfig
from te_model_recommender.pipeline import recommend_llm

catalog = load_catalog()
client = ChatClient(LLMConfig.from_env())
result = recommend_llm("写一段 Python 代码，帮我 debug 这个报错", catalog, client, top_k=3)
```

## Roadmap 与贡献

**Roadmap（设想，未承诺）**

- 为非 `recommend` 场景提供更多示例提示词与评测脚本。
- 支持把目录快照能力卡片导出为独立的 JSON Schema，便于其他工具复用。

**贡献**

- 提 Issue 时请附上：使用的 LLM 端点与模型名（不要贴 API key）、完整 `--json` 输出、复现步骤。
- 提 PR 前请先运行 `python3 -m unittest discover -s tests -v`，并保持 101 个用例通过；涉及目录或文档的改动请同步更新测试中的断言。
- 修改提示词（`prompts.py`）或防幻觉规则（`pipeline.reconcile_recommendations`）时，请说明对现有测试用例的预期影响。
- 本仓库未声明开源许可证（无 LICENSE 文件）；在许可证明确之前，默认保留所有权利。
