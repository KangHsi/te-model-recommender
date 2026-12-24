# te-model-recommender

根据用户 prompt（中英文）推荐 TokenEase（TE）当前支持的模型，并给出基于模型真实元数据的中文推荐理由。

- **独立工具，不改造 TE backend**：只读内置目录快照 `te_model_recommender/data/catalog.json`，不调用 TE API、不改数据库、不碰生产环境。
- **覆盖 TE 当前全部模型**：快照来自免费只读的 `te model list -l 100 --json` + 逐个 `te model inspect <slug> --json`，覆盖 text / image / video / audio / embedding 五大输出模态（当前 40 个：text 19、video 11、image 4、audio 4、embedding 2）。
- **纯标准库、Python 3.9+**：无第三方运行时依赖；测试用 stdlib `unittest`。

## 安装 / 运行

无需联网安装即可本地运行：

```sh
python3 -m te_model_recommender recommend "写一段 Python 代码，帮我 debug 这个报错"
python3 -m te_model_recommender recommend "生成一个 9:16 竖屏口播视频，30 秒，带配音" --top-k 5 --json
python3 -m te_model_recommender catalog list
python3 -m te_model_recommender catalog list --json
python3 -m te_model_recommender catalog refresh            # 调用免费 TE CLI 重新生成快照
```

也可以 `pip install -e .`（或 `pip install .`）后使用 console script：

```sh
te-model-recommend recommend "设计一张 4K 竖版海报"
te-model-recommend catalog refresh --output ./catalog.json
```

## CLI 命令

### `recommend <prompt> [--top-k N] [--json]`

- `--top-k`：默认 3，允许范围 1–10（超出会被 clamp）。
- 人读输出示例：

```
Prompt: 生成一个9:16竖屏口播视频，30秒，带配音
Intent: output_modality=video task=text2video  duration=30s aspect_ratio=9:16 needs_audio
Catalog: 40 models

1. `bytedance/seedance-2-5` (Seedance 2.5) — 6.23/10 — 针对用户的30 秒时长 / 9:16 / 音频需求；支持**文生视频**（text2video）；30 秒诉求落在时长范围 4–30 秒内；支持 9:16 比例；支持原生音频生成；另支持 首尾帧生成、图生视频、参考生视频 等 6 种任务；2 个渠道商；价档：标准价档。
2. `bytedance/seedance-2-6` (Seedance 2.6) — 5.72/10 — ...
3. `pixverse/pixverse-v7` (PixVerse V7) — 5.60/10 — ...
```

- `--json` 输出稳定结构（字段顺序/键集合固定，同分用 slug 排序）：

```json
{
  "prompt": "...",
  "intent": {
    "output_modality": "video",
    "task": "text2video",
    "confidence": 0.8,
    "duration_seconds": 30,
    "resolution": null,
    "aspect_ratio": "9:16",
    "input_media": [],
    "needs_audio": true,
    "long_context": false,
    "long_context_tokens": null,
    "preference_cost": false,
    "preference_speed": false,
    "preference_quality": false,
    "needs_tool_calling": false,
    "needs_reasoning": false,
    "needs_coding": false,
    "needs_vision_input": false,
    "needs_file_input": false,
    "mentioned_models": [],
    "mentioned_vendors": [],
    "score_breakdown": {"video": 17.0, "image": 0.0, "...": 0.0}
  },
  "catalog_size": 40,
  "recommendations": [
    {
      "rank": 1,
      "slug": "bytedance/seedance-2-5",
      "display_name": "Seedance 2.5",
      "vendor": "ByteDance Seed",
      "output_modalities": ["video"],
      "score": 6.23,
      "reason": "..."
    }
  ],
  "notes": [],
  "relaxed_constraints": []
}
```

`recommendations[].score` 为 `0–10`（保留两位小数，降序）；`notes` / `relaxed_constraints` 列出为满足请求而放宽的约束（例如用户要求 8K/45 秒但没有任何模型满足时）。JSON 输出不包含内部打分中间变量，可作为后续服务调用的稳定契约。

### `catalog list [--json]`

按输出模态分组列出全部模型及计数（证明覆盖当前 40 个：`text=19, video=11, image=4, audio=4, embedding=2`）。`--json` 输出 `{catalog_size, generated_at, complete, output_modalities, models[]}`。

### `catalog refresh [--output PATH] [--te-bin PATH] [--timeout N] [--workers N] [--json]`

重新生成目录快照。只调用两个免费只读命令：

- `te model list -l 100 --json --non-interactive`
- `te model inspect <slug> --json --non-interactive`（并发、带超时、可配 worker 数）

默认写入包内 `te_model_recommender/data/catalog.json`，`--output` 可覆盖。若某个 `inspect` 失败：

- 快照仍保留该模型（来自 list 的 slug/display_name/vendor/input/output/…），并标记 `_inspect_failed: true`；
- `complete: false`，`failed_inspects` 记录失败 slug 与错误摘要；
- CLI 输出警告并以退出码 3 结束（快照仍写出，不静默丢模型）。

不会打印或保存任何 token / 密钥（对 `te` 的 stderr 做了 token 关键词过滤，快照只保留白名单字段）。

## 工作原理

一句话：**用免费 TE CLI 拉一份精简目录快照 → 用规则把 prompt 解析成结构化意图 → 用快照里的真实参数做硬过滤 → 在剩余候选里按可解释的加权公式打分排序 → 用快照字段拼出中文理由。**

```
prompt ──▶ intent.py ──▶ engine.py ───────────────────────────────────────▶ reasons.py ──▶ 输出
             │             │            │            │             │
         意图/约束     按输出域取池   硬过滤+降级   打分/排序/多样性   中文理由    JSON / 文本
                                     ▲
                       catalog.json（catalog_refresh.py 生成）
```

### 1. 数据来源：目录快照与 `catalog refresh`

**数据来源**：全部来自 TE CLI 的两个免费只读命令——`te model list -l 100 --json --non-interactive` 和逐个 `te model inspect <slug> --json --non-interactive`（`te` 路径解析顺序：`--te-bin` → 环境变量 `TE_BIN` → `/Users/kane/.local/bin/te` → `PATH`）。不使用 `te model run` / `te plugin run` 等付费命令，不修改 TE 配置或登录状态。

**`catalog refresh` 流程**（`catalog_refresh.py`）：

1. `te model list -l 100` 拿到全部 `items`（`total` 与 `items` 一起记录）；列表为空直接报错退出（退出码 1），不写半截快照。
2. 用 `ThreadPoolExecutor`（默认 8 个 worker，`--workers` 可调）并发对每个 slug 调用 `te model inspect`，单命令超时默认 60s（`--timeout`）。
3. 每个结果经 `compact_model()` **白名单裁剪**成精简记录，再用 `json.dump(..., indent=1, sort_keys=True)` 写入临时文件 `*.tmp` 后 `os.replace` 原子替换目标文件（默认包内 `te_model_recommender/data/catalog.json`，`--output` 可覆盖）。
4. 输出摘要（`--json`）：`output / size_bytes / count / total / complete / failed_inspects / output_modalities / generated_at`。

**字段裁剪**（快照只保留推荐需要的字段，约 210 KB / 40 个模型）：

- 基础字段：`slug / display_name / vendor{slug,name} / summary / description / input_modalities / output_modalities / released_at / provider_count`
- 文本模型字段（存在才写）：`context_length / max_output_tokens / supports_tool_calling / supports_reasoning / supports_streaming / supported_protocols / recommended_coding_agents`
- `providers[]`：`slug / display_name / is_default / pricing_mode / pricing_detail / badges / context_length / supported_protocols`（去掉 `compatibility` 等与推荐无关的大块）
- `generation.op_task_types{op}`：`params[]`（`name / type / required / allowed / min / max / min_cnt / max_cnt / default / is_media`，对关键参数保留截断到 200 字的 `comment`）、`output[]`（`name / type / media / required / min_cnt / max_cnt`），以及 `constraints`（原样保留）
- `pricing_detail` 做体积保护：`rates_usd` 超过 40 个键时只保留最便宜 12 条 + 最贵 4 条，并写 `rates_usd_truncated: true` 与 `rates_usd_count`；`server_tool_prices_usd` 超过 20 个键时截断到 20 条并写 `server_tool_prices_usd_truncated: true`；其余 `pricing_detail` 字段原样保留

**暂存失败处理**（不静默丢模型）：

- 某个 `model inspect` 失败（非 0 退出 / 超时 / 空输出 / 非 JSON / 裁剪异常）时，快照仍写入来自 `model list` 的降级记录：`slug / display_name / vendor / summary / input_modalities / output_modalities / released_at / provider_count`，`description: ""`、`providers: []`、`generation: {}`，并带 `_inspect_failed: true`；
- 快照顶层 `complete = (failed_inspects 为空) and (total == count)`，`failed_inspects[]` 记录 `{slug, error}`；
- CLI 输出 `WARNING: incomplete snapshot; failed inspects:` 并以**退出码 3** 结束（快照仍正常写出，`--json` 摘要照常输出）；
- 若连同 `model list` 都失败，则直接报错（退出码 1），不生成/不覆盖快照。

**安全**：TE 的 stderr 在进入错误信息前经过 `_sanitize()`（丢弃含 token/secret/authorization/api_key/password 的行），错误摘要截断到 500 字；快照只含上述白名单字段，不含任何密钥。`tests/test_catalog.py` 会断言快照里没有 `api_key / Authorization / Bearer / sk-` 之类的串。

**快照顶层结构**：`{schema_version: 1, generated_at(UTC ISO), source, total, count, complete, failed_inspects, models[]}`，`models` 按 slug 排序，保证刷新结果确定。

### 2. 从 prompt 到推荐的完整流程（`engine.recommend()`）

`recommend(prompt, catalog, top_k)` 固定按以下顺序执行：

#### 2.1 意图识别与约束抽取（`intent.parse_intent`）

纯规则、无网络。先 `prompt.lower()`，然后用**关键词计分**得到输出域：

| 输出域 | 主要信号 |
| --- | --- |
| `text` | 代码/调试/函数/API/Agent/工具调用/推理/数学/翻译/总结/写作/文案/问答/PDF/文档/长上下文等词（`TEXT_STRONG` 权重 2、`TEXT_WEAK` 权重 0.5） |
| `image` | 文生图/图生图/海报/插画/logo/换背景/修图/画图/生图/图片编辑/upscale/svg 等（权重 3） |
| `video` | 文生视频/图生视频/首尾帧/参考视频/视频编辑/视频延长/口播/短片/生成视频等（权重 3），以及英文 `generate/make/create ... video` 句式 |
| `audio` | 文字转语音/转成语音/TTS/朗读/配音/旁白/音色克隆等（权重 3.5） |
| `embedding` | embedding/向量/语义检索/RAG/向量数据库/索引/faiss/milvus 等（权重 3.5） |

硬负例与上下文消歧（都会改写上面的得分）：

- **写“关于视频/海报”的文案仍是 text**：出现「视频脚本 / 分镜 / 分镜文案 / 海报文案 / 广告语 / storyboard / video script / poster copy」等时给 text 加分，并给 video / image 减分；
- **“分析这张图片 / 读这份 PDF”是 text 输出**：出现「分析/描述/解释/识别/总结/提取/读/理解/翻译/看看 + 这张图片/这张图/截图/照片/PDF/文档」且没有「生成/画/设计/制作」等动作时，给 text 加分并压低 image；
- **“把这段文字转成语音”是 audio**：出现「转成语音/转为语音/合成语音/朗读/配音/tts」时给 audio 加分并压低 text；
- **视频里的“配音/旁白/音频”**：prompt 同时有视频上下文（video 得分 > 0，或出现 video/clip，或有时长/比例/分辨率）时，不判为 TTS 任务，而是归到 video 且 `needs_audio=true`；
- **视频/图片/音频的生成句式**：出现「生成视频 / 文生视频 / 短视频」给 video 加分；出现「视频封面 / 生成一张图 / 画一张」给 image 加分；出现「RAG / embedding / 向量 / 语义检索」给 embedding 加分。

任务（`intent.task`）在输出域确定后按关键词进一步细分：

- text：`coding / agent / reasoning / multimodal_understanding / translation / summarization / writing / general`
- image：`image_super_resolution / image_layer / image_perception / image_extract / image_mask_edit / image2image / text2image`
- video：`first_last_frame / videoextend / videoedit / reference2video / image2video / text2video`（关键词优先，其次由输入媒体推断）
- audio：`tts / tts_expressive / voice_clone`；embedding：`embedding`

**约束抽取**（`_extract_constraints` + 正则）：

| 约束 | 识别示例 | 结果字段 |
| --- | --- | --- |
| 时长 | `4s`、`5 秒`、`30 seconds`、`2.5 seconds` | `duration_seconds` |
| 分辨率 | `480p/720p/1080p`、`4K/8K/2K/1K` | `resolution` |
| 画面比例 | `9:16`、`16:9`、`1:1`，以及 竖屏/竖版→9:16、横屏/横版→16:9、方形/正方形→1:1、宽银幕→21:9 | `aspect_ratio`（归一化为 `W:H`） |
| 输入媒体 | 上传图片/这张图/改图/换背景→`image`；首帧→`first_frame`、尾帧→`last_frame`、首尾帧→两者；参考图→`image`；参考视频/视频编辑/延长→`video`；参考音频→`audio`；多张图→`image`+`multi_image` | `input_media[]` |
| 音频 | 带配音/原生音频/旁白/口播/声音→`needs_audio=true`；「不要音频/静音/无音频/without audio」→false；仅当输出域是 video 且确实提到音频词时 `needs_audio=true` | `needs_audio` |
| 长上下文 | `long context`、`100k`、`1M`、`200k tokens`、长文档/整本书/百万上下文 | `long_context`, `long_context_tokens` |
| 偏好 | 便宜/低成本/性价比/省钱/cheap/budget；快/fast/低延迟/turbo/flash；最强/旗舰/高质量/电影级/best/premium | `preference_cost / preference_speed / preference_quality` |
| LLM 能力 | 代码/编程/debug/函数/SQL/coding/refactor→`needs_coding`；agent/工具调用/function calling/MCP→`needs_tool_calling`；推理/数学/证明/reasoning→`needs_reasoning`；这张图/截图/识图/图像理解→`needs_vision_input`；PDF/文档/表格/附件/读这份→`needs_file_input` | 对应布尔字段 |
| 显式提及 | 完整 slug、display name（忽略空格/连字符/下划线差异，如 `GPT-6.2`→`GPT-6.2 Astra`/`GPT-6.2 Sol`）、家族前缀（最长前缀家族）、短 slug（`gpt-6.2-sol`）→ `mentioned_models[]`；厂商 slug/name（如 `DeepSeek`）与品牌别名（`nano banana`→google、`可灵`→kling、`claude`→anthropic、`seedance`→bytedance…）→ `mentioned_vendors[]` | `mentioned_models`, `mentioned_vendors` |

`intent.confidence = min(1, max(domain_scores)/10)`；`intent.score_breakdown` 保留五个域的原始得分（会出现在 JSON 的 `intent` 中）。

#### 2.2 候选池与硬过滤

- **按输出域取候选池**：`pool = catalog.models_by_output(intent.output_modality)`，即快照里 `output_modalities` 含该域的**全部**模型（`_candidate_models`）。若某域在快照里为空则退回 `text` 域。
- 对池内每个模型调用 `_filter_model(intent, model)`（按域分派到 `_filter_text / _filter_video / _filter_image / _filter_audio`），返回 `(op, relaxation_notes)` 或 `(None, notes)`：

**文本**（`_filter_text`）：输出 op 固定为 `chat`；以下不满足时**不剔除，而是记一条 relaxation note**（该模型会被归入“需放宽”组）：
- `needs_vision_input` 且 `input_modalities` 不含 `image` → `model has no image input`
- `needs_file_input` 且 `input_modalities` 不含 `file`（也不含 `video`/`audio` 作为代理） → `model has no file/document input`
- `needs_tool_calling` 且 `supports_tool_calling` 不为真；`needs_reasoning` 且 `supports_reasoning` 显式为 `False`
- `long_context` 且有 `long_context_tokens` 时 `context_length < 请求值` → `context_length ... < requested ...`

**视频**（`_filter_video`）：任务对应 `VIDEO_OP_CHAINS[task][0]` 必须存在于该模型的 `generation.op_task_types`，否则**直接剔除**（没有 `videoedit` 的模型不会作为视频编辑推荐）。任务 op 存在时，用 `_op_constraint_result` 校验该 op 的 `params`：
- `duration`：`duration_supported(ops, op, seconds)` —— `allowed` 列表（如 veo `[4,6,8]`、kling-4.5 `min/max 3–45`）精确/区间判断；不满足记 `duration ... not supported by op ... (range ...)`
- `resolution`：`resolution_supported` —— 优先看 `resolution.allowed`（大小写不敏感）；没有 `resolution` 参数时看 `mode`（Kling `std/pro/4k`：4k 需在 allowed 中，1080p 可由 `pro` 满足）；完全不满足记 `resolution ... not supported ...`
- `aspect_ratio`：`ratio_supported` —— 依次看 `ratio`、`aspect_ratio` 参数的 `allowed`，再按 `size`（`WxH`）推导比例；不满足记 `aspect_ratio ... not supported ...`
- `needs_audio` 且 op 无 `generate_audio`/`audio` 参数 → `op ... has no audio option`
- 任一校验失败只记 note（模型进“需放宽”组），**不会**再尝试别的 op 顶替（排序时只会用“同样合规的替代 op”复核分数，见 2.5）。

**图像**（`_filter_image`）：若任务识别为特化图像任务（`image_super_resolution / image_mask_edit / image_layer / image_perception / image_extract`，即「超分、蒙版、图层、分割、抠图」等），且模型**恰好**有同名 op，则直接选用该 op（例如 `google/nano-banana-3` 的 `image_mask_edit`）；否则按 `image2image` 或 `text2image` 规则走：`image2image` 必须支持 `image2image`（否则剔除），`text2image` 优先 `text2image`、没有时退回 `image2image` 并记 `text2image not supported; using image2image`。之后同样对 `resolution` / `aspect_ratio` 做 `_op_constraint_result` 校验（图像不校验 duration/audio）。

**音频**（`_filter_audio`）：`voice_clone` 需要 `voice_clone` op，否则返回 `voice_clone not supported`；其他 TTS 任务需要 `text2speech` op；不满足直接剔除。

#### 2.3 无满足降级（`_degrade`，stage 1→5）

若硬过滤后 `filtered` 为空，则依次尝试放宽（每次都用放宽后的 intent 重新跑 `_filter_model` 收集候选，命中即停）：

| stage | 放宽内容 | note |
| --- | --- | --- |
| 1 | 去掉 `aspect_ratio` | `relaxed aspect_ratio constraint` |
| 2 | 去掉 `aspect_ratio`、`resolution` | `relaxed resolution & aspect_ratio constraints` |
| 3 | 去掉 `aspect_ratio`、`resolution`、`duration_seconds` | `relaxed duration, resolution & aspect_ratio constraints` |
| 4 | 再去掉 `needs_audio`、`input_media` | `relaxed audio & input media requirements` |
| 5–6 | 重建为 `Intent(output_modality=原域, task="general")`（清空全部约束） | `all constraints relaxed; returning domain best matches` |
| 兜底 | 仍为空则把域内每个模型连同其第一个 op 全部放入，note `constraints unsatisfiable; returning full domain pool` | — |

降级得到的 note 会合并进 `relaxed_constraints` 与 `notes`，因此调用方永远能知道“为了给结果做了哪些妥协”，且不会出现空推荐或异常。

#### 2.4 打分（`_score_model` + `WEIGHTS`）

**公式**：`total = clamp(Σ_k WEIGHTS[domain][k] × breakdown[k], 0, 1)`，输出 `score = round(total × 10, 2)`（0–10）。

`WEIGHTS` 完全以 `engine.py` 的 `WEIGHTS` 为准（七个分量在五个域下的权重）：

| 分量 | text | image | video | audio | embedding |
| --- | ---: | ---: | ---: | ---: | ---: |
| `capability` 能力匹配 | 0.44 | 0.40 | 0.34 | 0.38 | 0.30 |
| `price` 价格 | 0.15 | 0.16 | 0.12 | 0.16 | 0.32 |
| `quality` 质量先验 | 0.11 | 0.09 | 0.12 | 0.09 | 0.05 |
| `provider` 渠道稳定性先验 | 0.05 | 0.06 | 0.06 | 0.06 | 0.06 |
| `recency` 发布新鲜度 | 0.07 | 0.07 | 0.06 | 0.07 | 0.00 |
| `mention` 显式提及 | 0.18 | 0.20 | 0.22 | 0.20 | 0.22 |
| `exact_op` 精确 op | 0.00 | 0.02 | 0.08 | 0.04 | 0.05 |
| **合计** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** |

各分量含义与计算：

- **`capability`**（每个域返回 0–1，是该域 `parts` 字典各分量的**算术平均**）：
  - text（`_text_capability`）：按 prompt 需求逐项加分——`vision_input`（有 image 输入=1，否则 0）、`file_input`（有 file=1，仅 video/audio=0.5，否则 0）、`tool_calling`（1/0）、`reasoning`（1/0；若模型未声明 reasoning，描述里含 `reasoning` 给 0.6，否则 0.45）、`coding`（`recommended_coding_agents` ≥3 个→1，≥1→0.6，否则 0.2）、`long_context`（`_log_scale(context_length, 128k, 1M)`）。若没有任何显式需求，则用 `general = 0.55 + 0.15×tool + 0.15×reasoning + 0.15×context_norm`。所有 text 模型还会加 `preference = _pref_score()`（见下）；prompt 的显著词在该模型 `summary/description/display_name/slug` 中命中的比例 `relevance`（只统计去停用词后的 token，含中文双字切分）>0 时也计入。
  - video（`_video_capability`）：`preference`（0–1）；若给了时长，`duration` = `_op_param_score(...)`（`allowed` 精确命中 1.0，存在但不匹配 0.5，无该参数 0.0）；`resolution` 同法；`aspect_ratio`（支持 1.0，不支持 0.5）；`needs_audio` 时 `audio`（有音频参数 1.0，否则 0.0）；`versatility = len(input_modalities)/4`（上限 1）。
  - image（`_image_capability`）：`preference`；`resolution`、`aspect_ratio` 同上；`op_breadth = len(ops)/6`（上限 1，op 越多越全）。
  - audio（`_audio_capability`）：`preference`；`voice_clone` 任务有 `voice_clone` op=1；描述/summary 含 `multilingual / 多语言 / language(s)` 加 `languages=1`。
  - embedding（`_embedding_capability`）：只有 `preference`。
  - `_pref_score(intent, model)`：起始 0.5；`preference_cost` 时低价档 +0.35、标准档 +0.05、高端档 −0.25；`preference_quality` 时高价档 +0.35、标准档 +0.05、低价档 −0.25；`preference_speed` 时名字含 `flash/mini/fast/turbo/haiku/lite/nano` 或描述含 `fast / low-latency / latency / rapid / quick / efficient` 加 0.3；最后 clamp 到 0–1。**没有偏好时 `_pref_score` 返回中性 0.5，所有模型同分，不影响相对排序。**
- **`price`**（`_price_scores`，在本次候选池内计算）：对 `token_price(model)` 非空的模型，`token_price = prompt_per_1m + 0.3 × completion_per_1m`（默认渠道优先，否则最便宜的渠道）；在池内做**对数尺度**归一化：最便宜→1，最贵→0，`v = (log(hi) − log(p)) / (log(hi) − log(lo))`。非 token 计价（formula / rate_card / token_media）或没有价格的模型给中性 0.6；池内没有任何 token 价格时全部 0.6。
- **`quality`**（`_quality_score`）：由价档先验（premium 0.9 / standard 0.6 / budget 0.35）+ 描述含 `flagship / best / top / high-fidelity / production-grade / professional / state of the art / cinematic` 时 +0.15；`preference_quality` 再加 0.1，`preference_cost` 减 0.15。
- **`provider`**（`_provider_score`）：`clamp(0.25 + 0.2×(providers 数 − 1) + (0.1 如果任一 provider 有 AUTO_ROUTE badge))`。
- **`recency`**（`_recency_score`）：按 `released_at` 距今天数分档：≤30 天 1.0、≤180 天 0.8、≤365 天 0.6、≤730 天 0.4、更早 0.2；缺失/无法解析 0.25。
- **`mention`**（`_mention_score`）：`min(1, 1.0×(slug 在 mentioned_models) + 0.6×(vendor 在 mentioned_vendors))`。
- **`exact_op`**：video 任务 op 与模型被选 op 相同→1，否则 0；image 任务 op 匹配→1（特化 op 存在也计 1）；audio 按任务映射（voice_clone→`voice_clone`，其余→`text2speech`）判等；embedding 恒为 1。
- 价档 `_pricing_band`：token 模型按混合价 <0.5 为 budget、<3.0 为 standard、否则 premium；非 token 模型：formula 且 slug 含 mini/fast/eco/turbo 为 budget，其余 standard；rate_card 且 `unit=1k_chars`、default ≤0.06 为 budget，否则 standard。

> 示例（`docs` 里那个 `写一段 Python 代码，帮我 debug 这个报错` 的 top-1 `deepseek/deepseek-v4.1-flash`）：capability 0.75×0.44=0.330，price 1.0×0.15=0.150，quality 0.35×0.11=0.0385，provider 0.55×0.05=0.0275，recency 0.8×0.07=0.056，mention 0，exact_op 0 → 合计 0.602 → 6.02/10。

#### 2.5 排序、tie-break 与多样性

1. **合规分组**：`filtered` 按 `relax` 为空 / 非空分为 `compliant` 与 `relaxed_pool`。两者分别打分；没有 `compliant` 时才在 `relaxed_pool` 里排。最终列表 = 合规组在前 + 需放宽组在后（需放宽的模型即使原始分更高也排在合规模型之后）。
2. **稳定排序**：`scored.sort(key=(0 合规 / 1 需放宽, -round(score, 6), model.slug))` —— 同分用 **slug 字典序升序**做 tie-break，因此同一输入结果完全确定（`test_deterministic_output` 覆盖）。
3. **多样性**（`_diversify(ranked, top_k, max_per_vendor=3, intent)`）：在排名前 `max(3, top_k // 2)` 个名额内，同一 vendor（`vendor.slug`）最多出现 **3** 个模型；被 **prompt 显式点名** 的模型不受该限制；被暂缓的同厂商模型按原顺序填补剩余名额，最后返回前 `top_k` 个。
4. **替代 op 的选择**：对合规模型，如果该模型在同一任务下还有别的 op 也满足约束（`_op_candidates` 且 `_op_constraint_result` 为空），会尝试用它算分并取**严格更高**的那个 op（需放宽组在分数相同时才按 op 名稳定选择）；不会用 `image2image` 顶替 `text2image` 之类的“非同等” op 来虚增分数。

#### 2.6 理由与输出（`reasons.build_reason`）

理由只读取该模型在快照里的字段，按输出域拼成**一句中文**（分号连接，去重，以“。”结尾），不编造快照里没有的能力、不出现内部 forge 字段：

- 开头 `_echo_intro(intent)`：把用户约束点出来，如「针对用户的30 秒时长 / 9:16 / 音频需求」「针对代码/编程 / 工具调用需求」「针对用户的4K / 9:16需求」「针对用户的基于参考图改图需求」；没有约束时省略。
- **video**：`_video_intro`（`支持**首尾帧**（first_last_frame）`、`支持**文生视频**（text2video）` 等；时长命中时「4 秒诉求落在时长范围 4–30 秒内」，否则「支持时长 a–b 秒」；`原生支持 4K 分辨率`；`支持 9:16 比例`；`支持原生音频生成`）+ `_video_extras`（`另支持 图生视频、参考生视频… 等 N 种任务`；`N 个渠道商`；`默认渠道支持 AUTO_ROUTE`）+ `价档：标准价档`。
- **image**：`_image_intro`（`支持**图生图/改图**（image2image）` / `支持**文生图**（text2image）` / 特化 op 中文名；分辨率/比例）+ `_image_extras`（`共支持 N 种图像任务（… 等）`；`支持透明背景输出`（任一 op 的 `background` 含 `transparent`）；`输出格式 png/jpeg/webp`；`N 个渠道商`）+ 价档。
- **audio**：`支持**文字转语音**（text2speech）` 或 `支持**音色克隆**（voice_clone）` + `多语言合成` / `低延迟`（来自描述）+ `支持 N 种语言/口音`（`language_code/language_boost` 的 allowed 数量 ≥20）+ `共支持 N 种音频任务` + 价格/价档 + 渠道商。
- **embedding**：`提供**向量嵌入**（embedding）输出` + `协议 openai_embeddings`（`supported_protocols[0]`）+ `价格 $x/1M tokens（低价档），适合大规模索引` + `N 个渠道商`。
- **text**：`上下文窗口 1.05M`（长上下文或 ≥1M 时；`_fmt_tokens` 做 k/M 格式化）、`声明支持 reasoning 推理`（或非 reasoning 时的降权说明）、`支持 tool calling`、`适配 N 种 coding agent（claude-code, codex, opencode 等）`、`支持图片输入`、`支持 file 文档输入`、`最大输出 393k tokens`、`价格 $0.049/1M tokens（低价档）`、`N 个渠道商`；纯通用对话还会补 `通用对话模型，上下文 …`。

**最终输出**（`recommend` 返回值 / `recommend --json`）：

- `prompt`：原样回显
- `intent`：`Intent.to_dict()` 的 21 个字段（含 `score_breakdown`），有放宽时另加 `relaxed_constraints`
- `catalog_size`：`len(catalog)`（当前 40）
- `recommendations[]`：`{rank, slug, display_name, vendor, output_modalities, score, reason}`（rank 从 1 开始，score 为 0–10 降序）
- `notes` / `relaxed_constraints`：放宽说明（被 `_collapse` 合并为按约束维度一条，如 `resolution 8k not offered by the candidate ops (3)`），没有则为 `[]`
- 内部辅助键（`_model / _op / _parts` 等）只存在于流程中间对象，不会出现在 JSON 的 `recommendations[]` 里。

### 3. 如何保证覆盖 TE 全部模型

- **动态读取**：每次调用都从 `catalog.json` 的 `models[]` 动态构建 `Catalog`，数量、清单、能力都来自快照，代码里**不写死数量或模型清单**；新增/下线模型只需重跑 `catalog refresh`。
- **按 `output_modalities` 分域**：`text / image / video / audio / embedding` 五域直接由快照字段判定（`Catalog.models_by_output` / `output_counts`）；每个域内全部模型都是候选池（`_candidate_models`），不会因为某模型在“别的 prompt”里不匹配而被永久排除。
- **可达性有测试兜底**：`tests/test_recommend.py::test_every_model_reachable` 为每个模型构造一个自然 prompt（如「用 `<display_name>` 写一段代码 / 生成一张图片 / 生成一段视频 / 做文字转语音 / 做文本向量 embedding」），断言它能出现在 top-10；`test_all_models_in_candidate_pool` 断言五个域的全部模型都在池中。
- **快照自身可核对**：`catalog list --json` 给出 `catalog_size` 与五域计数（当前 `text=19, video=11, image=4, audio=4, embedding=2`，合计 40），`complete` 标志与 `failed_inspects` 表明快照是否因 inspect 失败而不完整；`tests/test_catalog.py` 断言当前快照 40 个模型、五个域计数、必需字段齐全、op 元数据保留、无密钥串。

### 4. 模块职责与目录结构

```
te-model-recommender/
├── pyproject.toml                 # setuptools 打包，console script te-model-recommend，requires-python >=3.9，无运行时依赖
├── README.md
├── te_model_recommender/
│   ├── __init__.py                # 导出 Catalog / load_catalog / parse_intent / recommend / __version__
│   ├── __main__.py                # python3 -m te_model_recommender 入口
│   ├── intent.py                  # 关键词表 + 正则：输出域/任务/约束/偏好/能力/提及，parse_intent
│   ├── catalog.py                 # Catalog 类 + 元数据派生：model_ops / op_param / duration_supported / resolution_supported / ratio_supported / op_supports_audio / token_price / provider_badges / supports_modality_input …
│   ├── catalog_refresh.py         # run_te（免费只读命令）/ compact_model 白名单 / _compact_pricing_detail 截断 / _fallback_model 失败保留 / fetch_catalog / refresh_catalog
│   ├── engine.py                  # WEIGHTS / _op_constraint_result / _filter_* / _degrade / _score_model / _price_scores / _diversify / recommend
│   ├── reasons.py                 # build_reason 与各域的措辞片段（_video_intro / _image_intro / _text_caps / _audio_caps / _echo_intro …）
│   ├── cli.py                     # argparse：recommend / catalog list / catalog refresh；人读与 --json 两种输出
│   └── data/catalog.json          # 内置目录快照（40 个模型，约 210 KB；可被 --catalog 或 TE_MODEL_RECOMMENDER_CATALOG 覆盖）
└── tests/
    ├── base.py                    # unittest 基类 CatalogTestCase（加载快照、断言辅助）
    ├── test_catalog.py            # 快照覆盖与完整性
    ├── test_intent.py             # 中英文意图、硬负例、约束
    ├── test_recommend.py          # 推荐行为、硬过滤、降级、稳定性、理由真实性、可达性
    └── test_cli.py                # CLI 冒烟 + mock te 验证 catalog refresh（含 inspect 失败路径）
```

模块依赖是单向的：`intent`（不依赖任何内部模块）← `engine`（依赖 `catalog`、`intent`，惰性 import `reasons`）← `reasons`（依赖 `catalog`、`intent`）；`catalog_refresh` 只依赖 `catalog` 的 `DEFAULT_CATALOG_PATH`；`cli` 负责参数解析与打印，核心逻辑全部在 `engine.recommend` / `catalog_refresh.refresh_catalog`，因此既能子进程调用也能当库函数 import。

### 5. 典型示例（推荐结果）

| prompt | 输出域 / 任务 | 推荐（top-1，分数） | 理由摘要 |
| --- | --- | --- | --- |
| 写一段 Python 代码，帮我 debug 这个报错，支持工具调用的 agent | text / coding | `deepseek/deepseek-v4.1-flash` — 6.39 | 针对代码/编程 / 工具调用需求；上下文 1.05M；支持 tool calling；适配 5 种 coding agent；最大输出 393k tokens；$0.049/1M tokens（低价档） |
| 用长上下文模型总结这份 100 页的 PDF，需要 1M 上下文 | text / multimodal_understanding | `anthropic/claude-haiku-5-5` — 5.97 | 针对长上下文 / 文档输入需求；上下文 1M；支持 file 文档输入；$0.21/1M tokens |
| 分析这张图片里有什么，读这份 PDF 并总结 | text / multimodal_understanding | `anthropic/claude-haiku-5-5` — 5.97 | 针对图片理解 / 文档输入需求；上下文 1M；支持图片输入；支持 file 文档输入 |
| 设计一张 4K 竖版海报，主题是新品发布会 | image / text2image | `openai/gpt-image-2.6-flare` — 5.50 | 针对 4K / 9:16 需求；支持文生图；原生支持 4K；支持 9:16 比例；透明背景；png/jpeg/webp/gif |
| 把这张图的背景换成海滩 | image / image2image | `google/nano-banana-3` — 5.55 | 针对基于参考图改图需求；支持图生图/改图；共支持 9 种图像任务（…） |
| 生成一个 9:16 竖屏口播视频，30 秒，带配音 | video / text2video | `bytedance/seedance-2-5` — 6.23 | 30 秒落在 4–30 秒范围；支持 9:16 比例；支持原生音频生成；另支持 5 种任务 |
| 生成一段 4s 的首尾帧过渡视频，从春天到冬天 | video / first_last_frame | `bytedance/seedance-2-5` — 6.00 | 支持首尾帧（first_last_frame）；4 秒落在 4–30 秒范围 |
| 参考这段视频，生成一个同样风格的视频 | video / reference2video | `bytedance/seedance-2-5` — 5.72 | 支持参考生视频（reference2video） |
| 把这段视频延长到 10 秒 | video / videoextend | `bytedance/seedance-2-5` — 6.00 | 支持视频延长（videoextend）；10 秒落在 4–30 秒范围 |
| 用这段文字做一段 TTS 配音，中文女声 | audio / tts | `elevenlabs/eleven-v4` — 5.58 | 支持文字转语音；多语言合成；2 个渠道商 |
| 做一个 RAG 知识库，需要文本向量和语义检索 | embedding | `openai/text-embedding-3-small` — 5.53 | 向量嵌入；协议 openai_embeddings；$0.016/1M tokens（低价档），适合大规模索引 |
| 帮我写一个视频脚本，分镜文案，30 秒（硬负例） | text / writing | `deepseek/deepseek-v4.1-flash` — 6.02 | 上下文窗口 1.05M；$0.049/1M tokens（低价档）；2 个渠道商 |
| 写一个海报文案，广告语，要有冲击力（硬负例） | text / writing | `deepseek/deepseek-v4.1-flash` — 6.02 | 同上（不推荐图像模型） |

需要放宽约束的例子（`relaxed_constraints` 非空，返回不空）：`生成一段首尾帧视频，时长 45 秒，分辨率 8K，比例 21:9` → 返回 `bytedance/seedance-2-5`（5.21）等首尾帧模型，并在 `relaxed_constraints` 标记 `aspect_ratio 7:3 not offered by the candidate ops (1)`、`duration 45s exceeds/unsupported by the candidate ops (1)`、`resolution 8k not offered by the candidate ops (3)`。

### 6. 局限性、扩展点

**局限**

- **规则式意图识别**：关键词计分 + 正则，对长句/口语化/多意图混合 prompt 可能误判（例如“先写脚本再生成视频”只会取一个主输出域，倾向得分更高者）；多输出需求（同时文生图和文生视频）不会同时返回两个域。→ 后续可叠加小的文本分类器，或让上游显式传 `output_modality` / `task`（`recommend` 也接受自定义 `Catalog`，可直接绕过解析）。
- **价格先验**：视频/图像多为 `formula` / `token_media` 计价，快照里没有单一数字，只能落到价档先验；token 价只在本次候选池内做对数归一化，跨域不可比。
- **“显式提及”的权重较高**（text 0.18 / video 0.22 等）：用户点名模型时它会显著抬高排序；这是有意设计，但冲突场景（点名了不满足硬约束的模型）下该模型会被归入“需放宽”组排在合规模型之后。
- **目录快照是时点数据**：TE 新增/下线模型需要 `catalog refresh`；测试里的 40 个模型与五个域计数是快照断言，目录数量变化时需同步更新 `tests/test_catalog.py`。
- **`--top-k` 上限 10**：`recommend` 内部 clamp 到 1–10（超过取 10，小于 1 取 1）。
- **`catalog refresh` 依赖 `te` CLI 可用**（`--te-bin` / `TE_BIN` / 默认路径 / `PATH`）；inspect 失败的模型会被保留但缺 `providers/generation`，只能参与“知道输出域但缺参数”的过滤与排序。

**扩展点**

- **新增输出域或任务**：在 `catalog.OUTPUT_DOMAINS`、`engine.WEIGHTS`、`engine._filter_*` / `_score_model` / `_op_candidates`、`reasons.build_reason` 里补一项；`intent` 的关键词表与 `_detect_task` 增加对应词即可。快照里的 op 名是数据驱动，新增 op 不需要改 `catalog.py` 的校验逻辑（只有任务到 op 的映射需要补）。
- **新增模型 / 刷新后重跑测试**：`python3 -m te_model_recommender catalog refresh` 后 `python3 -m unittest discover -s tests -v`；若 TE 模型总数或五域计数发生变化，同步更新 `tests/test_catalog.py` 中的期望值。
- **调整排序**：只需改 `engine.WEIGHTS` 或对应 `_*_capability` / `_pref_score` / `_quality_score`；要新增信号就在 `_score_model` 的 `breakdown` 里加一项并给各域一个权重。
- **自定义目录 / 离线替换**：`recommend --catalog PATH` 或环境变量 `TE_MODEL_RECOMMENDER_CATALOG`；也可以 `te_model_recommender.catalog.Catalog(payload)` 构造内存目录后调用 `engine.recommend(prompt, catalog, top_k)`。
- **作为 TE 插件 / API 接入而不改 backend**：`recommend --json` 的输出契约（`prompt / intent / catalog_size / recommendations[] / relaxed_constraints`）可直接被 TE 的“模型选择”页或网关以子进程 / HTTP 方式调用；也可以把 `te_model_recommender.engine.recommend` 作为库函数嵌入现有 Python 服务，在服务启动/定时任务里 `catalog refresh` 更新 `data/catalog.json`，无需改 TE backend 或数据库。
- **后续可选**：给 `recommend` 增加 `--output-modality/--task` 显式覆盖参数（`intent.py` 已有 `Intent` dataclass，可在 `parse_intent` 后覆盖字段）；把 `intent.confidence` 用于“低置信时返回多域混合候选”。
- 无网络安装时直接 `python3 -m te_model_recommender` 即可；`pip install .` 只是提供 `te-model-recommend` 入口；仓库不发布到个人仓库以外，也不在外部评论。

## 内置目录快照

`te_model_recommender/data/catalog.json`（约 210 KB）包含 40 个模型的精简元数据：

`slug / display_name / vendor / summary / description / input_modalities / output_modalities / released_at / provider_count / providers[]（slug/is_default/pricing_mode/pricing_detail/badges/context_length/supported_protocols）/ generation.op_task_types{}（每个 op 的 params 规格：name/type/required/allowed/min/max/default/is_media/comment，以及 output 规格与 constraints）`

以及文本模型字段 `context_length / max_output_tokens / supports_tool_calling / supports_reasoning / supports_streaming / supported_protocols / recommended_coding_agents`。

`providers[].pricing_detail` 中维度价格表（`rates_usd` 等）做了截断（只保留最便宜/最贵若干条并标注 `rates_usd_truncated`），正常模型的 token 价、图片/视频/语音定价模式均保留。快照不含任何密钥。字段裁剪与失败处理的规则见上文「工作原理 → 1. 数据来源」。

## 刷新目录

```sh
python3 -m te_model_recommender catalog refresh --json
```

内置快照的 live 刷新结果（2026-12-24 拉取；详见第 1 节）：`count=40 / total=40, complete=true, failed_inspects=[]`，`output_modalities: text=19, video=11, image=4, audio=4, embedding=2`，快照约 214 KB。

TE 目录更新后重跑 `catalog refresh` 并重跑测试即可（测试断言当前快照为 40 个模型，若目录数量变化需要同步更新 `tests/test_catalog.py` 中的期望值）。

## 测试

```sh
python3 -m unittest discover -s tests -v
```

共 66 个用例，全部离线（`catalog refresh` 用 mock 的 `te` 脚本验证），覆盖：

- `tests/test_catalog.py`：40 个模型与 5 大输出模态计数、必需字段、快照完整、无密钥、op 元数据保留。
- `tests/test_intent.py`：中英文典型 prompt（代码/调试/Agent、推理/长上下文、多模态理解、文生图 4K 竖版、图生图换背景、文生视频 9:16/30s/配音、首尾帧 4s、参考视频/视频编辑/延长、TTS、RAG/embedding），硬负例（视频脚本/海报文案 → text；分析图片 → text+image 输入），约束（时长/分辨率/比例/偏好/提及模型与厂商）。
- `tests/test_recommend.py`：各域典型 prompt 的推荐结果、硬过滤（首尾帧/时长/分辨率/比例）、无满足时降级不空、排序稳定性与确定性、JSON 结构、理由真实性、每个模型可达（top-10 内）、所有模型不会被永久排除。
- `tests/test_cli.py`：`recommend --json`、`catalog list --json` 冒烟；`catalog refresh` 用 mock `te` 验证（含 inspect 失败时标记不完整但不丢模型）；`--catalog` 指向临时快照可推荐。

## 仓库约定

- 只读 `te` CLI 的免费命令：`te model list ...`、`te model inspect ...`；**不使用** `te model run` / `te plugin run` 等付费命令，不修改 TE 配置或登录状态。
