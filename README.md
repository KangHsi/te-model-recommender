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

## 内置目录快照

`te_model_recommender/data/catalog.json`（约 210 KB）包含 40 个模型的精简元数据：

`slug / display_name / vendor / summary / description / input_modalities / output_modalities / released_at / provider_count / providers[]（slug/is_default/pricing_mode/pricing_detail/badges/context_length/supported_protocols）/ generation.op_task_types{}（每个 op 的 params 规格：name/type/required/allowed/min/max/default/is_media/comment，以及 output 规格与 constraints）`

以及文本模型字段 `context_length / max_output_tokens / supports_tool_calling / supports_reasoning / supports_streaming / supported_protocols / recommended_coding_agents`。

`providers[].pricing_detail` 中维度价格表（`rates_usd` 等）做了截断（只保留最便宜/最贵若干条并标注 `rates_usd_truncated`），正常模型的 token 价、图片/视频/语音定价模式均保留。快照不含任何密钥。

## 设计

模块划分（`te_model_recommender/`）：

| 模块 | 职责 |
| --- | --- |
| `intent.py` | 中英文意图/约束识别（规则引擎，无网络） |
| `catalog.py` | 读取快照、派生元数据（op 参数、时长/分辨率/比例支持、价格、badges 等） |
| `catalog_refresh.py` | 调用免费 TE CLI 生成快照（并发、超时、白名单、失败标记） |
| `engine.py` | 硬过滤 → 打分 → 排序 → 多样性 → 降级 |
| `reasons.py` | 基于真实属性的中文推荐理由 |
| `cli.py` | argparse CLI：`recommend` / `catalog list` / `catalog refresh` |

### 1. 覆盖全部模型

- 启动时从 `catalog.json` 动态读取，不写死数量/清单；新增模型只需 `catalog refresh`。
- 按 `output_modalities` 分到 `text / image / video / audio / embedding` 五大域，每个域内全部模型都在候选池中；任何模型都不会被永久排除（见 `test_every_model_reachable`：每个模型都能在合适 prompt 的 top-10 中出现）。

### 2. 意图识别（中英文）

规则打分选出输出域：`text / image / video / audio / embedding`，并识别任务（coding / agent / reasoning / multimodal_understanding / translation / summarization / writing / general / text2image / image2image / 特化图像 op / text2video / image2video / first_last_frame / reference2video / videoedit / videoextend / tts / voice_clone / embedding）。

- **硬负例**：「帮我写一个视频脚本/分镜文案/海报文案/广告语」→ text（写“关于视频/海报”的文案仍是文本任务）；「分析这张图片/读这份 PDF」→ text 且 `needs_vision_input / needs_file_input`；「把这段文字转成语音」→ audio。
- **约束抽取**：时长（`4s` / `5 秒` / `30 seconds` / `2.5 seconds`）、分辨率（`480p/720p/1080p/4K/1K/2K`）、比例（`9:16` / `16:9` / `1:1` / 竖屏 / 横屏 / 方形）、输入媒体（参考图 / 首帧 / 尾帧 / 首尾帧 / 参考视频 / 参考音频 / 上传图片）、是否要音频/配音（并识别「不要音频」「静音」等否定）、长上下文（`long context` / `100k` / `1M` / 长文档 / 整本书）、偏好（便宜/低成本/性价比 vs 最强/旗舰/高质量 vs fast/低延迟/快）、LLM 能力（tool calling / reasoning / coding）、显式提到的模型名或厂商（如 `GPT-6.2`、`Seedance 2.5`、`Claude Opus 5.5`、`DeepSeek`、`nano banana`）。

### 3. 硬过滤（利用 metadata）

- 按输出模态过滤（embedding 任务只留 embedding 模型）。
- 视频：按任务需要具体 op（`first_last_frame` / `image2video` / `reference2video` / `videoedit` / `videoextend` / `text2video`）过滤；校验 `duration`（`allowed` 或 `min/max`）、`resolution`（`allowed`，以及 Kling 的 `mode=std/pro/4k`）、`aspect_ratio/ratio`（含 `size` 推导）、`generate_audio/audio`。
- 图像：`text2image` / `image2image` / 特化 op（`image_super_resolution`、`image_mask_edit`、`image_layer_decomposition`…）；校验 `resolution`、`aspect_ratio`、`size`。
- 文本：`needs_vision_input` 需 `input_modalities` 含 `image`；`needs_file_input` 需 `file`（或 video/audio 代理）；`long_context` 校验 `context_length >= 请求 tokens`；`tool_calling / reasoning` 校验对应布尔字段。
- **降级不空**：严格过滤后为空时逐级放宽（比例 → 分辨率 → 时长 → 音频/输入媒体 → 全部约束），最终返回该输出域全部候选，并在 `relaxed_constraints` / `notes` 中标记。
- **合规优先**：存在完全满足约束的模型时，它们一律排在需要放宽的模型之前（即使后者分数更高）；没有合规模型时才在放宽池里按约束贴近度排序。

### 4. 排序（确定性、可解释）

每个候选先按 `(合规? 0 : 1, -score, slug)` 排序，同分用 slug 稳定排序，因此输出完全确定。

`score`（0–1，输出 ×10）为以下加权项的线性组合（按输出域权重略有不同）：

- **能力匹配**（text 0.44 / image 0.40 / video 0.34 / audio 0.38 / embedding 0.30）：prompt 的显式需求是否被模型满足（tool calling / reasoning / coding agents / vision / file / context / 时长/分辨率/比例/音频/时长贴近度），以及该模型在该域的相对能力（`recommended_coding_agents` 数量、上下文、op 覆盖度、多语言声明）。
- **价格**（0.15–0.32）：`providers[].pricing_detail` 换算的 `per_million_tokens` 混合价（prompt + 0.3×completion，默认渠道优先），在候选池内按对数尺度归一化（越便宜越高）；非 token 计价模型（formula / rate_card / token_media）给中性分。
- **偏好**：便宜/低成本、fast/低延迟、最强/旗舰/高质量 会通过 `preference` 与 `quality` 项调整（名字含 flash/mini/fast/turbo/haiku 或描述含 fast/low-latency 等）。
- **稳定性先验**（0.05–0.07）：`providers` 数量 + `AUTO_ROUTE` badge。
- **新鲜度**（0.06–0.07）：`released_at` 距今天数分档。
- **显式提及**（0.18–0.22）：prompt 直接点名的模型（或家族前缀，如 `GPT-6.2` → `gpt-6.2-astra/sol`）加权最大；厂商名（`DeepSeek`、`Kling` 等）加权。
- **精确 op**（视频 0.08 / 图像 0.02 / 音频 0.04 / embedding 0.05）：任务对应的 op 存在再加分。

**多样性**：前 `max(3, top_k//2)` 个名额内同一厂商最多 3 个模型（被用户显式点名的模型不受限）；其余名额按分数顺序补齐，保证相关性优先。

### 5. 推荐理由

中文 1 句（分号连接多个 claus），**只使用快照里的真实属性**，不编造能力、不暴露内部 forge 字段：

- 视频：「支持**首尾帧**（first_last_frame）；4 秒诉求落在时长范围 4–30 秒内；另支持 图生视频、参考生视频… 等 6 种任务；2 个渠道商；价档：标准价档」
- 图像：「针对用户的4K / 9:16需求；支持**文生图**（text2image）；原生支持 4K 分辨率；支持 9:16 比例；共支持 2 种图像任务…」
- 文本：「针对用户的代码/编程 / 工具调用需求；上下文窗口 1.05M；支持 tool calling；适配 5 种 coding agent（claude-code, codex, opencode 等）；最大输出 393k tokens；价格 $0.049/1M tokens（低价档）」
- 音频/embedding：文字转语音、多语言合成或低延迟（来自描述）、向量协议、价格档等。

理由会呼应用户约束（时长/分辨率/比例/音频/长上下文/tool calling/coding/低成本等），并在 `test_reason_*` 测试中校验每个被断言的能力都存在于该模型的 catalog 字段中。

## 刷新目录

```sh
python3 -m te_model_recommender catalog refresh --json
```

当前 live 刷新结果（2026-12-24）：`count=40 / total=40, complete=true, failed_inspects=[]`，`output_modalities: text=19, video=11, image=4, audio=4, embedding=2`，快照约 214 KB。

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

## 限制与后续

- **规则式意图识别**：对长句/口语化/多意图混合 prompt 可能误判（例如“先写脚本再生成视频”只会取一个主输出域，倾向得分更高者）；建议后续叠加小的分类模型或让上游显式传 `output_modality` / `task`。
- **价格先验**：视频/图像多为 formula / token_media 计价，快照里没有单一数字，降级为标准价档；token 模型的归一化只在候选池内比较，跨域不可比。
- **目录快照是时点数据**：TE 新增/下线模型需要 `catalog refresh`；`catalog list` 的 `complete` 字段可用于监控。
- **作为 TE 插件 / API 接入而不改 backend**：`recommend --json` 的输出契约（`prompt/intent/catalog_size/recommendations/relaxed_constraints`）可直接被 TE 的“模型选择”页或网关以子进程 / HTTP 方式调用；也可以把 `te_model_recommender.engine.recommend` 作为库函数嵌入现有 Python 服务，在服务启动/定时任务里 `catalog refresh` 更新 `data/catalog.json`，无需改 TE backend 或数据库。
- 无网络安装时直接 `python3 -m te_model_recommender` 即可；`pip install .` 只是提供 `te-model-recommend` 入口。

## 仓库约定

- 只读 `te` CLI 的免费命令：`te model list ...`、`te model inspect ...`；**不使用** `te model run` / `te plugin run` 等付费命令，不修改 TE 配置或登录状态。
- 不在个人仓库以外公开发布或评论。
