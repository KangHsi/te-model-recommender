# 用 AI Agent 一键安装 te-model-recommender

把下面这段 prompt 整段复制给你的 AI 编码 Agent（Claude Code、Codex、Cursor、Gemini CLI 等），它会以非交互方式完成安装、配置检查与一次真实验证，并把用法告诉你。整个过程不需要 root 权限，也不会打印或保存你的 API key。

---

```text
请帮我在这台机器上安装并验证 te-model-recommender（一个根据自然语言 prompt 推荐 TokenEase 模型的命令行工具），全程非交互完成，不要让我逐步确认。

1. 环境检查
   - 运行 `python3 --version`，确认版本 >= 3.9。若不满足，停止并告诉我需要安装 Python 3.9+（或告诉我可用的 python3 路径）。
   - 确认 `git` 可用（用于获取仓库）。

2. 获取代码
   - 如果当前目录已经是 te-model-recommender 仓库（存在 pyproject.toml 和 te_model_recommender/），直接使用它。
   - 否则执行：git clone https://github.com/KangHsi/te-model-recommender.git
     可克隆到 `~/.local/share/te-model-recommender`（或环境变量 TE_MODEL_RECOMMENDER_DIR 指定的目录）。

3. 安装
   - 进入仓库目录，运行：sh install.sh
   - 脚本会创建/复用 `.venv` 并执行 `pip install -e .`（项目没有第三方运行时依赖），然后自动验证 `.venv/bin/te-model-recommend --help` 和 `catalog list`。
   - 如果 shell 不支持直接执行，可用 `sh install.sh`；也可以不安装，直接在仓库目录用 `python3 -m te_model_recommender` 运行。
   - 如果 `pip install -e .` 因网络失败，告诉我错误并建议重试或改用 `python3 -m te_model_recommender` 免安装方式。

3b. （可选）安装 TokenEase `te` CLI
   - `te model list` / `te model inspect` 是免费只读命令，不需要 TE 账号、API key 或任何仓库权限。
   - 运行 `command -v te`（或检查 `~/.local/bin/te`、环境变量 TE_BIN）。如果已有 `te`：记下路径，自动目录更新可用。
   - 如果没有：可以运行公开安装命令 `curl -fsSL https://dev.tokenease.ai/install.sh | sh`（默认安装到 `~/.local/bin`，包含 `te` 命令）；如果安装失败或我不想装，也完全可以——`recommend` 会在没有 `te` 时自动跳过目录更新、继续使用内置快照，不影响使用。

4. 配置我自己的 LLM（OpenAI-compatible 端点）
   - 先检查我当前 shell 是否已设置：RECOMMENDER_LLM_API_KEY / RECOMMENDER_LLM_BASE_URL / RECOMMENDER_LLM_MODEL / RECOMMENDER_LLM_REASONING_EFFORT（或 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL / OPENAI_REASONING_EFFORT）。
     只检查是否存在，不要把 key 的值打印出来、写入文件或提交到 git。
   - 如果已有配置：直接使用。
   - 如果没有：向我询问以下信息（可以只回答 API key，其余用默认值）：
       * API key（必填）
       * base URL（可选，默认 https://api.openai.com/v1；任何 OpenAI-compatible 服务都可以，如 Azure 兼容网关、本地 vLLM/Ollama）
       * model（可选，默认 gpt-4o-mini）
       * reasoning effort（可选，low / medium / high；默认不发送该字段）
     然后以 `export RECOMMENDER_LLM_API_KEY=...` 的方式在当前会话设置，并告诉我以后要在 shell 启动文件（如 ~/.zshrc / ~/.bashrc）中自行持久化 —— 请不要把 key 写进仓库或任何提交。
   - 如果我暂时不想用真实 LLM，可以跳过真实验证并告诉我如何手动运行。

5. 验收
   - 运行：`.venv/bin/te-model-recommend catalog list --json` 确认 catalog_size 为 47（text 19 / image 7 / video 14 / audio 4 / embedding 2 / file 1）。注意 `catalog list` 是只读的，显示当前生效快照（用户缓存优先，否则内置快照），不会触发联网更新检查。
   - 运行一次示例（使用我配置的 LLM）：
       .venv/bin/te-model-recommend recommend "写一段 Python 代码，帮我 debug 这个报错" --top-k 3 --json
     把返回的各条 slug、score、reason 摘要（前 3 条即可）、catalog_update 的简短状态（updated / up_to_date / disabled / te_unavailable 等）和是否成功告诉我。
   - 说明：每次 `recommend` 默认会先用本机 `te` CLI 的免费只读 `te model list` 检查 TE 目录是否有更新（fail-open：`te` 缺失、超时或离线时自动跳过，推荐不受影响）；发现变化时用 `te model inspect` 刷新并写入用户缓存 `~/.cache/te-model-recommender/catalog.json`（遵循 XDG_CACHE_HOME，可用 TE_MODEL_RECOMMENDER_CACHE_DIR 覆盖）。可用 `--no-auto-update` 或 `RECOMMENDER_AUTO_UPDATE=0` 关闭；显式 `--catalog PATH` 时默认跳过。如果 stderr 出现 `note:` 提示是正常现象，不要当成失败。
   - 如果报 `No LLM API key configured`，说明 key 没有在当前会话生效，请提醒我并给出需要设置的变量名。
   - 如果报 HTTP 错误或超时，把错误信息原样告诉我，并检查 base URL / model / key 是否正确。

6. 汇报
   - 告诉我：仓库路径、使用的命令前缀（`.venv/bin/te-model-recommend` 或 `python3 -m te_model_recommender`）、catalog 模型数（47）、是否检测到 `te` 与目录是否已更新、示例推荐的前 3 条结果、以及用法：
       recommend "<prompt>" [--top-k 3] [--json] [--no-auto-update]
       catalog list [--json]
       catalog refresh
   - 提醒我：`recommend` 会把 prompt 发给我配置的 LLM 端点；不要发送机密内容；目录检查与 `catalog refresh` 只用本机 `te` CLI 的免费只读命令，不需要 TE 账号或 API key。
```

---

## Agent 的验收检查清单

安装完成后，Agent 应确认：

- [ ] `python3 --version` 为 3.9 或更高
- [ ] 仓库存在且包含 `pyproject.toml` 与 `te_model_recommender/`
- [ ] `install.sh` 执行成功（退出码 0）；或已确认 `python3 -m te_model_recommender` 可直接运行
- [ ] `.venv/bin/te-model-recommend --help`（或 `python3 -m te_model_recommender --help`）正常输出
- [ ] `catalog list --json` 的 `catalog_size` 为 47，六模态计数为 `text=19, image=7, video=14, audio=4, embedding=2, file=1`
- [ ] `recommend "..." --top-k 3 --json` 返回 1–3 条 `recommendations`，每条含 `rank / slug / display_name / vendor / output_modalities / score / reason`，且 `score` 在 0–10 之间、按降序排列；`catalog_update` 字段存在且 `reason` 合理（`up_to_date` / `updated` / `disabled` / `explicit_catalog` / `te_unavailable` / `live_check_failed` / `refresh_failed` 之一）
- [ ] 输出中不出现 API key 的明文

## 常见问题

**Q: 没有 Python 或版本低于 3.9？**
安装 Python 3.9+（`python.org`、Homebrew、系统包管理器均可），或用 `PYTHON=/path/to/python3 sh install.sh` 指定解释器。

**Q: `pip install -e .` 因网络/离线失败，或旧版 pip 报 `editable mode currently requires a setuptools-based build`？**
项目没有任何第三方运行时依赖，可以直接在仓库目录运行 `python3 -m te_model_recommender COMMAND`，无需安装。`install.sh` 会在首次安装失败时自动尝试升级 venv 内的 pip 并重试；仍失败会自动回退到 `python3 -m te_model_recommender` 方式并给出提示。

**Q: `No LLM API key configured`？**
设置 `RECOMMENDER_LLM_API_KEY`（或 `OPENAI_API_KEY`），或在命令行传 `--llm-api-key`；也可以检查 key 只在当前命令的 shell 中生效（`export` 后同一 shell 运行）。

**Q: 想用自己的网关 / 本地模型？**
任何 OpenAI-compatible 服务都可以：`export RECOMMENDER_LLM_BASE_URL=http://localhost:8000/v1`、`export RECOMMENDER_LLM_MODEL=my-model`、`export RECOMMENDER_LLM_API_KEY=...`（本地服务可随意填一个非空值）。也可以逐次传 `--llm-base-url/--llm-model/--llm-api-key`。

**Q: 想调整模型推理强度？**
设置 `RECOMMENDER_LLM_REASONING_EFFORT=low|medium|high`，或逐次传 `--llm-reasoning-effort high`（会以 OpenAI-compatible 的 `reasoning_effort` 字段发送；不设置时不发送该字段）。

**Q: 为什么每次 `recommend` 前会多一次联网检查？**
默认开启的自动更新检查：用本机 `te` CLI 的免费只读 `te model list` 比较目录快照，发现变化时自动 refresh 并写入用户缓存（`~/.cache/te-model-recommender/catalog.json`，遵循 XDG_CACHE_HOME，可用 `TE_MODEL_RECOMMENDER_CACHE_DIR` 覆盖）。它不需要 TE 账号、API key 或任何仓库权限，只读模型目录、不发送你的 prompt、不读取密钥。`te` 缺失/超时/离线时自动跳过（fail-open），推荐照常进行。用 `--no-auto-update` 或 `RECOMMENDER_AUTO_UPDATE=0` 可关闭；显式 `--catalog PATH` 时默认跳过。

**Q: 没有 `te` CLI 怎么办？**
自动更新会跳过（stderr 一句提示），`catalog list` 和 `recommend` 仍使用内置的 47 模型快照正常工作。想要目录更新可以安装公开的 `te` CLI：`curl -fsSL https://dev.tokenease.ai/install.sh | sh`；或用 `--te-bin /path/to/te` / `TE_BIN` 指定路径。也可以在有 `te` 的机器上 `catalog refresh --output ~/.cache/te-model-recommender/catalog.json` 后把文件拷到缓存路径。

**Q: `catalog refresh` 报找不到 `te`？**
刷新目录快照需要本机安装 TokenEase CLI（`te`）。用 `--te-bin /path/to/te` 或环境变量 `TE_BIN` 指定路径。`catalog list` 和 `recommend` 不依赖 `te` 也能用——只读当前快照（内置 47 模型或用户缓存）。

**Q: `git clone` 失败？**
检查网络或代理；也可以手动下载仓库 zip 解压后，在目录里直接运行 `sh install.sh` 或 `python3 -m te_model_recommender`。

**Q: 我想验证但不调用真实 LLM？**
直接运行 `catalog list --json` 即可确认目录与安装；`recommend` 需要你配置的 LLM 端点，工具不内置任何模型调用。
