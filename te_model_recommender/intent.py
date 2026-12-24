"""Rule-based bilingual (Chinese / English) intent parser.

The parser turns a free-form prompt into a structured ``Intent``:

* output domain: ``text | image | video | audio | embedding``
* task type (e.g. ``coding``, ``text2video``, ``first_last_frame``, ``tts``)
* constraints: duration, resolution, aspect ratio, input media, audio, long
  context, preferences (cost / quality / speed), LLM capabilities (tool
  calling / reasoning / coding), explicitly mentioned model / vendor names.

It is deliberately deterministic and dependency-free so results are stable
and unit-testable without a network.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Keyword tables (checked against lower-cased prompt)
# ---------------------------------------------------------------------------

TEXT_STRONG = [
    "写代码", "代码", "编程", "调试", "debug", "bug", "报错", "函数", "接口", "算法",
    "重构", "单元测试", "写个脚本", "python", "javascript", "typescript", "golang",
    "sql", "react", "前端", "后端", "程序", "api", "agent", "智能体", "工具调用",
    "function calling", "tool calling", "tool use", "mcp", "调用工具", "推理", "reasoning",
    "逻辑推理", "数学", "解题", "证明", "翻译", "总结", "摘要", "改写", "润色", "文案",
    "写信", "邮件", "论文", "报告", "问答", "解释", "科普", "学习", "面试", "口诀",
    "分析", "解读", "文档", "pdf", "表格", "excel", "简历", "计划", "方案",
    "分镜", "广告语", "slogan", "标题", "命名", "文案", "写一篇", "写一段", "写一个",
    "帮我写", "生成一篇", "chat", "聊天", "对话", "助教", "客服", "法律", "合同",
    "长上下文", "long context", "长文档", "100k", "1m", "读这份", "读取",
    "code", "coding", "refactor", "unit test", "sql", "explain", "summarize",
    "translate", "essay", "email", "write a", "script for", "video script",
    "storyboard", "poster copy", "copywriting", "slogan", "outline", "blog",
    "reasoning", "math", "agent", "tool calling", "function calling",
]

TEXT_WEAK = [
    "prompt", "提示词", "介绍", "说明", "建议", "比较", "对比", "分析一下", "帮我看",
    "写", "输出", "回答", "问", "how to", "what is", "why", "explain",
    "describe", "write", "draft", "review", "summary", "analyze",
]

IMAGE_STRONG = [
    "文生图", "图生图", "生成图片", "生成一张图", "生成一张图片", "生成海报", "做一张海报",
    "海报", "插画", "logo", "标志", "banner", "封面图", "封面", "壁纸", "头像",
    "贴纸", "图标", "icon", "产品图", "商品图", "改图", "修图", "换背景", "替换背景",
    "抠图", "扩图", "重绘", "图片编辑", "编辑图片", "画一张", "画个", "画一幅",
    "绘制", "设计一张", "视觉设计", "配图", "素材图", "信息图", "infographic",
    "text2image", "image2image", "image generation", "generate an image",
    "generate a picture", "generate image", "draw an image", "draw a", "illustration",
    "poster", "logo", "banner", "thumbnail", "sticker", "wallpaper", "avatar",
    "edit the image", "edit this image", "remove background", "change background",
    "replace the background", "upscale", "super resolution", "img2img", "txt2img",
    "svg", "image edit", "inpaint", "outpaint", "layer decomposition", "matting",
    "换背景", "背景换成", "背景换", "换掉背景", "去掉背景", "改一下图", "改图", "修图",
    "画图", "画一张图", "画一幅", "生图", "图片生成", "作图", "做图", "出图", "美图",
    "生成图", "生成一张图", "图片", "合成一张", "合成图片", "合成图", "透明背景", "抠图",
    "4k图", "4k 图", "图，", "图,", "一张图", "一张图片", 
    "把这张图", "把图片", "把这张图片", "把这张照片", "图片的背景", "图片背景",
]

VIDEO_STRONG = [
    "文生视频", "图生视频", "生成视频", "生成一段视频", "做一段视频", "做个视频",
    "视频生成", "拍一段", "生成短片", "短片", "短视频", "首尾帧", "首帧", "尾帧",
    "首帧图", "尾帧图", "参考视频", "视频编辑", "编辑视频", "视频延长", "延长视频", "做编辑", "视频做编辑", "加一个转场",
    "视频续写", "续写视频", "口播", "口播视频", "配音视频", "视频素材", "做编辑", "加一个转场",
    "动画视频", "动态视频", "生成动画", "text2video", "image2video", "img2vid",
    "reference2video", "first and last frame", "first-last frame", "first_last_frame",
    "video generation", "generate a video", "generate video", "text to video",
    "second video", "s video", "video at ", "a video of", "video clip",
    "image to video", "video edit", "edit the video", "extend the video",
    "video extension", "video extend", "storyboard video", "clip", "shoot a",
    "cinematic video", "aerial shot", "drone shot", "timelapse", "music video",
    "短视频配音", "数字人口播", "视频脚本", "视频文案",
]

AUDIO_STRONG = [
    "文字转语音", "文本转语音", "转成语音", "转为语音", "转换成语音", "语音合成",
    "朗读", "配音", "旁白", "播音", "念出来", "读出来", "tts", "text to speech",
    "text-to-speech", "speech synthesis", "voiceover", "voice over", "narrate",
    "narration", "read aloud", "朗读一下", "音频合成", "人声", "音色",
    "voice clone", "声音克隆", "克隆声音", "克隆音色", "语音克隆",
    "朗读一下", "配音一下", "语音", "合成语音", "读一下", "播报", "有声书", "speak", "voice", "tts",
]

EMBEDDING_STRONG = [
    "embedding", "embeddings", "向量", "嵌入", "语义检索", "语义搜索", "向量检索",
    "向量数据库", "rag", "检索增强", "知识库检索", "相似度", "相似检索", "召回",
    "索引", "vector", "vector search", "semantic search", "similarity search",
    "nearest neighbor", "knn", "faiss", "milvus", "chroma", "pgvector", "text embedding",
    "文本向量", "向量化", "dense retrieval", "retrieval augmented", "rerank",
]

# Hard negatives: writing "about" a video/poster is still a text task.
HARD_NEGATIVE_TEXT = [
    "视频脚本", "分镜文案", "分镜脚本", "海报文案", "广告语", "广告文案", "文案",
    "标题", "slogan", "storyboard", "video script", "poster copy",
    "copy for", "copywriting", "ad copy", "outline", "提纲", "方案",
]

# Multi-modal understanding (text output, media input)
MULTIMODAL_INPUT = [
    "这张图片", "这张图", "图片里", "图中", "图上", "截图", "照片", "这个图",
    "这些图片", "多张图", "这张照片", "读这份", "这个pdf", "这份pdf", "pdf",
    "文档里", "表格里", "附件", "上传的", "这份文件", "这个文件", "视频里",
    "这段视频", "这个视频", "这段音频", "录音", "看图", "识图", "图片描述",
    "describe this image", "what is in this image", "this image", "the image",
    "this picture", "read this pdf", "this pdf", "this document", "the document",
    "this screenshot", "uploaded file", "attachment", "this video", "the video",
    "this audio", "transcribe", "ocr", "图像理解", "多模态理解", "视觉理解",
]

LONG_CONTEXT = [
    "长上下文", "long context", "long-context", "长文档", "超长文本", "整本书",
    "一本小说", "长文", "上下文很长", "大文件", "整份文档", "全部文档",
    "100k", "200k", "128k", "256k", "512k", "1m", "1 million", "百万上下文",
    "百万 token", "million tokens", "长篇小说", "整份代码库", "整个代码库",
    "whole codebase", "entire codebase", "long document", "large context",
]

CHEAP = [
    "便宜", "低成本", "省钱", "性价比", "经济", "廉价", "预算有限", "低成本方案",
    "实惠", "划算", "低成本", "价格低", "低价", "cheap", "cheaper", "cost-effective",
    "budget", "low cost", "low-cost", "economy", "affordable", "inexpensive",
]

FAST = [
    "快", "快速", "低延迟", "实时", "秒回", "响应快", "速度", "高速", "尽快",
    "fast", "quick", "quickly", "low latency", "low-latency", "real-time", "realtime",
    "speed", "speedy", "rapid", "turbo", "flash",
]

PREMIUM = [
    "最强", "旗舰", "高质量", "高质量", "高保真", "顶级", "最好", "专业级", "pro",
    "高端", "精品", "最高质量", "极致", "电影级", "影院级", "大片", "质感", "精细",
    "best", "flagship", "highest quality", "high quality", "high-quality", "premium",
    "top tier", "top-tier", "state of the art", "sota", "professional", "cinematic",
    "high-fidelity", "high fidelity", "ultra", "max quality", "top quality",
]

CODING = [
    "代码", "编程", "调试", "debug", "bug", "报错", "函数", "接口", "算法", "重构",
    "单元测试", "写个脚本", "python", "javascript", "typescript", "golang",
    "sql", "react", "前端", "后端", "程序", "api", "code", "coding", "refactor",
    "unit test", "software engineering", "debugging", "programming", "implement",
    "代码生成", "代码补全", "code review", "代码审查", "程序开发", "开发一个",
    "写一个函数", "写一个类", "写一个程序", "写个程序", "写个函数",
]

TOOL = [
    "agent", "智能体", "工具调用", "function calling", "tool calling", "tool use",
    "tool-use", "mcp", "调用工具", "工具使用", "function call", "function-call",
    "多步任务", "自动化流程", "workflow", "编排", "调用外部工具", "插件调用",
]

REASONING = [
    "推理", "reasoning", "思考", "逻辑推理", "数学", "解题", "证明", "thinking",
    "深度思考", "复杂推理", "思维链", "chain of thought", "chain-of-thought",
    "难题", "奥数", "谜题", "puzzle", "数学题", "逻辑题", "多步推理",
]

VISION = [
    "图片", "图像", "照片", "截图", "看图", "识图", "图里", "图片里", "图像理解",
    "视觉理解", "视觉", "image", "picture", "photo", "screenshot", "vision",
    "multimodal", "多模态", "看图说话", "图片描述",
]

FILE = [
    "pdf", "文档", "文件", "表格", "excel", "csv", "word", "ppt", "附件", "合同",
    "document", "file", "attachment", "spreadsheet",
]

# ---------------------------------------------------------------------------
# Regexes for numeric constraints
# ---------------------------------------------------------------------------

_RE_DURATION = re.compile(
    r"(?<![a-z0-9.])(\d+(?:\.\d+)?)\s*(?:seconds|second|secs|sec|秒钟|秒|s(?![a-z]))",
    re.IGNORECASE,
)
_RE_DURATION_CN = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*秒")
_RE_RESOLUTION = re.compile(
    r"(?:(?<![a-z0-9])(\d{3,4}p)(?![a-z0-9])|(?<![a-z0-9])(4k|8k|2k|1k)(?![a-z0-9]))", re.IGNORECASE
)
_RE_RATIO = re.compile(r"(?<![\w])(\d{1,2})\s*[:：]\s*(\d{1,2})(?![\w])")
_RE_SIZE = re.compile(r"(?<![\w])(\d{3,4})\s*[x×]\s*(\d{3,4})(?![\w])", re.IGNORECASE)

_RATIO_WORDS = {
    "竖屏": "9:16", "竖版": "9:16", "竖构图": "9:16", "竖视频": "9:16",
    "portrait": "9:16", "vertical": "9:16",
    "横屏": "16:9", "横版": "16:9", "横构图": "16:9", "宽屏": "16:9",
    "landscape": "16:9", "widescreen": "16:9",
    "方形": "1:1", "正方形": "1:1", "方图": "1:1", "square": "1:1",
    "电影宽银幕": "21:9", "宽银幕": "21:9", "cinematic": "21:9",
}


@dataclass
class Intent:
    output_modality: str = "text"
    task: str = "general"
    confidence: float = 0.5
    duration_seconds: Optional[float] = None
    resolution: Optional[str] = None
    aspect_ratio: Optional[str] = None
    input_media: List[str] = field(default_factory=list)
    needs_audio: bool = False
    long_context: bool = False
    long_context_tokens: Optional[int] = None
    preference_cost: bool = False
    preference_speed: bool = False
    preference_quality: bool = False
    needs_tool_calling: bool = False
    needs_reasoning: bool = False
    needs_coding: bool = False
    needs_vision_input: bool = False
    needs_file_input: bool = False
    mentioned_models: List[str] = field(default_factory=list)
    mentioned_vendors: List[str] = field(default_factory=list)
    score_breakdown: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # drop empty optional noise but keep the stable shape
        return d


def _norm_ratio_str(a: str, b: str) -> str:
    from math import gcd

    x, y = int(a), int(b)
    g = gcd(x, y) or 1
    return "%d:%d" % (x // g, y // g)


def _find_long_context_tokens(text: str) -> Optional[int]:
    t = text.lower()
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(k|m)(?![a-z])", t):
        try:
            n = float(m.group(1))
        except ValueError:
            continue
        unit = m.group(2)
        # ignore aspect-ratio-like patterns
        ctx = t[max(0, m.start() - 12): m.end() + 12]
        ctx_ok = re.search(r"context|上下文|token|window|长|百万|million|txt|文本|文档|document", ctx)
        if ctx_ok or (unit == "m" and n >= 1):
            if re.search(r"\d+\s*[:：]\s*\d+|\d+\s*x\s*\d+", ctx) and unit == "k" and n < 64:
                continue
            tokens = int(n * (1_000_000 if unit == "m" else 1_000))
            if tokens >= 32_000:
                return tokens
    if "百万" in t or "million" in t:
        return 1_000_000
    return None


def _extract_constraints(text: str) -> Dict[str, Any]:
    t = text.lower()
    out: Dict[str, Any] = {
        "duration_seconds": None,
        "resolution": None,
        "aspect_ratio": None,
        "input_media": [],
        "needs_audio": False,
        "audio_explicit": False,
        "long_context": False,
        "long_context_tokens": None,
    }

    # --- duration
    m = _RE_DURATION.search(t) or _RE_DURATION_CN.search(t)
    if m:
        try:
            dur = float(m.group(1))
            if 0 < dur <= 3600:
                out["duration_seconds"] = dur if dur != int(dur) else int(dur)
        except ValueError:
            pass

    # --- resolution
    m = _RE_RESOLUTION.search(t)
    if m:
        out["resolution"] = (m.group(1) or m.group(2)).lower()

    # --- aspect ratio: explicit W:H then words
    m = _RE_RATIO.search(t)
    if m and 1 <= int(m.group(1)) <= 50 and 1 <= int(m.group(2)) <= 50:
        out["aspect_ratio"] = _norm_ratio_str(m.group(1), m.group(2))
    if out["aspect_ratio"] is None:
        for word, ratio in _RATIO_WORDS.items():
            if word in t:
                # avoid treating generic "cinematic" as 21:9 unless video/image
                if word == "cinematic" and not any(
                    k in t for k in ("video", "视频", "image", "图片", "poster", "海报")
                ):
                    continue
                out["aspect_ratio"] = ratio
                break
    if out["aspect_ratio"] is None:
        m = _RE_SIZE.search(t)
        if m and re.search(r"(?:尺寸|分辨率|size|resolution|px|像素)", t):
            out["aspect_ratio"] = _norm_ratio_str(m.group(1), m.group(2))

    # --- input media
    media: List[str] = out["input_media"]
    if any(k in t for k in ("首尾帧", "首帧和尾帧", "首帧与尾帧", "first and last frame", "first_last_frame", "first-last frame", "first and last frames")):
        media.extend(["first_frame", "last_frame"])
    else:
        if any(k in t for k in ("首帧", "第一帧", "起始帧", "first frame", "starting frame")):
            media.append("first_frame")
        if any(k in t for k in ("尾帧", "最后一帧", "结束帧", "last frame", "ending frame", "final frame")):
            media.append("last_frame")
    if any(k in t for k in ("参考视频", "reference video", "video reference", "参考一段视频")):
        media.append("video")
    if any(k in t for k in ("参考音频", "参考声音", "音频参考", "reference audio", "audio reference")):
        media.append("audio")
    if any(k in t for k in ("参考图", "参考图片", "参考图片", "reference image", "reference images", "图像参考")):
        media.append("image")
    if any(k in t for k in ("两张图", "多张图", "多图", "多个参考图", "several images", "multiple images", "two images")):
        if "image" not in media:
            media.append("image")
        media.append("multi_image")
    if any(k in t for k in ("上传图片", "上传的图片", "上传一张", "这张图片", "这张图", "这张照片", "这个图片", "图片编辑", "改图", "修图", "换背景", "替换背景", "抠图", "图生图", "image to image", "image2image", "img2img", "edit this image", "edit the image", "图转图", "图修", "编辑图片", "改一下图", "把图")):
        if "image" not in media:
            media.append("image")
    if any(k in t for k in ("参考视频", "视频参考", "基于这段视频", "基于这个视频", "视频编辑", "编辑视频", "视频延长", "延长视频", "视频续写", "延长", "视频时长延长", "video edit", "edit the video", "extend the video", "video extension", "video extend", "这段视频", "这个视频")):
        if "video" not in media:
            media.append("video")
    if any(k in t for k in ("参考音频", "音频参考", "基于这段音频", "这段音频", "这个音频", "audio reference", "reference audio", "这段录音")):
        if "audio" not in media:
            media.append("audio")
    if any(k in t for k in ("视频转图", "视频截图", "video to image", "video2image", "提取视频帧", "做编辑", "加一个转场")):
        if "video" not in media:
            media.append("video")
    # dedupe preserving order
    seen = set()
    out["input_media"] = [x for x in media if not (x in seen or seen.add(x))]

    # --- audio generation
    if any(k in t for k in ("不要音频", "无音频", "静音", "无需音频", "不需要音频", "without audio", "no audio", "mute", "silent", "不要声音", "不带声音", "关闭音频")):
        out["needs_audio"] = False
    elif any(k in t for k in ("原生音频", "同步音频", "带音频", "有音频", "加音频", "生成音频", "配音", "声音", "音频", "对白", "台词", "旁白", "口播", "有声", "audio", "sound", "native audio", "with sound", "narrat", "voiceover")):
        out["needs_audio"] = True
    out["audio_explicit"] = any(k in t for k in ("音频", "声音", "配音", "audio", "sound", "有声", "旁白", "对白", "台词", "原生音频", "同步音频"))
    # TTS-style prompts must not imply video audio generation
    # (handled by output modality downstream)

    # --- long context
    tokens = _find_long_context_tokens(t)
    if tokens:
        out["long_context"] = True
        out["long_context_tokens"] = tokens
    elif any(k in t for k in LONG_CONTEXT):
        out["long_context"] = True
        if out["long_context_tokens"] is None:
            out["long_context_tokens"] = 200_000

    return out


def _count(text: str, words: List[str]) -> int:
    return sum(1 for w in words if w in text)


def _detect_modality(t: str) -> Tuple[str, Dict[str, float]]:
    scores = {
        "text": 0.0,
        "image": 0.0,
        "video": 0.0,
        "audio": 0.0,
        "embedding": 0.0,
    }
    scores["text"] += 2.0 * _count(t, TEXT_STRONG) + 0.5 * _count(t, TEXT_WEAK)
    scores["image"] += 3.0 * _count(t, IMAGE_STRONG)
    scores["video"] += 3.0 * _count(t, VIDEO_STRONG)
    scores["audio"] += 3.5 * _count(t, AUDIO_STRONG)
    scores["embedding"] += 3.5 * _count(t, EMBEDDING_STRONG)

    # Hard negatives: writing about media is a text task.
    neg = _count(t, HARD_NEGATIVE_TEXT)
    if neg:
        # Only boost text when a text-writing verb is present, so
        # "生成一个视频脚本" is text not video.
        if any(k in t for k in ("写", "文案", "脚本", "分镜", "slogan", "广告语", "提纲", "outline", "write", "copy", "storyboard", "script")):
            scores["text"] += 3.0 * neg
            if any(k in t for k in ("视频脚本", "分镜", "storyboard", "video script")):
                scores["video"] -= 2.5
            if any(k in t for k in ("海报文案", "广告语", "广告文案", "poster copy", "ad copy")):
                scores["image"] -= 2.5
    # "分析这张图片/读这份 PDF" -> text (image input)
    if any(k in t for k in MULTIMODAL_INPUT) and any(
        k in t for k in ("分析", "解释", "描述", "总结", "提取", "识别", "读", "理解", "翻译", "转写",
                         "analyze", "explain", "describe", "summarize", "extract", "read", "understand",
                         "what is", "what's", "ocr", "transcribe", "翻译一下", "看看", "帮我看看")
    ):
        scores["text"] += 2.5
        scores["image"] = max(0.0, scores["image"] - 1.0)
        scores["video"] = max(0.0, scores["video"] - 1.0)

    # "分析这张图片/描述这张图" is understanding (text output), not image generation
    if any(k in t for k in ("分析", "描述", "解释", "解读", "识别", "总结", "提取", "翻译", "看图", "读图", "analyze", "describe", "explain", "identify", "understand", "what is in", "what's in")):
        if any(k in t for k in ("这张图片", "这张图", "这张照片", "图片里", "图中", "截图", "照片里", "这张截图", "the image", "this image", "this picture", "this photo", "图片", "照片")):
            if not any(k in t for k in ("生成", "画", "设计", "制作", "海报", "logo", "generate", "design", "draw", "edit", "改", "替换", "换成")):
                scores["text"] += 4.0
                scores["image"] = max(0.0, scores["image"] - 3.0)

    # "把这段文字转成语音" must be audio even though 文字/写 appears
    if any(k in t for k in ("转成语音", "转为语音", "转换成语音", "转语音", "变成语音", "合成语音", "念出", "朗读", "配音", "tts")):
        scores["audio"] += 3.0
        scores["text"] = max(0.0, scores["text"] - 1.0)

    # "生成一个视频/视频生成" beats generic text words like "写"
    if any(k in t for k in ("生成视频", "生成一段视频", "做个视频", "做个短视频", "视频生成", "短视频", "视频")):
        # but not if it's explicitly a script/copy about video
        if not any(k in t for k in ("视频脚本", "分镜", "video script", "storyboard", "剪辑方案", "视频文案")):
            scores["video"] += 2.0
    # English: "generate a 5 second video" / "make a video of ..." / "video clip"
    if re.search(r"\b(generate|make|create|produce|render)\b[^.]{0,40}\bvideo\b", t) and not any(
            k in t for k in ("video script", "storyboard", "video copy", "video outline")):
        scores["video"] += 3.0
    # RAG / embedding wins over generic text
    if any(k in t for k in ("rag", "embedding", "向量", "语义检索", "语义搜索")):
        scores["embedding"] += 2.0

    # Context-aware disambiguation: the same word can mean different things.
    # "配音/声音/音频" in a video prompt (with duration/ratio/resolution/video
    # words) means the video should carry native audio, not a TTS task.
    if scores["audio"] > 0 and not any(k in t for k in ("tts", "朗读", "旁白", "语音合成", "转成语音", "转语音", "text to speech", "text-to-speech", "voiceover", "narrat", "语音")):
        video_ctx = (scores["video"] > 0 or re.search(r"\b(video|clip)\b", t)
                     or _RE_DURATION.search(t) is not None or _RE_RATIO.search(t) is not None
                     or _RE_RESOLUTION.search(t) is not None)
        if video_ctx:
            scores["video"] += 2.5
            scores["audio"] = 0.0
    # "带旁白的视频" / "带配音的动画" is still a video request: audio keywords
    # inside a video sentence only add an audio requirement.
    if scores["audio"] > 0 and scores["video"] > 0 and any(k in t for k in ("视频", "动画", "video", "clip", "短片")):
        scores["video"] += 2.5
        scores["audio"] = 0.0

    best = max(scores, key=lambda k: (scores[k], -["text", "image", "video", "audio", "embedding"].index(k)))
    if scores[best] <= 0:
        return "text", scores
    return best, scores


def _detect_task(modality: str, t: str, media: List[str]) -> str:
    if modality == "embedding":
        return "embedding"
    if modality == "audio":
        if any(k in t for k in ("克隆", "clone", "复刻声音", "复刻音色")):
            return "voice_clone"
        if any(k in t for k in ("情绪", "情感", "emotion", "多情感", "开心", "悲伤", "愤怒")):
            return "tts_expressive"
        return "tts"
    if modality == "image":
        if any(k in t for k in ("超分", "放大", "upscale", "高清修复", "super resolution", "超分辨率", "图像修复")):
            return "image_super_resolution"
        if any(k in t for k in ("分层", "图层", "layer", "svg", "切图")):
            return "image_layer"
        if any(k in t for k in ("分割", "深度图", "法线", "perception", "segmentation", "depth")):
            return "image_perception"
        if any(k in t for k in ("抠图", "抠", "提取主体", "object", "remove background", "去背景", "提取")):
            return "image_extract"
        if any(k in t for k in ("蒙版", "mask", "局部重绘", "inpaint", "遮罩")):
            return "image_mask_edit"
        if any(k in t for k in ("图生图", "改图", "修图", "换背景", "替换背景", "编辑图片", "图片编辑", "参考图", "参考图片", "上传图片", "这张图片", "这张图", "这张照片", "image2image", "img2img", "image to image", "edit this image", "edit the image", "remove background", "change background", "replace the background", "基于图", "基于这张图")) or "image" in media:
            return "image2image"
        return "text2image"
    if modality == "video":
        # explicit task keywords win
        if any(k in t for k in ("首尾帧", "首帧", "尾帧", "first and last frame", "first-last frame", "first_last_frame")):
            return "first_last_frame"
        if any(k in t for k in ("视频延长", "延长视频", "延长", "视频续写", "续写视频", "extend the video", "video extension", "video extend", "加长视频", "续写")):
            return "videoextend"
        if any(k in t for k in ("视频编辑", "编辑视频", "video edit", "edit the video", "改视频", "修改视频", "视频重绘", "视频修改", "做编辑", "视频做编辑", "加一个转场", "加转场")):
            return "videoedit"
        if any(k in t for k in ("参考视频", "reference video", "video reference", "参考素材", "参考图", "参考图片", "reference image", "reference2video", "参考图生视频", "多图参考", "参考生视频", "多图生视频")):
            return "reference2video"
        if any(k in t for k in ("图生视频", "image2video", "image to video", "img2vid", "以图生视频", "基于图片", "基于这张图", "把这张图", "上传的图片", "这张图片", "这张图", "首帧图", "第一帧")):
            return "image2video"
        if "video" in media:
            # A video input without an explicit edit/extend/reference keyword is
            # treated as reference-driven generation.
            return "reference2video"
        if "image" in media:
            return "image2video"
        return "text2video"
    # text
    if any(k in t for k in CODING):
        return "coding"
    if any(k in t for k in TOOL):
        return "agent"
    if any(k in t for k in REASONING):
        return "reasoning"
    if any(k in t for k in MULTIMODAL_INPUT):
        return "multimodal_understanding"
    if any(k in t for k in ("翻译", "translate", "translation")):
        return "translation"
    if any(k in t for k in ("总结", "摘要", "summarize", "summary", "提炼")):
        return "summarization"
    if any(k in t for k in ("写作", "写一篇", "写一段", "写个", "文案", "润色", "改写", "写邮件", "邮件", "essay", "write", "draft", "copy")):
        return "writing"
    return "general"


# Brand aliases users type instead of exact catalog names (slug prefix or vendor slug)
BRAND_ALIASES = {
    "nano banana": "google", "nanobanana": "google",
    "veo": "google", "gemini": "google", "imagen": "google",
    "kling": "kling", "可灵": "kling",
    "pixverse": "pixverse",
    "elevenlabs": "elevenlabs", "eleven": "elevenlabs",
    "seedance": "bytedance", "seedream": "bytedance", "doubao": "bytedance", "豆包": "bytedance",
    "minimax": "minimax", "hailuo": "minimax",
    "gpt-image": "openai", "dall-e": "openai", "sora": "openai",
    "wan": "alibaba", "通义": "alibaba", "qwen": "qwen", "千问": "qwen",
    "glm": "zhipu", "智谱": "zhipu",
    "grok": "xai", "kimi": "moonshotai", "moon-shot": "moonshotai",
    "deepseek": "deepseek", "claude": "anthropic",
    "magi": "sandai",
}


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def _name_pattern(name: str):
    """Regex for a name that tolerates '-'/'_'/' ' and '.' spacing (e.g. GPT-6.2)."""
    tokens = re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", (name or "").lower())
    if not tokens:
        return None
    # join with optional separators; allow '.' inside digit groups like 6.2
    body = r"[\s_\-]?".join(re.escape(tok) for tok in tokens)
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z0-9])" + r"(?=[^a-z0-9]|$|[\u3400-\u9fff])")


_VISION_STRONG = (
    "这张图片", "这张图", "这张照片", "这张截图", "图片里", "图中", "图上", "照片里",
    "看图", "识图", "图片描述", "图像理解", "视觉理解", "图片理解", "这个图片", "这个图",
    "这张手机截图", "截图", "照片", "多模态理解", "the image", "this image", "this picture",
    "this photo", "this screenshot", "the screenshot", "uploaded image", "attached image",
    "uploaded photo", "multimodal understanding", "vision understanding", "describe this image",
    "analyze this image", "what is in this image", "what's in this image", "ocr",
)
_VISION_GENERIC = ("图片", "图像", "照片", "截图", "image", "picture", "photo", "screenshot", "视觉")
_VISION_VERB = (
    "分析", "解释", "描述", "总结", "提取", "识别", "读", "理解", "翻译", "看看", "看", "识别",
    "describe", "analyze", "analyse", "explain", "extract", "summarize", "understand", "read",
    "identify", "ocr", "what is", "what's",
)
_FILE_STRONG = (
    "这份pdf", "这个pdf", "pdf", "这份文件", "这个文件", "附件", "读这份", "这份文档",
    "这个文档", "上传的文件", "上传文档", "文档里", "表格里", "csv", "excel", "ppt文件", "ppt 文件",
    "读取ppt", "读ppt", "这份ppt", "read this pdf", "this pdf", "this document", "the document",
    "attachment", "uploaded file", "uploaded document", "spreadsheet",
)


def _needs_vision(t: str) -> bool:
    if any(k in t for k in _VISION_STRONG):
        return True
    # "分析这张图片" style: generic image word + analysis verb (with a deictic
    # marker like 这张/这份/帮我看) counts as understanding, not generation.
    if any(k in t for k in _VISION_GENERIC):
        has_deictic = any(k in t for k in ("这张", "这份", "这个", "该图", "上述", "以上", "以下", "this ", "the ", "uploaded", "attached", "上面的"))
        if has_deictic and any(k in t for k in _VISION_VERB):
            # not a generation request
            if not any(k in t for k in ("生成", "画", "设计", "制作", "海报", "logo", "generate", "design", "draw", "create")):
                return True
    return False


def _needs_file(t: str) -> bool:
    if any(k in t for k in _FILE_STRONG):
        return True
    if any(k in t for k in ("文档", "文件", "表格", "document", "file")):
        has_deictic = any(k in t for k in ("这份", "这个", "附件", "上传", "this ", "the ", "uploaded", "attached"))
        if has_deictic and any(k in t for k in ("读", "总结", "分析", "提取", "解释", "describe", "summarize", "analyze", "read", "extract")):
            return True
    return False


def parse_intent(prompt: str, catalog: Optional[Any] = None) -> Intent:
    """Parse ``prompt`` into a structured Intent.

    ``catalog`` is optional and only used to detect explicitly mentioned model
    slugs / vendor names.
    """
    raw = prompt or ""
    t = raw.lower()
    intent = Intent()

    modality, scores = _detect_modality(t)
    intent.output_modality = modality
    intent.score_breakdown = scores
    intent.confidence = round(min(1.0, max(0.0, max(scores.values()) / 10.0)), 2) if max(scores.values()) > 0 else 0.0

    c = _extract_constraints(t)
    intent.duration_seconds = c["duration_seconds"]
    intent.resolution = c["resolution"]
    intent.aspect_ratio = c["aspect_ratio"]
    intent.input_media = c["input_media"]
    intent.needs_audio = c["needs_audio"] and c.get("audio_explicit", False) and modality == "video"
    intent.long_context = c["long_context"]
    intent.long_context_tokens = c["long_context_tokens"]

    # explicit task as given by user ("文生视频", "图生视频")
    if modality == "video":
        if any(k in t for k in ("文生视频", "text to video", "text2video")):
            intent.task = "text2video"
        elif any(k in t for k in ("图生视频", "image to video", "image2video")):
            intent.task = "image2video"
        elif any(k in t for k in ("首尾帧", "first and last frame", "first-last frame", "first_last_frame", "首帧", "尾帧")):
            intent.task = "first_last_frame"
        elif any(k in t for k in ("参考视频", "reference video", "reference2video", "参考图生视频")):
            intent.task = "reference2video"
        elif any(k in t for k in ("视频编辑", "编辑视频", "video edit", "edit the video")):
            intent.task = "videoedit"
        elif any(k in t for k in ("视频延长", "延长视频", "延长", "video extension", "extend the video", "视频续写")):
            intent.task = "videoextend"
        else:
            intent.task = _detect_task(modality, t, intent.input_media)
    else:
        # input media implies needs for the text domain
        intent.task = _detect_task(modality, t, intent.input_media)

    # preferences
    intent.preference_cost = _count(t, CHEAP) > 0
    intent.preference_speed = _count(t, FAST) > 0
    intent.preference_quality = _count(t, PREMIUM) > 0

    # LLM capabilities
    if modality == "text":
        intent.needs_coding = any(k in t for k in CODING)
        intent.needs_tool_calling = any(k in t for k in TOOL)
        intent.needs_reasoning = any(k in t for k in REASONING)
        intent.needs_vision_input = _needs_vision(t)
        intent.needs_file_input = _needs_file(t)

    # explicit mentions
    if catalog is not None:
        models = list(getattr(catalog, "models", []))

        def _family_owners(text: str) -> List[str]:
            """Models whose display name is a prefix of the full name of a matched family."""
            hits = set()
            for x in models:
                xname = (x.get("display_name") or "").lower()
                if not xname:
                    continue
                if _name_pattern(xname).search(text):
                    hits.add(x["slug"])
            # prefix family mentions: "GPT-6.2" only matches when it is the
            # entire first token of the name (model or version alias)
            for x in models:
                xname = (x.get("display_name") or "").lower()
                parts = xname.split(" ")
                for k in range(1, len(parts)):
                    pref = " ".join(parts[:k])
                    if len(pref) >= 4 and _name_pattern(pref).search(text):
                        hits.add(x["slug"])
            return sorted(hits)

        # 1) direct full-name matches
        for m in models:
            slug = m.get("slug", "")
            name = (m.get("display_name") or "").lower()
            if slug and slug.lower() in t:
                intent.mentioned_models.append(slug)
            elif name and len(name) >= 3 and _name_pattern(name).search(t):
                intent.mentioned_models.append(slug)
        # 2) family prefix matches: when the user typed a prefix like
        # "GPT-6.2", only the most specific (longest prefix) family counts.
        if not intent.mentioned_models:
            best_pref = ""
            for m in models:
                name = (m.get("display_name") or "").lower()
                parts = name.split(" ")
                for k in range(1, len(parts)):
                    pref = " ".join(parts[:k])
                    if len(pref) >= 4 and _name_pattern(pref).search(t) and len(pref) > len(best_pref):
                        best_pref = pref
            if best_pref:
                for m in models:
                    if (m.get("display_name") or "").lower().startswith(best_pref):
                        intent.mentioned_models.append(m["slug"])
        # 3) short slug (without vendor) e.g. "gpt-6.2-sol"
        if not intent.mentioned_models:
            for m in models:
                short_slug = (m.get("slug") or "").split("/")[-1].lower()
                if len(short_slug) >= 4 and short_slug in t:
                    intent.mentioned_models.append(m["slug"])

        # vendors: detected independently so that "use DeepSeek" still weights
        # the vendor (even if a family shorthand also matched models).
        if True:
            for m in models:
                vendor = m.get("vendor") or {}
                vslug = (vendor.get("slug") or "").lower()
                vname = (vendor.get("name") or "").lower()
                if not vslug:
                    continue
                if (re.search(r"(?<![a-z0-9])" + re.escape(vslug) + r"(?![a-z0-9])" + r"(?=[^a-z0-9]|$|[\u3400-\u9fff])", t)) or (vname and len(vname) >= 4 and vname in t):
                    # A vendor that is part of an explicitly named model
                    # ("Claude Opus 5.5" -> anthropic) is redundant as a vendor
                    # preference; only count it when no model of that vendor
                    # was explicitly named.
                    if intent.mentioned_models:
                        named_vendors = {m.split("/")[0] for m in intent.mentioned_models}
                        if vslug in named_vendors:
                            continue
                    if vslug not in intent.mentioned_vendors:
                        intent.mentioned_vendors.append(vslug)
            for alias, v in BRAND_ALIASES.items():
                if alias in t and v not in intent.mentioned_vendors:
                    if any((x.get("vendor") or {}).get("slug") == v for x in models):
                        intent.mentioned_vendors.append(v)

    intent._tokens = _prompt_tokens(t)
    return intent


def _prompt_tokens(text: str) -> List[str]:
    """Distinctive tokens for keyword relevance against model descriptions."""
    t = (text or "").lower()
    toks = re.findall(r"[a-z][a-z0-9\-]{2,}|[\u4e00-\u9fff]+", t)
    out: List[str] = []
    for tok in toks:
        if re.match(r"^[\u4e00-\u9fff]+$", tok):
            # split CJK runs into bigrams; every bigram is a candidate token
            grams = [tok[i:i + 2] for i in range(len(tok) - 1)] or [tok]
        else:
            grams = [tok]
        for g in grams:
            if g in _STOP_TOKENS or g in out:
                continue
            if len(g) == 2 and re.match(r"^[\u4e00-\u9fff]{2}$", g) and any(ch in "我你他她它的了是在有和与或吗呢吧一下这那帮给请用做写么什怎如何推荐模型内容文字" for ch in g):
                # skip generic function-character bigrams
                continue
            out.append(g)
    # drop bigrams that only occur inside stop phrases
    return out


_STOP_TOKENS = {
    "write", "writing", "help", "me", "a", "an", "the", "for", "with", "and", "to", "of", "in", "on",
    "please", "make", "create", "generate", "give", "some", "this", "that", "is", "are", "do", "can",
    "写", "帮我", "一下", "一个", "一段", "一些", "这个", "那个", "我的", "可以", "请", "给我", "生成",
    "做", "用", "要", "的", "了", "吗", "呢", "和", "与", "或", "是", "有", "很", "最", "想", "需要",
    "推荐", "模型", "回答", "问题", "内容", "文字", "文本", "英文", "中文", "怎么", "如何", "什么",
    "about", "why", "what", "how", "best", "top", "good", "nice", "simple", "quick",
    "帮我", "一个", "一段", "一些", "一下", "这份", "这个", "那个", "我的", "可以", "请", "给我",
    "分析", "问题", "回答", "推荐", "模型", "内容", "文字", "文本", "中文", "英文", "怎么", "如何",
    "什么", "帮我写", "请问", "一下", "做个", "做一", "写一", "写个", "给我", "是一", "这个",
    "那个", "一个", "一下", "应该", "需要", "想要", "帮我做", "帮我分析", "请问", "能否", "可以",
}
