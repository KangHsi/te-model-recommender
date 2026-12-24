"""Chinese recommendation reasons built only from real catalog attributes.

Every clause is derived from fields present in the catalog snapshot:

* ``generation.op_task_types[op].params`` → dur/resolution/ratio/audio support
* ``context_length`` / ``max_output_tokens`` / ``supports_*`` / ``input_modalities``
* ``recommended_coding_agents`` / ``supported_protocols`` / ``released_at``
* ``providers[].pricing_detail`` → price label

No internal "forge" fields are referenced and no capability is claimed that
is not present in the catalog.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import catalog as cat
from .intent import Intent

OP_LABELS = {
    "text2video": "文生视频",
    "image2video": "图生视频",
    "first_last_frame": "首尾帧生成",
    "reference2video": "参考生视频",
    "videoedit": "视频编辑",
    "videoextend": "视频延长",
    "text2image": "文生图",
    "image2image": "图生图",
    "image_mask_edit": "蒙版局部重绘",
    "image_super_resolution": "图像超分",
    "image_layer_decomposition": "图层分解",
    "image_dense_perception": "深度/法线/分割感知",
    "image_object_extraction": "主体提取",
    "image_svg_layering": "SVG 分层",
    "video2image": "视频转图",
    "text2speech": "文字转语音",
    "voice_clone": "音色克隆",
    "text2image": "文生图",
}


def _fmt_tokens(n: Any) -> str:
    try:
        n = int(n)
    except (TypeError, ValueError):
        return str(n)
    if n >= 1_000_000:
        return "%gM" % round(n / 1_000_000, 2)
    if n >= 1000:
        return "%dk" % round(n / 1000)
    return str(n)


def _fmt_price(model: Dict[str, Any]) -> Optional[str]:
    p = cat.token_price(model)
    if p is None:
        return None
    if p < 0.1:
        return "$%.3f/1M tokens" % p
    if p < 1:
        return "$%.2f/1M tokens" % p
    return "$%.1f/1M tokens" % p


def _band_cn(band: str) -> str:
    return {"budget": "低价档", "standard": "标准价档", "premium": "高端价档"}.get(band, "标准价档")


def _ratio_text(intent: Intent, op: str, ops: Dict[str, Any]) -> Optional[str]:
    if intent.aspect_ratio is None:
        return None
    if cat.ratio_supported(ops, op, intent.aspect_ratio):
        return "支持 %s 比例" % intent.aspect_ratio
    return None


def _resolution_text(intent: Intent, op: str, ops: Dict[str, Any]) -> Optional[str]:
    if intent.resolution is None:
        return None
    p = cat.op_param(ops, op, "resolution")
    if p and p.get("allowed"):
        allowed = [str(a).upper() for a in p["allowed"]]
        if any(a.lower() == intent.resolution.lower() for a in allowed):
            return "原生支持 %s 分辨率" % intent.resolution.upper()
    return None


def _video_intro(intent: Intent, op: str, ops: Dict[str, Any]) -> List[str]:
    parts: List[str] = []
    task = intent.task
    op_cn = OP_LABELS.get(op, op)
    if op == "first_last_frame":
        parts.append("支持**首尾帧**（first_last_frame）")
    elif op == "image2video":
        parts.append("支持**图生视频**（image2video）")
    elif op == "reference2video":
        parts.append("支持**参考生视频**（reference2video）")
    elif op == "videoedit":
        parts.append("支持**视频编辑**（videoedit）")
    elif op == "videoextend":
        parts.append("支持**视频延长**（videoextend）")
    elif op == "text2video":
        parts.append("支持**文生视频**（text2video）")
    elif op in OP_LABELS:
        parts.append("支持 %s" % op_cn)

    # duration
    if intent.duration_seconds is not None:
        rng = cat.duration_range(ops, op)
        if rng and cat.duration_supported(ops, op, float(intent.duration_seconds)):
            parts.append("%g 秒诉求落在时长范围 %g–%g 秒内" % (intent.duration_seconds, rng[0], rng[1]))
        elif rng:
            parts.append("支持时长 %g–%g 秒" % (rng[0], rng[1]))
    # resolution
    r = _resolution_text(intent, op, ops)
    if r:
        parts.append(r)
    # ratio
    rt = _ratio_text(intent, op, ops)
    if rt:
        parts.append(rt)
    # audio
    if intent.needs_audio and cat.op_supports_audio(ops, op):
        parts.append("支持原生音频生成")
    return parts


def _video_extras(intent: Intent, model: Dict[str, Any], op: str, ops: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    other = [OP_LABELS.get(o, o) for o in ops if o != op]
    if other:
        shown = "、".join(other[:3])
        out.append("另支持 %s 等 %d 种任务" % (shown, len(ops)))
    if len(model.get("providers") or []) >= 2:
        out.append("%d 个渠道商" % len(model.get("providers") or []))
    if any(b == "AUTO_ROUTE" for b in cat.provider_badges(model)):
        out.append("默认渠道支持 AUTO_ROUTE")
    return out


def _image_intro(intent: Intent, op: str, ops: Dict[str, Any]) -> List[str]:
    parts: List[str] = []
    if op == "image2image":
        parts.append("支持**图生图/改图**（image2image）")
    elif op == "text2image":
        parts.append("支持**文生图**（text2image）")
    elif op in OP_LABELS:
        parts.append("支持 %s（%s）" % (OP_LABELS[op], op))
    r = _resolution_text(intent, op, ops)
    if r:
        parts.append(r)
    rt = _ratio_text(intent, op, ops)
    if rt:
        parts.append(rt)
    return parts


def _image_extras(model: Dict[str, Any], op: str, ops: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if len(ops) > 1:
        other = [o for o in ops if o != op]
        labels = [OP_LABELS.get(o, o) for o in other][:4]
        out.append("共支持 %d 种图像任务（%s 等）" % (len(ops), "、".join(labels)))
    # transparency / output formats are real metadata
    bg_vals = []
    for o in ops.values():
        for q in o.get("params") or []:
            if q.get("name") == "background":
                bg_vals.extend(str(a).lower() for a in (q.get("allowed") or []))
    if "transparent" in bg_vals:
        out.append("支持透明背景输出")
    p = cat.op_param(ops, op, "output_format") or cat.op_param(ops, op, "output_mime_type")
    if p and p.get("allowed") and 1 < len(p["allowed"]) <= 6:
        out.append("输出格式 %s" % "/".join(str(a) for a in p["allowed"]))
    if len(model.get("providers") or []) >= 2:
        out.append("%d 个渠道商" % len(model.get("providers") or []))
    return out


def _text_caps(intent: Intent, model: Dict[str, Any]) -> List[str]:
    caps: List[str] = []
    ctx = model.get("context_length")
    out = model.get("max_output_tokens")
    if intent.long_context and ctx:
        caps.append("上下文窗口 %s" % _fmt_tokens(ctx))
    elif ctx and ctx >= 1_000_000:
        caps.append("上下文窗口 %s" % _fmt_tokens(ctx))
    if intent.needs_reasoning:
        if model.get("supports_reasoning"):
            caps.append("声明支持 reasoning 推理")
        else:
            caps.append("非 reasoning 标记模型（排序已降权）")
    if intent.needs_tool_calling and model.get("supports_tool_calling"):
        caps.append("支持 tool calling")
    if intent.needs_coding:
        agents = model.get("recommended_coding_agents") or []
        if agents:
            caps.append("适配 %d 种 coding agent（%s 等）" % (len(agents), ", ".join(agents[:3])))
    if intent.needs_vision_input and cat.supports_modality_input(model, "image"):
        caps.append("支持图片输入")
    if intent.needs_file_input:
        inmods = model.get("input_modalities") or []
        if "file" in inmods:
            caps.append("支持 file 文档输入")
        elif any(m in inmods for m in ("video", "audio")):
            caps.append("输入模态含 %s" % "/".join(m for m in inmods if m in ("video", "audio")))
    if out and (intent.long_context or intent.task in ("coding", "reasoning", "agent")):
        caps.append("最大输出 %s tokens" % _fmt_tokens(out))
    return caps


def _audio_caps(model: Dict[str, Any], op: str, ops: Dict[str, Any]) -> List[str]:
    caps: List[str] = []
    text = " ".join([model.get("summary") or "", model.get("description") or ""]).lower()
    if "multilingual" in text or "多语言" in text or "languages" in text:
        caps.append("多语言合成")
    if "low-latency" in text or "快速" in text:
        caps.append("低延迟")
    if op == "voice_clone":
        caps.append("支持音色克隆（voice_clone）")
    if len(ops) > 1:
        caps.append("共支持 %d 种音频任务" % len(ops))
    p = cat.op_param(ops, op, "language_code") or cat.op_param(ops, op, "language_boost")
    if p and p.get("allowed") and len(p["allowed"]) >= 20:
        caps.append("支持 %d 种语言/口音" % len(p["allowed"]))
    return caps


def _echo_intro(intent: Intent) -> Optional[str]:
    """A short opening that directly echoes the user's constraint."""
    bits: List[str] = []
    if intent.output_modality == "text":
        if intent.long_context:
            bits.append("长上下文")
        if intent.needs_coding:
            bits.append("代码/编程")
        if intent.needs_tool_calling:
            bits.append("工具调用")
        if intent.needs_reasoning:
            bits.append("推理")
        if intent.needs_vision_input:
            bits.append("图片理解")
        if intent.needs_file_input:
            bits.append("文档输入")
        if intent.preference_cost:
            bits.append("低成本")
        if intent.preference_speed:
            bits.append("速度")
        if intent.preference_quality:
            bits.append("高质量")
    elif intent.output_modality == "video":
        if intent.duration_seconds is not None:
            bits.append("%g 秒时长" % intent.duration_seconds)
        if intent.resolution is not None:
            bits.append(intent.resolution.upper())
        if intent.aspect_ratio is not None:
            bits.append(intent.aspect_ratio)
        if intent.needs_audio:
            bits.append("音频")
    elif intent.output_modality == "image":
        if intent.task == "image2image":
            bits.append("基于参考图改图")
        if intent.resolution is not None:
            bits.append(intent.resolution.upper())
        if intent.aspect_ratio is not None:
            bits.append(intent.aspect_ratio)
    if not bits:
        return None
    return "针对用户的%s需求" % " / ".join(bits)


def build_reason(
    intent: Intent,
    model: Dict[str, Any],
    op: Optional[str],
    parts: Dict[str, float],
    catalog: Optional[Any] = None,
) -> str:
    from .engine import _pricing_band

    mod = intent.output_modality
    band = _pricing_band(model)
    price = _fmt_price(model)
    ops = cat.model_ops(model)
    op = op or ""
    clauses: List[str] = []

    if mod == "video":
        clauses.extend(_video_intro(intent, op, ops))
        clauses.extend(_video_extras(intent, model, op, ops))
        clauses.append("价档：%s" % _band_cn(band))
    elif mod == "image":
        clauses.extend(_image_intro(intent, op, ops))
        clauses.extend(_image_extras(model, op, ops))
        clauses.append("价档：%s" % _band_cn(band))
    elif mod == "audio":
        clauses.append("支持**文字转语音**（text2speech）" if op == "text2speech" else
                       "支持**音色克隆**（voice_clone）" if op == "voice_clone" else "音频生成")
        clauses.extend(_audio_caps(model, op, ops))
        if price:
            clauses.append("价格 %s（%s）" % (price, _band_cn(band)))
        if len(model.get("providers") or []) >= 2:
            clauses.append("%d 个渠道商" % len(model.get("providers") or []))
    elif mod == "embedding":
        clauses.append("提供**向量嵌入**（embedding）输出")
        proto = model.get("supported_protocols") or []
        if proto:
            clauses.append("协议 %s" % proto[0])
        if price:
            clauses.append("价格 %s（%s），适合大规模索引" % (price, _band_cn(band)))
        clauses.append("%d 个渠道商" % len(model.get("providers") or []))
    else:  # text
        caps = _text_caps(intent, model)
        clauses.extend(caps)
        if price:
            clauses.append("价格 %s（%s）" % (price, _band_cn(band)))
        if len(model.get("providers") or []) >= 2:
            clauses.append("%d 个渠道商" % len(model.get("providers") or []))
        if not clauses:
            clauses.append("通用文本能力均衡")
        # a single generic line for plain chat prompts
        if intent.task == "general" and not intent.long_context and not intent.needs_coding \
                and not intent.needs_reasoning and not intent.needs_tool_calling and not intent.needs_vision_input:
            ctx = model.get("context_length")
            if ctx:
                clauses.insert(0, "通用对话模型，上下文 %s" % _fmt_tokens(ctx))

    echo = _echo_intro(intent)
    if echo:
        clauses.insert(0, echo)
    uniq: List[str] = []
    for c in clauses:
        if c and c not in uniq:
            uniq.append(c)
    sentence = "；".join(uniq)
    return sentence + ("。" if not sentence.endswith("。") else "")
