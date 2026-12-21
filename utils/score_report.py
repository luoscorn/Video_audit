# @File: score_report.py
"""评分报告话术 — 按等级生成以肯定、鼓励为主的报告文本

等级对应话术模板来自考核评分报告规范；扣分项按最终评分项完整列出，结尾附带一句轮换的鼓励语。
"""

import re
from typing import Optional

from utils.score_grade import evaluate_grade

# 通用结尾鼓励语 每份报告最后一句 按任务号轮换
ENCOURAGEMENTS: tuple[str, ...] = (
    "技能是练出来的，每一次动手都在靠近熟练，继续加油！",
    "操作不怕慢，就怕不练，老师相信你会越来越稳！",
    "今天的生疏，就是明天熟练的起点，坚持练下去！",
    "把每一步做对，熟练自然而来，老师为你加油！",
    "临床技能靠的是反复打磨，你已经在路上了！",
    "别怕出错，动手练就是最好的进步方式！",
    "一次比一次规范，就是最好的成长，继续努力！",
    "老师期待看到你下次操作更从容、更自信！",
)

_GRADE_TEMPLATES = {
    "A": (
        "同学你好！本次技能操作考核评定为A级（{score}分）。你的操作整体规范流畅，"
        "步骤完整，无菌观念和爱伤意识落实到位。在{highlight}方面表现突出，动作准确、"
        "顺序清晰，展现了扎实的基本功。希望继续保持这份严谨与熟练，在临床实践中"
        "不断精进，未来可期！"
    ),
    "B": (
        "同学你好！本次技能操作考核评定为B级（{score}分）。你已经掌握了该项操作的"
        "基本流程和关键步骤，在{highlight}方面完成得较好，说明前期练习是有成效的。在"
        "{improve}方面还有提升空间，建议对照评分标准再梳理一遍流程，重点练习容易"
        "遗漏的环节。你的基础不错，再细心一些、多练几遍，一定能做得更规范，加油！"
    ),
    "C": (
        "同学你好！本次技能操作考核评定为C级（{score}分）。技能操作的学习本身就是"
        "一个从生疏到熟练的过程，这次的结果不代表你的能力上限，只说明这项操作还"
        "需要更多练习。建议你从{improve}入手，把每一步做慢、做对，再逐步提速。"
        "遇到卡住的地方及时请教老师或同学，反复练几次一定会有明显进步。"
        "老师相信你，下次会更好！"
    ),
    "D": (
        "同学你好！本次技能操作考核已完成，成绩正在复核中（当前得分{score}分）。"
        "技能操作的学习本身就是一个从生疏到熟练的过程，这次的结果不代表你的能力"
        "上限，只说明这项操作还需要更多练习。建议你从{improve}入手，把每一步做慢、"
        "做对，再逐步提速。遇到卡住的地方及时请教老师或同学，反复练几次一定会有"
        "明显进步。老师相信你，下次会更好！"
    ),
}

_PUNCT_TAIL_RE = re.compile(r"[。；;，,、.!！?？\s]+$")
_CLAUSE_SPLIT_RE = re.compile(r"[，,。；;：:（(]")


def _clean_point(text) -> str:
    return _PUNCT_TAIL_RE.sub("", str(text or "").strip())


def _short_label(text, limit: int = 16) -> str:
    """话术里用于概括点名的短标签: 取第一个短句 避免把整段判定依据塞进模板"""
    clause = _CLAUSE_SPLIT_RE.split(_clean_point(text))[0].strip()
    if len(clause) > limit:
        clause = clause[:limit]
    return clause


def _fmt_score(value) -> str:
    try:
        number = round(float(value), 2)
    except (TypeError, ValueError):
        return "0"
    if abs(number - round(number)) < 0.005:
        return str(int(round(number)))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def deductions_from_items(items) -> list[dict]:
    """从评分项推出全部扣分项 保证报告与接口展示的扣分项完整、不漏项"""
    deductions = []
    if not isinstance(items, list):
        return deductions
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            full = float(item.get("full_score") or 0)
            score = float(item.get("score") or 0)
        except (TypeError, ValueError):
            continue
        if full <= 0 or score >= full - 0.01:
            continue
        number = str(item.get("number") or "").strip()
        point = str(item.get("point") or "").strip()
        deductions.append({
            "number": number,
            "point": point,
            "item": " ".join(part for part in (number, point) if part),
            "deduct_score": round(full - score, 2),
            "reason": str(item.get("reason") or "").strip() or "未说明扣分原因",
        })
    return deductions


def result_deductions(result: dict) -> list[dict]:
    """结果里的完整扣分项: 结构化结果按 items 现算 文本模式沿用返回的 deductions"""
    items = result.get("items")
    if isinstance(items, list) and items:
        return deductions_from_items(items)
    stored = result.get("deductions")
    return [d for d in stored if isinstance(d, dict)] if isinstance(stored, list) else []


def _highlights(result: dict, limit: int = 3) -> str:
    """从满分项里挑出具体亮点 用于报告中的肯定表述"""
    picked = []
    for item in result.get("items") or []:
        if not isinstance(item, dict) or item.get("fallback"):
            continue
        try:
            full = float(item.get("full_score") or 0)
            score = float(item.get("score") or 0)
        except (TypeError, ValueError):
            continue
        if full <= 0 or score < full - 0.01:
            continue
        point = _short_label(item.get("point"))
        if point:
            picked.append(point)
        if len(picked) >= limit:
            break
    return "、".join(picked)


def _improvements(deductions: list[dict], limit: int = 3) -> str:
    """从扣分项里挑出需要提升的环节"""
    picked = []
    for deduction in deductions:
        point = _short_label(deduction.get("point") or deduction.get("item"))
        if point and point not in picked:
            picked.append(point)
        if len(picked) >= limit:
            break
    if not picked:
        return "操作细节与流程衔接"
    suffix = "等" if len(deductions) > limit else ""
    return "、".join(picked) + suffix


def pick_encouragement(seed: Optional[int] = None) -> str:
    """按任务号轮换结尾鼓励语 无任务号时取第一条"""
    if seed is None:
        return ENCOURAGEMENTS[0]
    try:
        index = (int(seed) - 1) % len(ENCOURAGEMENTS)
    except (TypeError, ValueError):
        index = 0
    return ENCOURAGEMENTS[index]


def _deduction_section(deductions: list[dict]) -> str:
    if not deductions:
        return "本次各项评分点均已达标，无扣分项。"
    lines = [f"本次扣分项（共{len(deductions)}项）："]
    for index, deduction in enumerate(deductions, start=1):
        label = (
            deduction.get("item")
            or " ".join(
                part for part in (deduction.get("number"), deduction.get("point")) if part
            )
            or "未命名评分项"
        )
        reason = deduction.get("reason") or "未说明扣分原因"
        lines.append(
            f"{index}. {label}（扣{_fmt_score(deduction.get('deduct_score', 0))}分）：{reason}"
        )
    return "\n".join(lines)


def build_score_report(result: dict, seed: Optional[int] = None) -> str:
    """按最终等级与全部评分项生成评分报告话术（含扣分项与结尾鼓励语）"""
    if not isinstance(result, dict):
        result = {}
    grade = result.get("grade") or evaluate_grade(result).get("grade") or "C"
    if grade not in _GRADE_TEMPLATES:
        grade = "C"

    items = result.get("items") if isinstance(result.get("items"), list) else []
    deductions = result_deductions(result)
    score = result.get("total_score")
    if score is None:
        score = result.get("score")
    if score is None:
        rate = result.get("score_rate")
        full = result.get("full_score")
        if rate is not None and full:
            score = round(float(full) * float(rate) / 100, 2)
        elif rate is not None:
            score = rate
        else:
            score = 0

    highlight = _highlights(result) or "各项基本操作"
    improve = _improvements(deductions)
    body = _GRADE_TEMPLATES[grade].format(
        score=_fmt_score(score),
        highlight=highlight,
        improve=improve,
    )
    parts = [body, _deduction_section(deductions), pick_encouragement(seed)]
    return "\n\n".join(parts)
