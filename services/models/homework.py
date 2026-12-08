"""作业发布领域模块（班级维度，M2 只读版）

对应小程序端 pages/homework/index（只读查看页）与管理后台（scholar-admin-web
作业发布页）。职责：

- 集合常量与 Pydantic 请求模型
- 作业原文切分引擎（wx-knowlege-graph 前端 parser.js 规则的 Python 移植，
  口径见 scholar-skill/docs_v1/作业/独立作业页可行方案-v1.md §4 / §4.4；
  前端已删除 parser.js，规则基线在此 —— 未来接 LLM 时只替换本模块实现）
- 文档归一 / 序列化（ID 契约：_id / homework_id / item id 一律纯字符串）

切分规则要点（与前端 v2 版本逐条对齐，均有回归用例）：
1. 群消息元信息行剥离（@提及 / 今日任务 / 日期行 / 问候语）
2. 软换行合并（上一行无句末标点 + 当前行非序号非新动作 → 接回上一行）
3. 学科锚点切段；无锚点按特征词推断（notice 词只放带物词，签字不压学科）
4. 拆条：句级 → 序号级（守卫 3.5 / 12.7 / P32-33 / Unit4）→ 逗号级（后接动作/时间词才切）
5. 动作角标（可叠加，parent 置顶）；仅带物条目迁入通知桶
6. 页码/截止时间高亮分段（segments 拼接恒等于原文）
"""
from __future__ import annotations

import re
import time
import uuid
from typing import Any

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 集合
# ---------------------------------------------------------------------------
HOMEWORK_COLLECTION = "homework"            # 班级作业文档（后台发布，小程序只读）
HOMEWORK_CLASS_COLLECTION = "homework_class"  # 班级档案（发布维度，class_id 全局唯一）

# ---------------------------------------------------------------------------
# 学科桶（锚点词切段；无锚点时按特征词推断单学科）
# ---------------------------------------------------------------------------
SUBJECTS: list[dict[str, Any]] = [
    {
        "key": "chinese", "label": "语文", "theme": "orange",
        "anchors": ["语文"], "words": ["古诗", "阅读", "作文", "生字"],
    },
    {
        "key": "math", "label": "数学", "theme": "blue", "anchors": ["数学"],
        "words": ["口算", "练习册", "试卷", "应用题", "计算", "公式", "面积", "周长",
                  "平行四边形", "三角形", "梯形", "方程", "竖式", "图形", "几何", "单位换算"],
    },
    {
        "key": "english", "label": "英语", "theme": "blue",
        "anchors": ["英语"], "words": ["跟读", "听写", "单词", "课文朗读"],
    },
    # words 只放「带物」特征词：签字/打卡/提交是动作词，不能让整段数学作业被误判成通知
    {
        "key": "notice", "label": "通知提醒", "theme": "orange",
        "anchors": ["通知", "提醒", "家长会", "温馨提示"],
        "words": ["带", "准备", "穿", "买"],
    },
]
OTHER_SUBJECT = {"key": "other", "label": "待整理", "theme": "neutral"}

# ---------------------------------------------------------------------------
# 动作角标（可叠加；parent 永远排最前，防漏签字/打卡）
# ---------------------------------------------------------------------------
BADGE_RULES: list[dict[str, Any]] = [
    {"key": "parent", "label": "家长配合", "words": ["签字", "拍照", "打卡", "提交", "检查"]},
    {"key": "recite", "label": "背诵", "words": ["背诵", "熟读", "朗读", "跟读"]},
    {"key": "written", "label": "书面",
     "words": ["抄写", "默写", "练习册", "试卷", "订正", "完成", "口算", "标出", "算出", "画出"]},
    {"key": "bring", "label": "明日带物", "words": ["带", "准备", "穿", "买"]},
]

# ---------------------------------------------------------------------------
# 群消息清洗
# ---------------------------------------------------------------------------
# 开场白清洗（「各位家长好，今天作业：」这类前导语不进卡片）
PREAMBLE_STRIP_RES = [
    re.compile(r"(各位|亲爱的|尊敬的)?(家长|同学)(朋友们?|们)?(好|下午好|晚上好|上午好)?[！!，,、]*"),
    re.compile(r"(今日|今天|明天|后天|\d{1,2}月\d{1,2}日|周[一二三四五六日天])[，,]?(的)?(家庭)?(作业|任务|学习任务)(清单|安排|发布)?[：:为是]?"),
]

# 群消息元信息行（@所有人 / 今日任务 / 日期行）—— 不是作业条目
NOISE_LINE_RES = [
    re.compile(r"^@\S{0,20}$"),
    re.compile(r"^(各位家长好|各位家长|家长好|大家好|同学们好)[，,！!。:：]?$"),
    re.compile(r"^(今日|今天|本日|明日|本周)?(的)?(家庭)?(作业|任务|作业清单|任务清单|学习任务)[：:]?$"),
    re.compile(r"^\d{1,2}月\d{1,2}日[，,]?$"),
]

# 行首是否为「新动作」——用于判定换行是软换行还是新条目
NEW_ACTION_RE = re.compile(
    r"^(然后|再|还要|并且|完成|订正|抄写|默写|背诵|朗读|熟读|跟读|听写|预习|复习|阅读"
    r"|签字|检查|打卡|准备|练习|标出|算出|画出|做|写|家长|请|明天|今晚|记得|另外)"
)

# 序号行（软换行合并时绝不接回上一行）
NUMBERED_RE = re.compile(
    r"^(?:（\s*\d{1,2}\s*）|\(\s*\d{1,2}\s*\)|[①②③④⑤⑥⑦⑧⑨⑩]|\d{1,2}\s*[.、．])"
)

# 逗号切条口径：逗号后接「动作动词 / 截止时间词」才切（家长签字这类补充说明不切）
COMMA_SPLIT_RE = re.compile(
    r"，\s*(?=(?:然后|还要|并且|明天|后天|今晚|今早|明早|明晚|今天|记得|完成|订正|抄写"
    r"|默写|背诵|朗读|熟读|跟读|听写|预习|复习|阅读|签字|检查|打卡|准备|练习))"
)
# 剥离粘在条目头上的纯连接词（「明天」等时间词是条目语义，保留）
LEADING_CONNECTOR_RE = re.compile(r"^(然后|还要|并且)")

# 页码 / 截止时间（页码必须有显式前缀，避免误伤 Unit4课文）
PAGE_RE = re.compile(
    r"(?:[Pp]\s*\d+(?:\s*[-–~至到]\s*\d+)?"
    r"|(?:第|书|课本|练习册)\s*\d+\s*(?:页|课|单元)(?:\s*[-–~至到]\s*(?:[Pp]\s*)?\d+\s*页?)?)"
)
DEADLINE_RE = re.compile(r"(今晚|今早|明早|明晚|明天|后天|今天|放学后)(?:[^，。；;、]{0,6}(?:之前|前))?")

VALID_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
VALID_STATUSES = ("published", "draft")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _strip_punct(s: str) -> str:
    return re.sub(r"^[，,、。;；:：\s]+", "", re.sub(r"[，,、。;；:：\s]+$", "", s or "")).strip()


def _find_all(text: str, word: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = 0
    while True:
        idx = text.find(word, start)
        if idx < 0:
            break
        out.append((idx, idx + len(word)))
        start = idx + len(word)
    return out


def find_anchors(text: str) -> list[dict[str, Any]]:
    """学科锚点：按出现位置切分段；同位置重叠锚点取先出现的。"""
    all_pos: list[dict[str, Any]] = []
    for s in SUBJECTS:
        for word in s["anchors"]:
            for start, end in _find_all(text, word):
                all_pos.append({"start": start, "end": end, "subject_key": s["key"]})
    all_pos.sort(key=lambda a: a["start"])
    out: list[dict[str, Any]] = []
    last_end = -1
    for a in all_pos:
        if a["start"] < last_end:
            continue
        out.append(a)
        last_end = a["end"]
    return out


def infer_subject(text: str) -> str:
    """无锚点时按学科特征词推断单一学科；全未命中 → other（待整理）。"""
    for s in SUBJECTS:
        if any(w in text for w in s["words"]):
            return s["key"]
    return OTHER_SUBJECT["key"]


def subject_meta(key: str) -> dict[str, Any]:
    for s in SUBJECTS:
        if s["key"] == key:
            return s
    return OTHER_SUBJECT


def clean_preamble(text: str) -> str:
    out = str(text or "")
    for p in PREAMBLE_STRIP_RES:
        out = p.sub("", out)
    return _strip_punct(out)


def normalize_group_text(text: str) -> str:
    """群消息预处理：剥离元信息行 + 合并微信排版软换行。

    软换行口径：上一行未以句末标点收尾、当前行不是序号行也不是新动作行时，
    接到上一行（「…在学习单上用多 / 种方法算出…」必须还原成一条）。
    """
    lines: list[str] = []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        line = re.sub(r"^@\S+\s*", "", line).strip()  # 行首 @提及
        if not line or any(p.match(line) for p in NOISE_LINE_RES):
            continue
        lines.append(line)

    merged: list[str] = []
    for line in lines:
        prev = merged[-1] if merged else ""
        prev_ends = bool(prev) and bool(re.search(r"[。！？!?；;：:]$", prev))
        if not NUMBERED_RE.match(line) and not NEW_ACTION_RE.match(line) and prev and not prev_ends:
            merged[-1] = prev + line
        else:
            merged.append(line)
    return "\n".join(merged)


# ---------------------------------------------------------------------------
# 拆条
# ---------------------------------------------------------------------------
def _match_marker_at(s: str, i: int) -> int | None:
    """位置 i 是否条目序号标记，返回标记长度；守卫小数/日期/页码/单元号。"""
    ch = s[i]
    if "①" <= ch <= "⑩":
        return 1
    if ch in "（(":
        k = i + 1
        digits = ""
        while k < len(s) and s[k].isdigit():
            digits += s[k]
            k += 1
        if digits and k < len(s) and s[k] in "）)":
            return k - i + 1
        return None
    # n. / n、 / n．
    k = i
    digits = ""
    while k < len(s) and s[k].isdigit():
        digits += s[k]
        k += 1
    if not digits or len(digits) > 2:
        return None
    if k >= len(s) or s[k] not in ".、．":
        return None
    if k + 1 < len(s) and s[k + 1].isdigit():
        return None  # 小数 3.5 / 日期 12.7 不切
    return k - i + 1


def _split_by_markers(chunk: str) -> list[str]:
    out: list[str] = []
    buf = ""
    i = 0
    while i < len(chunk):
        m = _match_marker_at(chunk, i)
        if m:
            cleaned = _strip_punct(buf)
            if len(cleaned) >= 2:
                out.append(cleaned)
            buf = ""
            i += m
        else:
            buf += chunk[i]
            i += 1
    cleaned = _strip_punct(buf)
    if len(cleaned) >= 2:
        out.append(cleaned)
    return out


def split_segment_items(segment_text: str) -> list[str]:
    """拆条主入口：句级 → 序号级 → 逗号级（后接动作动词/时间词）。"""
    text = str(segment_text or "")
    out: list[str] = []
    for chunk in re.split(r"[\n\r。；;]+", text):
        for part in _split_by_markers(chunk):
            for piece in COMMA_SPLIT_RE.split(part):
                cleaned = _strip_punct(LEADING_CONNECTOR_RE.sub("", piece))
                if len(cleaned) >= 2:
                    out.append(cleaned)
    return out


# ---------------------------------------------------------------------------
# 高亮分段
# ---------------------------------------------------------------------------
def find_ranges(text: str) -> list[dict[str, Any]]:
    ranges: list[dict[str, Any]] = []
    for m in PAGE_RE.finditer(text):
        ranges.append({"start": m.start(), "end": m.end(), "type": "page"})
    for m in DEADLINE_RE.finditer(text):
        ranges.append({"start": m.start(), "end": m.end(), "type": "deadline"})
    ranges.sort(key=lambda r: r["start"])  # 稳定排序：同起点页码优先（先收集）
    out: list[dict[str, Any]] = []
    last_end = -1
    for r in ranges:
        if r["start"] < last_end:
            continue
        out.append(r)
        last_end = r["end"]
    return out


def build_segments(text: str) -> list[dict[str, str]]:
    """高亮区间 → 渲染分段（concat 后恒等于原文）。"""
    segs: list[dict[str, str]] = []
    cursor = 0
    for r in find_ranges(text):
        if r["start"] > cursor:
            segs.append({"text": text[cursor:r["start"]], "type": "plain"})
        segs.append({"text": text[r["start"]:r["end"]], "type": r["type"]})
        cursor = r["end"]
    if cursor < len(text):
        segs.append({"text": text[cursor:], "type": "plain"})
    return segs


# ---------------------------------------------------------------------------
# 动作角标
# ---------------------------------------------------------------------------
def match_badges(text: str) -> list[str]:
    keys: list[str] = []
    for rule in BADGE_RULES:
        if any(w in text for w in rule["words"]) and rule["key"] not in keys:
            keys.append(rule["key"])
    return keys


# ---------------------------------------------------------------------------
# 主入口：原文 → 学科桶
# ---------------------------------------------------------------------------
def _make_item(text: str) -> dict[str, Any]:
    return {
        "id": f"it-{uuid.uuid4().hex[:8]}",
        "text": text,
        "badges": match_badges(text),
        "segments": build_segments(text),
    }


def parse_homework_text(raw_text: str) -> list[dict[str, Any]]:
    """老师发的作业原文 → 按学科分桶 + 拆条 + 角标 + 高亮。

    兜底纪律：识别不出学科词的整段落「待整理」卡，绝不静默丢弃条目。
    """
    text = normalize_group_text(str(raw_text or "").replace("\r\n", "\n").strip())
    if not text:
        return []

    anchors = find_anchors(text)
    segments: list[tuple[str, str]] = []
    if anchors:
        preamble = text[: anchors[0]["start"]]
        for i, a in enumerate(anchors):
            end = anchors[i + 1]["start"] if i + 1 < len(anchors) else len(text)
            body = re.sub(r"^[：:，,、\s]+", "", text[a["end"] : end])
            if body.strip():
                segments.append((a["subject_key"], body))
        cleaned = clean_preamble(preamble)
        # 开场白残长 ≥4 字才成卡（「各位家长好，今天作业：」这类整体丢弃）
        if len(cleaned) >= 4:
            segments.insert(0, ("notice", cleaned))
    else:
        segments.append((infer_subject(text), text))

    buckets: list[dict[str, Any]] = []

    def bucket_of(key: str) -> dict[str, Any]:
        for b in buckets:
            if b["key"] == key:
                return b
        meta = subject_meta(key)
        b = {"key": key, "label": meta["label"], "theme_key": meta["theme"], "items": []}
        buckets.append(b)
        return b

    for key, seg in segments:
        b = bucket_of(key)
        for item_text in split_segment_items(seg):
            badges = match_badges(item_text)
            # 跨学科句（"明天带美术水彩笔"）：仅带物条目迁入通知桶，宁可错归不丢条目
            if badges == ["bring"] and key != "notice":
                bucket_of("notice")["items"].append(_make_item(item_text))
            else:
                b["items"].append(_make_item(item_text))

    return [b for b in buckets if b["items"]]


# ---------------------------------------------------------------------------
# 存档归一 / 序列化（ID 契约）
# ---------------------------------------------------------------------------
def _gen_item_id() -> str:
    return f"it-{uuid.uuid4().hex[:8]}"


def normalize_subjects(subjects: Any, existing: Any = None) -> list[dict[str, Any]]:
    """清洗后台/解析器提交的学科结构：
    - items[].id 缺失时生成（管理端手工录入场景）
    - 编辑更新时按位置复用旧条目 id（条目数不变 → 勾选进度保留；结构变了 → 重新生成）
    """
    old_items: list[str] = []
    if isinstance(existing, list):
        for s in existing:
            for it in s.get("items") or []:
                old_items.append(str(it.get("id") or ""))
    cursor = 0

    def next_id() -> str:
        nonlocal cursor
        if cursor < len(old_items) and old_items[cursor]:
            cursor += 1
            return old_items[cursor - 1]
        return _gen_item_id()

    result: list[dict[str, Any]] = []
    for si, s in enumerate(subjects or []):
        if not isinstance(s, dict):
            continue
        items_in = s.get("items") or []
        items: list[dict[str, Any]] = []
        for ii, it in enumerate(items_in):
            if not isinstance(it, dict):
                continue
            text = str(it.get("text") or "")
            badges = [str(b) for b in (it.get("badges") or []) if b]
            segs = it.get("segments")
            segments = segs if isinstance(segs, list) and segs else build_segments(text)
            item_id = str(it.get("id") or "")
            if not item_id:
                # 有旧结构且条目总数一致 → 按位置复用；否则生成新 id
                old_total = sum(len(s2.get("items") or []) for s2 in existing) if isinstance(existing, list) else -1
                new_total = sum(len(s2.get("items") or []) for s2 in subjects) if isinstance(subjects, list) else -1
                item_id = next_id() if old_total == new_total else _gen_item_id()
            items.append({"id": item_id, "text": text, "badges": badges, "segments": segments})
        result.append({
            "key": str(s.get("key") or f"subject-{si}"),
            "label": str(s.get("label") or "作业"),
            "theme_key": str(s.get("theme_key") or ""),
            "items": items,
        })
    return result


def serialize_homework(doc: dict[str, Any]) -> dict[str, Any]:
    """文档 → 小程序/管理端契约体（_id 归一为 homework_id 字符串）。"""
    subjects = []
    total = 0
    for s in doc.get("subjects") or []:
        items = []
        for it in s.get("items") or []:
            items.append({
                "id": str(it.get("id") or ""),
                "text": str(it.get("text") or ""),
                "badges": [str(b) for b in it.get("badges") or []],
                "segments": [
                    {"text": str(seg.get("text") or ""), "type": str(seg.get("type") or "plain")}
                    for seg in it.get("segments") or []
                ],
            })
            total += 1
        subjects.append({
            "key": str(s.get("key") or ""),
            "label": str(s.get("label") or "作业"),
            "theme_key": str(s.get("theme_key") or ""),
            "items": items,
        })
    return {
        "homework_id": str(doc.get("_id") or doc.get("homework_id") or ""),
        "class_id": str(doc.get("class_id") or ""),
        "class_name": str(doc.get("class_name") or ""),
        "date": str(doc.get("date") or ""),
        "status": str(doc.get("status") or "published"),
        "raw_text": str(doc.get("raw_text") or ""),
        "subjects": subjects,
        "total_count": total,
        "updated_at": doc.get("updated_at") or 0,
        "created_at": doc.get("created_at") or 0,
    }


def serialize_class(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "class_id": str(doc.get("class_id") or ""),
        "name": str(doc.get("name") or ""),
        "grade": str(doc.get("grade") or ""),
        "created_at": doc.get("created_at") or 0,
    }


def today_str(now: time.struct_time | None = None) -> str:
    t = now or time.localtime()
    return time.strftime("%Y-%m-%d", t)


# ---------------------------------------------------------------------------
# Pydantic 请求模型（字段全给默认值，路由层手工校验返回 400 —— 项目惯例）
# ---------------------------------------------------------------------------
class HomeworkParseRequest(BaseModel):
    raw_text: str = Field("", description="作业原文（预览切分用）")


class HomeworkClassUpsertRequest(BaseModel):
    name: str = Field("", description="班级名称，如 三年二班")
    grade: str = Field("", description="年级，如 三年级")


class HomeworkUpsertRequest(BaseModel):
    class_id: str = Field("", description="班级 ID（必填）")
    date: str = Field("", description="作业日期 YYYY-MM-DD（必填）")
    raw_text: str = Field("", description="作业原文（subjects 缺省时用于自动切分）")
    subjects: list[dict[str, Any]] | None = Field(None, description="学科结构（缺省用 raw_text 自动切分）")
    status: str = Field("published", description="published | draft")
