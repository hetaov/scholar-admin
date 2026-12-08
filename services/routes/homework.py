"""作业发布路由（班级维度，M2 只读版）

小程序端（免费，无登录依赖 —— 作业页冷启动可用，openid 与本模块无关）：
- GET /homework/class/{class_id}?date=YYYY-MM-DD   按班级取当日已发布作业
- GET /homework/classes                             班级列表（调试/入口选择）

管理端（scholar-admin-web 作业发布页，X-Admin-Token 门控）：
- POST /homework/admin/parse                原文预览切分（前端「自动切分」按钮）
- POST /homework/admin/classes              新建班级
- GET  /homework/admin/classes              班级列表
- PUT  /homework/admin/classes/{class_id}   改名（级联作业文档 class_name）
- DELETE /homework/admin/classes/{class_id} 删班（有作业时需 force）
- POST /homework/admin/homeworks            发布/更新当日作业（class_id+date upsert）
- GET  /homework/admin/homeworks            列表（class_id/date/status 筛选 + 分页）
- GET  /homework/admin/homeworks/{id}       详情
- PUT  /homework/admin/homeworks/{id}       更新
- DELETE /homework/admin/homeworks/{id}     删除

契约要点（scholar-skill/docs_v1/作业/独立作业页可行方案-v1.md §5.2）：
- 未发布（该班该日无 published 文档）返回 200 + subjects: []，**不用 404 表达没作业**。
- ID 契约：_id / item id 全部归一纯字符串（db.query 已归一 $oid，序列化层再兜底）。
- create 语义 = (class_id, date) upsert：一天一份，重复发布覆盖旧档（保留 created_at）。
"""
from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query

from services.auth import require_admin_access
from services.database import (
    HOMEWORK_CLASS_COLLECTION,
    HOMEWORK_COLLECTION,
)
from services.dependencies import get_db
from services.models.homework import (
    HomeworkClassUpsertRequest,
    HomeworkParseRequest,
    HomeworkUpsertRequest,
    VALID_DATE_RE,
    VALID_STATUSES,
    normalize_subjects,
    parse_homework_text,
    serialize_class,
    serialize_homework,
    today_str,
)

router = APIRouter(prefix="/homework", tags=["作业"])


def _now_ms() -> int:
    return int(time.time() * 1000)


async def _get_class(db, class_id: str) -> dict | None:
    res = await db.query(
        HOMEWORK_CLASS_COLLECTION, where={"class_id": class_id}, limit=1
    )
    records = res.get("records") or []
    return records[0] if records else None


def _validate_date(date: str) -> str:
    if not VALID_DATE_RE.match(date or ""):
        raise HTTPException(status_code=400, detail="日期格式必须是 YYYY-MM-DD")
    return date


# ---------------------------------------------------------------------------
# 小程序端（免费）
# ---------------------------------------------------------------------------
@router.get("/class/{class_id}")
async def get_class_homework(
    class_id: str,
    date: str = Query("", description="作业日期 YYYY-MM-DD，缺省取今天"),
):
    """按班级取当日已发布作业；未发布 → 200 + subjects: []（不用 404 表达没作业）。"""
    d = _validate_date(date) if date else today_str()
    db = get_db()
    res = await db.query(
        HOMEWORK_COLLECTION,
        where={"class_id": class_id, "date": d, "status": "published"},
        order=[{"field": "updated_at", "direction": "desc"}],
        limit=1,
    )
    records = res.get("records") or []
    if not records:
        return {
            "success": True,
            "data": {
                "homework_id": "",
                "class_id": class_id,
                "class_name": "",
                "date": d,
                "subjects": [],
                "total_count": 0,
            },
        }
    return {"success": True, "data": serialize_homework(records[0])}


@router.get("/class/{class_id}/history")
async def get_class_homework_history(
    class_id: str,
    limit: int = Query(30, ge=1, le=100, description="最多返回多少天的已发布作业"),
):
    """某班级的作业历史（仅 published，按日期倒序，轻量摘要供小程序回看）。"""
    db = get_db()
    res = await db.query(
        HOMEWORK_COLLECTION,
        where={"class_id": class_id, "status": "published"},
        order=[{"field": "date", "direction": "desc"}],
        limit=limit,
    )
    items = [
        {
            "homework_id": str(r.get("_id") or r.get("homework_id") or ""),
            "class_id": str(r.get("class_id") or ""),
            "class_name": str(r.get("class_name") or ""),
            "date": str(r.get("date") or ""),
            "total_count": sum(len(s.get("items") or []) for s in r.get("subjects") or []),
        }
        for r in res.get("records") or []
        if r.get("date")
    ]
    return {"success": True, "data": {"items": items, "total": len(items)}}


@router.get("/classes")
async def list_public_classes():
    """班级列表（小程序调试/入口选择用；无敏感信息）。"""
    db = get_db()
    res = await db.query(
        HOMEWORK_CLASS_COLLECTION,
        order=[{"field": "created_at", "direction": "desc"}],
        limit=200,
    )
    items = [serialize_class(r) for r in res.get("records") or []]
    return {"success": True, "data": {"items": items, "total": len(items)}}


# ---------------------------------------------------------------------------
# 管理端（X-Admin-Token 门控）
# ---------------------------------------------------------------------------
@router.post("/admin/parse")
async def parse_preview(
    req: HomeworkParseRequest,
    _: str = Depends(require_admin_access),
):
    """原文预览切分：管理端「自动切分」按钮调它，结果可人工修正后再发布。"""
    subjects = parse_homework_text(req.raw_text)
    return {"success": True, "data": {"subjects": subjects}}


@router.post("/admin/classes")
async def create_class(
    req: HomeworkClassUpsertRequest,
    _: str = Depends(require_admin_access),
):
    name = (req.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="班级名称不能为空")
    db = get_db()
    dup = await db.query(HOMEWORK_CLASS_COLLECTION, where={"name": name}, limit=1)
    if dup.get("records"):
        raise HTTPException(status_code=400, detail=f"班级「{name}」已存在")
    doc = {
        "class_id": f"cls-{uuid.uuid4().hex[:8]}",
        "name": name,
        "grade": (req.grade or "").strip(),
        "created_at": _now_ms(),
    }
    await db.insert(HOMEWORK_CLASS_COLLECTION, doc)
    return {"success": True, "data": serialize_class(doc)}


@router.get("/admin/classes")
async def list_admin_classes(_: str = Depends(require_admin_access)):
    db = get_db()
    res = await db.query(
        HOMEWORK_CLASS_COLLECTION,
        order=[{"field": "created_at", "direction": "desc"}],
        limit=200,
    )
    items = [serialize_class(r) for r in res.get("records") or []]
    return {"success": True, "data": {"items": items, "total": len(items)}}


@router.put("/admin/classes/{class_id}")
async def update_class(
    class_id: str,
    req: HomeworkClassUpsertRequest,
    _: str = Depends(require_admin_access),
):
    name = (req.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="班级名称不能为空")
    db = get_db()
    existing = await _get_class(db, class_id)
    if not existing:
        raise HTTPException(status_code=404, detail="班级不存在")
    await db.update(
        HOMEWORK_CLASS_COLLECTION,
        where={"class_id": class_id},
        data={"name": name, "grade": (req.grade or "").strip()},
    )
    # 级联：班级改名后，已发布的作业文档同步 class_name（小程序卡片标题取它）
    await db.update(
        HOMEWORK_COLLECTION,
        where={"class_id": class_id},
        data={"class_name": name},
        multi=True,
    )
    return {"success": True, "data": {"class_id": class_id, "name": name}}


@router.delete("/admin/classes/{class_id}")
async def delete_class(
    class_id: str,
    force: bool = Query(False, description="该班仍有作业时需 force=true 连带删除"),
    _: str = Depends(require_admin_access),
):
    db = get_db()
    existing = await _get_class(db, class_id)
    if not existing:
        raise HTTPException(status_code=404, detail="班级不存在")
    hw = await db.count(HOMEWORK_COLLECTION, where={"class_id": class_id})
    if hw and not force:
        raise HTTPException(
            status_code=400,
            detail=f"该班级下还有 {hw} 份作业，确认连带删除请加 force=true",
        )
    if hw:
        await db.delete(HOMEWORK_COLLECTION, where={"class_id": class_id}, multi=True)
    await db.delete(HOMEWORK_CLASS_COLLECTION, where={"class_id": class_id})
    return {"success": True, "deleted_class": class_id, "deleted_homeworks": hw}


@router.post("/admin/homeworks")
async def upsert_homework(
    req: HomeworkUpsertRequest,
    _: str = Depends(require_admin_access),
):
    """发布/更新某班某日的作业（class_id + date 唯一，重复发布即覆盖）。"""
    class_id = (req.class_id or "").strip()
    if not class_id:
        raise HTTPException(status_code=400, detail="class_id 不能为空")
    d = _validate_date(req.date or "")
    status = req.status or "published"
    if status not in VALID_STATUSES:
        raise HTTPException(status_code=400, detail="status 只能是 published | draft")

    db = get_db()
    cls = await _get_class(db, class_id)
    if not cls:
        raise HTTPException(status_code=400, detail=f"班级不存在：{class_id}")

    subjects_in = req.subjects if req.subjects is not None else None
    if subjects_in is None:
        subjects_in = parse_homework_text(req.raw_text)
        if not subjects_in:
            raise HTTPException(
                status_code=400, detail="未能从原文解析出作业条目，请检查内容或手工录入"
            )
    subjects_in = [
        s for s in subjects_in if isinstance(s, dict)
    ]

    existing_res = await db.query(
        HOMEWORK_COLLECTION,
        where={"class_id": class_id, "date": d},
        order=[{"field": "updated_at", "direction": "desc"}],
        limit=1,
    )
    existing_records = existing_res.get("records") or []
    existing_doc = existing_records[0] if existing_records else None

    subjects = normalize_subjects(subjects_in, existing_doc.get("subjects") if existing_doc else None)
    total = sum(len(s["items"]) for s in subjects)
    if not total:
        raise HTTPException(status_code=400, detail="作业条目为空，无法发布")

    fields = {
        "class_id": class_id,
        "class_name": str(cls.get("name") or ""),
        "date": d,
        "raw_text": str(req.raw_text or ""),
        "subjects": subjects,
        "status": status,
        "total_count": total,
        "updated_at": _now_ms(),
    }
    if existing_doc:
        homework_id = str(existing_doc["_id"])
        await db.update(HOMEWORK_COLLECTION, where=_id_where(homework_id), data=fields)
        doc = dict(existing_doc)
        doc.update(fields)
    else:
        fields["created_at"] = _now_ms()
        inserted = await db.insert(HOMEWORK_COLLECTION, fields)
        homework_id = (inserted.get("ids") or [""])[0]
        if not homework_id:
            # 云托管 NoSQL 的 _id 由服务端生成，insert 返回的 ids 为空串；
            # 按同一唯一键回查补齐（本地假 DB 自行生成 id，掩盖过这个差异）。
            created = await db.query(
                HOMEWORK_COLLECTION,
                where={"class_id": class_id, "date": d},
                order=[{"field": "updated_at", "direction": "desc"}],
                limit=1,
            )
            records = created.get("records") or []
            homework_id = str(records[0]["_id"]) if records else ""
        doc = {"_id": homework_id, **fields}
    return {"success": True, "data": serialize_homework(doc)}


@router.get("/admin/homeworks")
async def list_homeworks(
    class_id: str = Query("", description="按班级筛选"),
    date: str = Query("", description="按日期筛选 YYYY-MM-DD"),
    status: str = Query("", description="published | draft，缺省全部"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    _: str = Depends(require_admin_access),
):
    where: dict = {}
    if class_id:
        where["class_id"] = class_id
    if date:
        where["date"] = date
    if status:
        where["status"] = status
    db = get_db()
    res = await db.query(
        HOMEWORK_COLLECTION,
        where=where,
        order=[
            {"field": "date", "direction": "desc"},
            {"field": "updated_at", "direction": "desc"},
        ],
        offset=(page - 1) * page_size,
        limit=page_size,
    )
    records = [serialize_homework(r) for r in res.get("records") or []]
    return {"total": res.get("total", 0), "page": page, "page_size": page_size, "records": records}


_HEX_RE = set("0123456789abcdefABCDEF")


def _id_where(homework_id: str) -> dict:
    """按 _id 匹配作业。

    CloudBase NoSQL 的 _id 是服务端生成的 ObjectId，用字符串等值过滤**命不中**
    （列表能返回 24 位 hex，只是序列化时 str(_id) 的结果）。查询/更新/删除必须用
    Extended JSON 的 {"$oid": "..."} 形式；非 24 位 hex（本地假库/自定义 id）才按字符串。
    """
    hid = (homework_id or "").strip()
    if len(hid) == 24 and all(c in _HEX_RE for c in hid):
        return {"_id": {"$oid": hid}}
    return {"_id": hid}


@router.get("/admin/homeworks/{homework_id}")
async def get_homework(
    homework_id: str,
    _: str = Depends(require_admin_access),
):
    db = get_db()
    res = await db.query(HOMEWORK_COLLECTION, where=_id_where(homework_id), limit=1)
    records = res.get("records") or []
    if not records:
        raise HTTPException(status_code=404, detail="作业不存在")
    return {"success": True, "data": serialize_homework(records[0])}


@router.put("/admin/homeworks/{homework_id}")
async def update_homework(
    homework_id: str,
    req: HomeworkUpsertRequest,
    _: str = Depends(require_admin_access),
):
    db = get_db()
    res = await db.query(HOMEWORK_COLLECTION, where=_id_where(homework_id), limit=1)
    records = res.get("records") or []
    if not records:
        raise HTTPException(status_code=404, detail="作业不存在")
    doc = records[0]

    status = req.status or doc.get("status") or "published"
    if status not in VALID_STATUSES:
        raise HTTPException(status_code=400, detail="status 只能是 published | draft")
    d = _validate_date(req.date) if (req.date or "").strip() else str(doc.get("date"))
    class_id = (req.class_id or "").strip() or str(doc.get("class_id"))

    fields: dict = {"status": status, "date": d, "class_id": class_id, "updated_at": _now_ms()}
    if (req.raw_text or "").strip():
        fields["raw_text"] = req.raw_text
    if req.class_id and req.class_id != str(doc.get("class_id")):
        cls = await _get_class(db, req.class_id)
        if not cls:
            raise HTTPException(status_code=400, detail=f"班级不存在：{req.class_id}")
        fields["class_name"] = str(cls.get("name") or "")
    if req.subjects is not None:
        subjects_in = [s for s in req.subjects if isinstance(s, dict)]
        subjects = normalize_subjects(subjects_in, doc.get("subjects"))
        if not sum(len(s["items"]) for s in subjects):
            raise HTTPException(status_code=400, detail="作业条目为空，无法保存")
        fields["subjects"] = subjects
        fields["total_count"] = sum(len(s["items"]) for s in subjects)

    await db.update(HOMEWORK_COLLECTION, where=_id_where(homework_id), data=fields)
    doc = dict(doc)
    doc.update(fields)
    return {"success": True, "data": serialize_homework(doc)}


@router.delete("/admin/homeworks/{homework_id}")
async def delete_homework(
    homework_id: str,
    _: str = Depends(require_admin_access),
):
    db = get_db()
    res = await db.delete(HOMEWORK_COLLECTION, where=_id_where(homework_id))
    if not res.get("deleted_count"):
        raise HTTPException(status_code=404, detail="作业不存在")
    return {"success": True, "deleted": homework_id}
