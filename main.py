"""Scholar Admin API — FastAPI 主入口

接口拆分：
- 系统      → services/routes_system.py
- CRUD      → services/routes_crud.py
- 追踪/教材  → services/routes_tracking.py
- 学习状态   → services/routes_state.py
- 对话匹配   → services/routes_dialogue.py
- AI 识别   → services/routes_vision.py
- 教材构建   → services/routes_build.py
- 管理       → services/routes_admin.py
- 评估       → services/routes_eval.py
- AI 会话   → services/routes_ai.py（沉浸式会话 v2 异步生成）
- AI 会话 v3 → services/routes_ai_v3.py（新引擎面 /ai/session/v3，§11）
- AI 会话 v4 → services/routes/ai_v4.py（伪流式实验面 /ai/session/v4，api-contract §3.17）
- 语音合成   → services/routes_tts.py
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import PORT, RENDER_OUTPUT_DIR, RENDER_STATIC_URL_PREFIX, MATH_SCAN_DEBUG_ENABLED, REVIEW_RECOMMEND_ENABLED
from services.auth import require_debug_access, require_paid_user
from services.background_tasks import (
    start_dialogue_cleanup_loop,
    start_dialogue_gen_cleanup_loop,
    start_extension_cleanup_loop,
    start_session_cleanup_loop,
    start_session_v3_cleanup_loop,
    start_session_v4_cleanup_loop,
    start_translation_cleanup_loop,
    stop_all_loops,
)
from services.routes_system import router as system_router
from services.routes_crud import router as crud_router
from services.routes_tracking import router as tracking_router
from services.routes_state import router as state_router
from services.routes_dialogue import router as dialogue_router
from services.routes_vision import router as vision_router
from services.routes_build import router as build_router
from services.routes_admin import router as admin_router
from services.routes_conversation import router as conversation_router
from services.routes_eval import router as eval_router
from services.routes_ai import router as ai_router
from services.routes_ai_v3 import router as ai_v3_router
from services.routes.ai_v4 import router as ai_v4_router
from services.routes_dialogue_gen import router as dialogue_gen_router
from services.routes_evaluation import router as evaluation_router
from services.routes_training import router as training_router
from services.routes_tts import router as tts_router
from services.routes_planner import router as planner_router
from services.routes_math import router as math_router
from services.routes_math_debug import router as math_debug_router
from services.routes_english import router as english_router
from services.routes.extension import router as extension_router
from services.routes_review_recommend import router as review_recommend_router
from services.routes_lesson import router as lesson_router
from services.routes.homework import router as homework_router

# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("scholar-admin")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_: FastAPI):
    """应用生命周期：启动后台定时巡检（翻译/对话任务卡死恢复 + TTL 清理），关闭时取消。"""
    start_translation_cleanup_loop()
    start_dialogue_cleanup_loop()
    start_session_cleanup_loop()
    start_session_v3_cleanup_loop()
    start_session_v4_cleanup_loop()
    start_dialogue_gen_cleanup_loop()
    start_extension_cleanup_loop()
    try:
        yield
    finally:
        await stop_all_loops()


app = FastAPI(
    title="Scholar Admin API",
    description="学者管理后台 — 数据库 CRUD + AI 教材识别 + 对话匹配",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# 路由挂载
# 调用付费 AI 能力（ASR/LLM/TTS/视觉/评测/内容生成）的路由必须通过白名单鉴权；
# 基础数据路由（学习记录上报/查询等）保持开放，保证小程序基础功能可用。
# ---------------------------------------------------------------------------

# 免费/基础能力路由：保持开放
# （homework：小程序查询端无鉴权依赖（冷启动可用）；/homework/admin/* 由路由内
#   require_admin_access（X-Admin-Token）门控）
_FREE_ROUTERS = [
    system_router,
    crud_router,
    tracking_router,
    state_router,
    admin_router,
    lesson_router,
    homework_router,
]

# 付费 AI 能力路由：require_paid_user 白名单鉴权
_PAID_ROUTERS = [
    dialogue_router,
    vision_router,
    build_router,
    eval_router,
    evaluation_router,
    conversation_router,
    training_router,
    tts_router,
    planner_router,
    math_router,
    english_router,
    ai_router,
    ai_v3_router,
    ai_v4_router,
    dialogue_gen_router,
    extension_router,
]

for _router in _FREE_ROUTERS:
    app.include_router(_router)

for _router in _PAID_ROUTERS:
    app.include_router(_router, dependencies=[Depends(require_paid_user)])

# 数学错题识别 Admin 调试干跑（api-contract §3.15）
# 开关关 → 路由不注册（404 而非 403，避免信息泄露）
# 开关开 → require_debug_access 二级门控（token 校验）
# 复习推荐（v4 R4 第二段：AI 排序与理由；ADR-0016 修订 2026-09-21）
# 开关关 → 路由不注册（404）；开启后小程序按 groupId 合并 reason_text，失败/关闭一律回退规则排序
if REVIEW_RECOMMEND_ENABLED:
    app.include_router(review_recommend_router)
    logger.info("[review_recommend] router 已条件注册（REVIEW_RECOMMEND_ENABLED=1）")

if MATH_SCAN_DEBUG_ENABLED:
    app.include_router(
        math_debug_router, dependencies=[Depends(require_debug_access)]
    )
    logger.info("[scan][debug] math_debug_router 已条件注册（MATH_SCAN_DEBUG_ENABLED=1）")

# ---------------------------------------------------------------------------
# F3.2 练习纸渲染产物静态服务（PDF/PNG/预览图；目录启动时创建）
# file_refs 引用 RENDER_STATIC_URL_PREFIX（默认 /static/sheets）下的相对 URL
# ---------------------------------------------------------------------------

Path(RENDER_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
app.mount(
    RENDER_STATIC_URL_PREFIX,
    StaticFiles(directory=RENDER_OUTPUT_DIR),
    name="sheet_artifacts",
)

# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    logger.info(f"Starting server on port {PORT}...")
    uvicorn.run("main:app", host="0.0.0.0", port=PORT, reload=True)
