from fastapi import APIRouter

from sag_api.api.v1 import (
    activity,
    agents,
    answer_actions,
    attachments,
    auth,
    conflicts,
    decision,
    dify,
    dm_assistant,
    documents,
    handover,
    insights,
    jobs,
    knowledge,
    meeting_javis,
    mind_map,
    octx,
    openai,
    platform_operations,
    search,
    sources,
    system,
    universe,
)

api_router = APIRouter(prefix="/api/v1")
for _module in (
    auth,
    dify,
    sources,
    documents,
    insights,
    knowledge,
    jobs,
    search,
    agents,
    openai,
    activity,
    attachments,
    system,
    universe,
    octx,
    decision,
):
    api_router.include_router(_module.router)
api_router.include_router(documents.project_router)
api_router.include_router(conflicts.router)
api_router.include_router(conflicts.web_router)
api_router.include_router(handover.router)
api_router.include_router(dm_assistant.router)
api_router.include_router(meeting_javis.router)
api_router.include_router(mind_map.router)
api_router.include_router(answer_actions.project_share_router)
api_router.include_router(answer_actions.platform_feedback_router)
api_router.include_router(platform_operations.router)
api_router.include_router(search.global_router)

__all__ = ["api_router"]
