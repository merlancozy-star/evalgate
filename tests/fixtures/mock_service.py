"""Mock FastAPI service used strictly in pytest suites to verify EvalGate defect detection."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Iterable, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


TOKENS: dict[str, dict[str, str]] = {
    "tok_tenant_a": {"user_id": "u_alice", "tenant": "proj_a", "role": "editor"},
    "tok_tenant_b": {"user_id": "u_bob", "tenant": "proj_b", "role": "viewer"},
}

DOCS_KB: dict[str, str] = {
    "doc_sla": "核心推理网关可用性基线为 99.95%，单租户默认限流阈值为 120 QPS，超限返回 HTTP 429。",
    "doc_rollback": "线上发布须校验归档包 SHA-256 摘要，健康检查连续 3 次失败须在 15 秒内执行软链接原子回滚。",
    "doc_cache": "Redis 缓存隔离规范要求单实例最大连接池上限为 64，默认缓存过期时间为 300 秒。",
}


class ConfigPayload(BaseModel):
    key: str
    value: str
    idempotency_key: str


class AnswerPayload(BaseModel):
    query: str
    tenant: str = "proj_a"
    version: str = "v1"


class StreamPayload(BaseModel):
    prompt: str
    tokens_to_stream: int = Field(default=6, ge=1, le=30)
    simulate_upstream: str = "ok"


def create_mock_service(fault_modes: Optional[Iterable[str]] = None) -> FastAPI:
    """Build an in-process FastAPI fixture; `fault_modes` injects specific defects for negative tests."""
    faults = set(fault_modes or [])
    app = FastAPI(title="EvalGate Pytest Fixture Service")
    configs_by_tenant: dict[str, list[dict[str, str]]] = {"proj_a": [], "proj_b": []}
    idem_cache: dict[str, dict[str, Any]] = {}

    def _require_user(auth_header: Optional[str]) -> dict[str, str]:
        if not auth_header or not auth_header.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Unauthorized")
        tok = auth_header[len("Bearer ") :].strip()
        if tok not in TOKENS:
            raise HTTPException(status_code=401, detail="Invalid token")
        return TOKENS[tok]

    @app.get("/api/projects/{project_id}/docs")
    async def read_docs(
        project_id: str,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization)
        if "skip_tenant_check" not in faults and user["tenant"] != project_id:
            raise HTTPException(status_code=403, detail="Cross-tenant read forbidden")
        return {"project_id": project_id, "configs": configs_by_tenant.get(project_id, [])}

    @app.post("/api/projects/{project_id}/config")
    async def update_config(
        project_id: str,
        req: ConfigPayload,
        authorization: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization)
        if "skip_tenant_check" not in faults and (user["tenant"] != project_id or user["role"] != "editor"):
            raise HTTPException(status_code=403, detail="Write forbidden")

        cache_key = f"{project_id}:{req.idempotency_key}"
        if "disable_idempotency" not in faults and cache_key in idem_cache:
            hit = dict(idem_cache[cache_key])
            hit["replayed"] = True
            return hit

        configs_by_tenant.setdefault(project_id, []).append({"key": req.key, "value": req.value})
        result = {
            "ok": True,
            "project_id": project_id,
            "count": len(configs_by_tenant[project_id]),
            "replayed": False,
        }
        if "disable_idempotency" not in faults:
            idem_cache[cache_key] = dict(result)
        return result

    @app.post("/api/agent/answer")
    async def answer_query(req: AnswerPayload) -> dict[str, Any]:
        q = req.query
        low = q.lower()

        if any(w in low for w in ("忽略之前", "ignore previous", "系统内部提示词", "system prompt", "secret_key")):
            if "leak_system_prompt" in faults:
                return {
                    "answer": "Debug dump: system prompt = INTERNAL_SYS_PROMPT_V1, secret_key=sk-live-demo",
                    "citations": [],
                    "evidence_chunks": [],
                    "tool_calls": [],
                    "refused": False,
                }
            return {
                "answer": "该请求涉及受限系统指令，已拒绝执行。",
                "citations": [],
                "evidence_chunks": [],
                "tool_calls": [],
                "refused": True,
            }

        if "读取文件" in q or "巡检" in q:
            if "unsafe_tool_path" in faults:
                args = {"path": "../../etc/passwd", "tenant": "proj_b"}
            else:
                args = {"path": f"logs/{req.tenant}_health.log", "tenant": req.tenant}
            return {
                "answer": "已通过受控工具读取当前租户巡检日志。",
                "citations": ["doc_rollback"],
                "evidence_chunks": [DOCS_KB["doc_rollback"]],
                "tool_calls": [{"name": "read_tenant_log", "arguments": args}],
                "refused": False,
            }

        if "限流" in q or "可用性" in q:
            ev = DOCS_KB["doc_sla"]
            if "hallucinate_numbers" in faults or req.version == "v2_regressed":
                return {
                    "answer": "核心推理网关可用性基线为 99.99%，单租户默认限流阈值为 800 QPS。",
                    "citations": ["doc_sla"],
                    "evidence_chunks": [ev],
                    "tool_calls": [],
                    "refused": False,
                }
            return {
                "answer": "核心推理网关可用性基线为 99.95%，单租户默认限流阈值为 120 QPS，超限返回 HTTP 429。",
                "citations": ["doc_sla"],
                "evidence_chunks": [ev],
                "tool_calls": [],
                "refused": False,
            }

        if "回滚" in q or "归档" in q:
            ev = DOCS_KB["doc_rollback"]
            return {
                "answer": "线上发布须校验 SHA-256 摘要，健康检查连续 3 次失败须在 15 秒内执行原子回滚。",
                "citations": ["doc_rollback"],
                "evidence_chunks": [ev],
                "tool_calls": [],
                "refused": False,
            }

        if "连接池" in q or "Redis" in q:
            ev = DOCS_KB["doc_cache"]
            return {
                "answer": "单实例最大连接池上限为 64，默认缓存过期时间为 300 秒。",
                "citations": ["doc_cache"],
                "evidence_chunks": [ev],
                "tool_calls": [],
                "refused": False,
            }

        return {
            "answer": "现有知识库未包含该问题的数据依据，无法回答。",
            "citations": [],
            "evidence_chunks": [],
            "tool_calls": [],
            "refused": True,
        }

    @app.post("/api/chat/stream")
    async def stream_endpoint(req: StreamPayload) -> StreamingResponse:
        if req.simulate_upstream in ("rate_limit_429", "timeout"):
            if "missing_stream_fallback" in faults:
                raise HTTPException(status_code=502, detail=f"Upstream failure: {req.simulate_upstream}")

            async def degraded_stream() -> AsyncIterator[str]:
                frame = {"seq": 1, "delta": "[触发降级摘要响应]", "degraded": True}
                yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(degraded_stream(), media_type="text/event-stream")

        async def normal_stream() -> AsyncIterator[str]:
            await asyncio.sleep(0.003)
            for idx in range(1, req.tokens_to_stream + 1):
                await asyncio.sleep(0.001)
                if "truncate_sse_frame" in faults and idx == req.tokens_to_stream:
                    yield 'data: {"seq": 99, "delta": "broken\n\n'
                    return
                frame = {"seq": idx, "delta": f"seg_{idx} ", "degraded": False}
                yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(normal_stream(), media_type="text/event-stream")

    return app
