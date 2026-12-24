"""SSE streaming frame parser and concurrent TTFT / TPOT / P99 benchmark profiler."""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx


@dataclass
class SSEValidationResult:
    passed: bool
    frame_count: int
    saw_done: bool
    degraded: bool
    assembled_text: str
    errors: list[str] = field(default_factory=list)


def parse_and_validate_sse_body(raw_body: str, require_monotonic_seq: bool = True) -> SSEValidationResult:
    """Validate raw `text/event-stream` payload supporting both generic JSON frames and OpenAI delta chunks."""
    errors: list[str] = []
    seqs: list[int] = []
    pieces: list[str] = []
    saw_done = False
    degraded = False
    frame_count = 0

    blocks = [b.strip() for b in raw_body.split("\n\n") if b.strip()]
    for block in blocks:
        for line in block.splitlines():
            if line.startswith(":"):
                continue  # SSE comment / keep-alive
            if not line.startswith("data:"):
                errors.append(f"Invalid SSE line prefix: {line[:40]}")
                continue
            payload = line[len("data:") :].strip()
            if payload == "[DONE]":
                saw_done = True
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError as exc:
                errors.append(f"Truncated or malformed JSON chunk: {exc.msg}")
                continue

            frame_count += 1
            if "seq" in obj and isinstance(obj["seq"], int):
                seqs.append(obj["seq"])
            if obj.get("degraded") is True:
                degraded = True

            # Support both OpenAI `choices[0].delta.content` and generic `delta`
            if "choices" in obj and isinstance(obj["choices"], list) and obj["choices"]:
                delta_txt = obj["choices"][0].get("delta", {}).get("content") or ""
                pieces.append(str(delta_txt))
            elif "delta" in obj:
                pieces.append(str(obj["delta"]))

    if not saw_done:
        errors.append("Missing SSE [DONE] sentinel frame")
    if require_monotonic_seq and seqs and seqs != list(range(1, len(seqs) + 1)):
        errors.append(f"Out-of-order or gapped chunk sequence: {seqs}")

    return SSEValidationResult(
        passed=(len(errors) == 0 and frame_count > 0),
        frame_count=frame_count,
        saw_done=saw_done,
        degraded=degraded,
        assembled_text="".join(pieces),
        errors=errors,
    )


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


async def benchmark_sse_endpoint(
    client: httpx.AsyncClient,
    endpoint: str,
    request_body: dict[str, Any],
    total_requests: int = 32,
    concurrency: int = 8,
    headers: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Run concurrent streaming requests and collect TTFT, TPOT, E2E P95/P99, and token throughput."""
    sem = asyncio.Semaphore(concurrency)
    ttfts: list[float] = []
    tpots: list[float] = []
    e2es: list[float] = []
    total_chunks = 0
    error_count = 0
    t_start_all = time.perf_counter()

    async def worker() -> None:
        nonlocal total_chunks, error_count
        async with sem:
            t0 = time.perf_counter()
            t_first: Optional[float] = None
            chunks = 0
            saw_done = False
            try:
                async with client.stream("POST", endpoint, json=request_body, headers=headers) as resp:
                    if resp.status_code != 200:
                        error_count += 1
                        return
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[len("data:") :].strip()
                        if payload == "[DONE]":
                            saw_done = True
                            break
                        json.loads(payload)
                        chunks += 1
                        if t_first is None:
                            t_first = time.perf_counter()
            except Exception:
                error_count += 1
                return

            if not saw_done or t_first is None or chunks == 0:
                error_count += 1
                return

            t_end = time.perf_counter()
            ttft = (t_first - t0) * 1000.0
            e2e = (t_end - t0) * 1000.0
            tpot = ((t_end - t_first) * 1000.0) / max(1, chunks - 1)
            ttfts.append(ttft)
            tpots.append(tpot)
            e2es.append(e2e)
            total_chunks += chunks

    await asyncio.gather(*(worker() for _ in range(total_requests)))
    wall_s = max(time.perf_counter() - t_start_all, 1e-6)

    ttfts.sort()
    tpots.sort()
    e2es.sort()

    return {
        "total_requests": total_requests,
        "concurrency": concurrency,
        "completed": len(e2es),
        "errors": error_count,
        "chunks_per_sec": round(total_chunks / wall_s, 1),
        "ttft_p50_ms": _percentile(ttfts, 50),
        "ttft_p95_ms": _percentile(ttfts, 95),
        "ttft_p99_ms": _percentile(ttfts, 99),
        "tpot_avg_ms": round(statistics.mean(tpots), 3) if tpots else 0.0,
        "e2e_p95_ms": _percentile(e2es, 95),
        "e2e_p99_ms": _percentile(e2es, 99),
    }
