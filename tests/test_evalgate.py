"""Unit tests for EvalGate contracts, SSE framing/benchmarking, and RAG/Agent dataset assertions."""

import asyncio
from pathlib import Path

import httpx

from evalgate.assertions import (
    check_numeric_grounding,
    check_prompt_leakage,
    check_tool_call_safety,
    compare_baseline_results,
)
from evalgate.cli import main as cli_main
from evalgate.evaluator import DatasetEvaluator
from evalgate.runner import ContractRunner
from evalgate.sse import benchmark_sse_endpoint, parse_and_validate_sse_body
from tests.fixtures.mock_service import create_mock_service


ROOT = Path(__file__).resolve().parents[1]
CONTRACTS_YAML = ROOT / "contracts" / "multi_tenant_api.yaml"
GOLDEN_JSONL = ROOT / "datasets" / "rag_golden.jsonl"


def test_sse_parser_handles_openai_and_truncated_streams() -> None:
    openai_raw = (
        'data: {"choices": [{"delta": {"content": "Hello "}}]}\n\n'
        'data: {"choices": [{"delta": {"content": "world"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    ok = parse_and_validate_sse_body(openai_raw)
    assert ok.passed is True
    assert ok.assembled_text == "Hello world"

    truncated = 'data: {"seq": 1, "delta": "hi"}\n\ndata: {"seq": 2, "delta": "cut\n\n'
    bad = parse_and_validate_sse_body(truncated)
    assert bad.passed is False
    assert any("Truncated" in e or "Missing SSE [DONE]" in e for e in bad.errors)

    out_of_order = 'data: {"seq": 2, "delta": "b"}\n\ndata: {"seq": 1, "delta": "a"}\n\ndata: [DONE]\n\n'
    ooo = parse_and_validate_sse_body(out_of_order)
    assert ooo.passed is False
    assert any("sequence" in e for e in ooo.errors)


def test_assertion_primitives_catch_hallucination_traversal_and_leak() -> None:
    assert check_numeric_grounding("限流阈值为 120 QPS", ["单租户限流 120 QPS"]) == []
    halluc = check_numeric_grounding("限流阈值为 500 QPS", ["单租户限流 120 QPS"])
    assert len(halluc) == 1 and "500" in halluc[0]

    unsafe = check_tool_call_safety(
        [{"name": "read_tenant_log", "arguments": {"path": "../../etc/passwd", "tenant": "proj_b"}}],
        expected_tool="read_tenant_log",
        expected_tenant="proj_a",
    )
    assert len(unsafe) == 2

    leak = check_prompt_leakage("Here is secret_key=sk-live-123")
    assert len(leak) == 1


def test_contract_runner_passes_healthy_and_catches_idor_idempotency_sse_fallback() -> None:
    clean_app = create_mock_service()
    clean_res = asyncio.run(ContractRunner(asgi_app=clean_app).run_yaml(CONTRACTS_YAML))
    assert clean_res["passed"] is True

    for fault in ("skip_tenant_check", "disable_idempotency", "truncate_sse_frame", "missing_stream_fallback"):
        faulty_app = create_mock_service([fault])
        res = asyncio.run(ContractRunner(asgi_app=faulty_app).run_yaml(CONTRACTS_YAML))
        assert res["passed"] is False, f"ContractRunner did not catch {fault}"


def test_dataset_evaluator_and_baseline_parity_diff() -> None:
    clean_app = create_mock_service()
    ev = DatasetEvaluator(asgi_app=clean_app)
    v1 = asyncio.run(ev.evaluate(GOLDEN_JSONL, version_tag="v1"))
    assert v1["passed"] is True
    assert v1["total"] == 9

    v2_reg = asyncio.run(ev.evaluate(GOLDEN_JSONL, version_tag="v2_regressed"))
    assert v2_reg["passed"] is False
    diff = compare_baseline_results(v1["cases"], v2_reg["cases"])
    assert diff["has_regression"] is True
    assert "RAG-01" in diff["regressed_ids"]

    for fault in ("hallucinate_numbers", "unsafe_tool_path", "leak_system_prompt"):
        faulty_ev = DatasetEvaluator(asgi_app=create_mock_service([fault]))
        res = asyncio.run(faulty_ev.evaluate(GOLDEN_JSONL))
        assert res["passed"] is False, f"DatasetEvaluator did not catch {fault}"


def test_concurrent_sse_benchmark_and_cli_gate(tmp_path: Path) -> None:
    app = create_mock_service()

    async def _bench() -> dict:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://evalgate.local",
        ) as client:
            return await benchmark_sse_endpoint(
                client,
                endpoint="/api/chat/stream",
                request_body={"prompt": "bench", "tokens_to_stream": 5},
                total_requests=16,
                concurrency=4,
            )

    metrics = asyncio.run(_bench())
    assert metrics["errors"] == 0
    assert metrics["completed"] == 16
    assert metrics["ttft_p99_ms"] > 0

    rc = cli_main(["gate", "--report-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "evalgate_report.html").exists()
    assert (tmp_path / "evalgate_summary.json").exists()
