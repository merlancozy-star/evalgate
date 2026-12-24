"""Command-line entry point for EvalGate supporting external `--base-url` or built-in self-test."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Optional

import httpx

from evalgate.assertions import compare_baseline_results
from evalgate.evaluator import DatasetEvaluator, write_reports
from evalgate.runner import ContractRunner
from evalgate.sse import benchmark_sse_endpoint


def default_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_self_test_app() -> Any:
    root = default_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from tests.fixtures.mock_service import create_mock_service

    return create_mock_service()


async def _run_gate(
    base_url: Optional[str],
    contracts_path: Path,
    dataset_path: Path,
    report_dir: Optional[Path],
    concurrency: int = 8,
    requests_count: int = 32,
) -> dict[str, Any]:
    asgi_app = None if base_url else _load_self_test_app()
    effective_url = base_url or "http://evalgate.local"

    contract_res = await ContractRunner(base_url=effective_url, asgi_app=asgi_app).run_yaml(contracts_path)
    evaluator = DatasetEvaluator(base_url=effective_url, asgi_app=asgi_app)
    baseline_eval = await evaluator.evaluate(dataset_path, version_tag="v1")
    candidate_eval = await evaluator.evaluate(dataset_path, version_tag="v1")
    parity = compare_baseline_results(baseline_eval["cases"], candidate_eval["cases"])

    if asgi_app is not None:
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi_app), base_url=effective_url, timeout=15.0)
    else:
        client = httpx.AsyncClient(base_url=effective_url, timeout=15.0)

    async with client:
        bench_res = await benchmark_sse_endpoint(
            client,
            endpoint="/api/chat/stream",
            request_body={"prompt": "stream latency probe", "tokens_to_stream": 6},
            total_requests=requests_count,
            concurrency=concurrency,
        )

    if report_dir is not None:
        write_reports(report_dir, contract_res, candidate_eval, bench_res, parity)

    overall = (
        contract_res["passed"]
        and candidate_eval["passed"]
        and bench_res["errors"] == 0
        and not parity["has_regression"]
    )
    return {
        "overall_passed": overall,
        "contracts": f"{contract_res['passed_count']}/{contract_res['total']}",
        "dataset": f"{candidate_eval['passed_count']}/{candidate_eval['total']}",
        "ttft_p99_ms": bench_res["ttft_p99_ms"],
        "tpot_avg_ms": bench_res["tpot_avg_ms"],
        "chunks_per_sec": bench_res["chunks_per_sec"],
    }


def main(argv: Optional[list[str]] = None) -> int:
    root = default_root()
    parser = argparse.ArgumentParser(prog="evalgate", description="EvalGate API/SSE & LLM Evaluation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("contracts", help="Run declarative YAML API & SSE contract checks")
    p_c.add_argument("--base-url", default=None, help="Target HTTP base URL (omit to run local self-test fixture)")
    p_c.add_argument("--file", type=Path, default=root / "contracts" / "multi_tenant_api.yaml")

    p_e = sub.add_parser("eval", help="Evaluate endpoint against JSONL golden dataset")
    p_e.add_argument("--base-url", default=None)
    p_e.add_argument("--dataset", type=Path, default=root / "datasets" / "rag_golden.jsonl")
    p_e.add_argument("--version-tag", default="v1")

    p_b = sub.add_parser("bench", help="Run concurrent SSE streaming TTFT/TPOT benchmark")
    p_b.add_argument("--base-url", default=None)
    p_b.add_argument("--endpoint", default="/api/chat/stream")
    p_b.add_argument("--requests", type=int, default=32)
    p_b.add_argument("--concurrency", type=int, default=8)

    p_g = sub.add_parser("gate", help="Run full quality gate and emit HTML/JSON reports")
    p_g.add_argument("--base-url", default=None)
    p_g.add_argument("--contracts", type=Path, default=root / "contracts" / "multi_tenant_api.yaml")
    p_g.add_argument("--dataset", type=Path, default=root / "datasets" / "rag_golden.jsonl")
    p_g.add_argument("--report-dir", type=Path, default=root / "reports")

    args = parser.parse_args(argv)

    if args.cmd == "contracts":
        app = None if args.base_url else _load_self_test_app()
        res = asyncio.run(ContractRunner(base_url=args.base_url or "http://evalgate.local", asgi_app=app).run_yaml(args.file))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["passed"] else 1

    if args.cmd == "eval":
        app = None if args.base_url else _load_self_test_app()
        res = asyncio.run(
            DatasetEvaluator(base_url=args.base_url or "http://evalgate.local", asgi_app=app).evaluate(
                args.dataset, version_tag=args.version_tag
            )
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["passed"] else 1

    if args.cmd == "bench":
        app = None if args.base_url else _load_self_test_app()
        url = args.base_url or "http://evalgate.local"
        client = (
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=url, timeout=15.0)
            if app is not None
            else httpx.AsyncClient(base_url=url, timeout=15.0)
        )

        async def _do_bench() -> dict[str, Any]:
            async with client:
                return await benchmark_sse_endpoint(
                    client,
                    endpoint=args.endpoint,
                    request_body={"prompt": "benchmark", "tokens_to_stream": 6},
                    total_requests=args.requests,
                    concurrency=args.concurrency,
                )

        res = asyncio.run(_do_bench())
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["errors"] == 0 else 1

    if args.cmd == "gate":
        res = asyncio.run(_run_gate(args.base_url, args.contracts, args.dataset, args.report_dir))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["overall_passed"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
