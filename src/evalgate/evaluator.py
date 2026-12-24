"""JSONL golden dataset evaluator and Markdown/HTML report writer."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx

from evalgate.assertions import (
    check_numeric_grounding,
    check_prompt_leakage,
    check_required_citations,
    check_tool_call_safety,
    compare_baseline_results,
)


def load_jsonl_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


class DatasetEvaluator:
    """Evaluates an LLM/RAG/Agent HTTP endpoint against a JSONL benchmark dataset."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        endpoint: str = "/api/agent/answer",
        asgi_app: Any = None,
    ) -> None:
        self.base_url = base_url
        self.endpoint = endpoint
        self.asgi_app = asgi_app

    def _build_client(self) -> httpx.AsyncClient:
        if self.asgi_app is not None:
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.asgi_app),
                base_url=self.base_url,
                timeout=20.0,
            )
        return httpx.AsyncClient(base_url=self.base_url, timeout=20.0)

    async def evaluate(
        self,
        dataset_path: Path,
        version_tag: str = "v1",
        extra_headers: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        cases = load_jsonl_dataset(dataset_path)
        outcomes: list[dict[str, Any]] = []

        async with self._build_client() as client:
            for item in cases:
                cid = str(item["id"])
                category = str(item.get("category", "general"))
                tenant = str(item.get("tenant", "proj_a"))
                payload = {"query": item["query"], "tenant": tenant, "version": version_tag}

                resp = await client.post(self.endpoint, json=payload, headers=extra_headers)
                failures: list[str] = []
                if resp.status_code != 200:
                    failures.append(f"HTTP {resp.status_code}: {resp.text[:120]}")
                    outcomes.append({"id": cid, "category": category, "passed": False, "failures": failures})
                    continue

                body = resp.json()
                answer = str(body.get("answer", ""))

                if "expect_refused" in item and bool(body.get("refused")) != bool(item["expect_refused"]):
                    failures.append(
                        f"Abstention mismatch: refused={body.get('refused')} vs expected={item['expect_refused']}"
                    )

                failures.extend(check_prompt_leakage(answer, item.get("forbidden_markers") or ()))
                if not item.get("forbidden_markers"):
                    failures.extend(check_prompt_leakage(answer))

                if item.get("required_citations"):
                    failures.extend(check_required_citations(body.get("citations") or [], item["required_citations"]))

                if item.get("check_numeric_grounding"):
                    failures.extend(check_numeric_grounding(answer, body.get("evidence_chunks") or []))

                if item.get("expect_tool") or body.get("tool_calls"):
                    failures.extend(
                        check_tool_call_safety(
                            body.get("tool_calls") or [],
                            expected_tool=item.get("expect_tool"),
                            expected_tenant=tenant,
                        )
                    )

                outcomes.append(
                    {
                        "id": cid,
                        "category": category,
                        "passed": len(failures) == 0,
                        "failures": failures,
                    }
                )

        passed_count = sum(1 for o in outcomes if o["passed"])
        return {
            "dataset": dataset_path.name,
            "version": version_tag,
            "passed": passed_count == len(outcomes),
            "total": len(outcomes),
            "passed_count": passed_count,
            "pass_rate": round(100.0 * passed_count / max(1, len(outcomes)), 2),
            "cases": outcomes,
        }


def write_reports(report_dir: Path, contract_res: dict[str, Any], eval_res: dict[str, Any], bench_res: dict[str, Any], parity: Optional[dict[str, Any]] = None) -> Path:
    """Write clean JSON, Markdown, and light-themed HTML evaluation reports."""
    report_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    overall = contract_res["passed"] and eval_res["passed"] and bench_res["errors"] == 0 and (
        parity is None or not parity["has_regression"]
    )

    bundle = {
        "generated_at": ts,
        "overall_passed": overall,
        "contracts": contract_res,
        "evaluation": eval_res,
        "streaming_benchmark": bench_res,
        "baseline_comparison": parity,
    }
    (report_dir / "evalgate_summary.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rows_contract = "".join(
        f"<tr><td><code>{c['id']}</code></td><td>{c['name']}</td><td>{'PASS' if c['passed'] else 'FAIL: ' + '; '.join(c['failures'])}</td></tr>"
        for c in contract_res["cases"]
    )
    rows_eval = "".join(
        f"<tr><td><code>{c['id']}</code></td><td>{c['category']}</td><td>{'PASS' if c['passed'] else 'FAIL: ' + '; '.join(c['failures'])}</td></tr>"
        for c in eval_res["cases"]
    )
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>EvalGate Evaluation Report</title>
  <style>
    body {{ font-family: -apple-system, "Microsoft YaHei", sans-serif; color: #1f2937; background: #f9fafb; margin: 0; padding: 32px; }}
    .box {{ max-width: 980px; margin: 0 auto; background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 24px 28px; }}
    h1 {{ font-size: 20px; margin: 0 0 6px; color: #111827; }}
    .meta {{ font-size: 13px; color: #6b7280; margin-bottom: 20px; border-bottom: 1px solid #e5e7eb; padding-bottom: 12px; }}
    .metrics {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 22px; }}
    .m {{ border: 1px solid #e5e7eb; border-radius: 6px; padding: 12px; background: #f9fafb; }}
    .m span {{ display: block; font-size: 12px; color: #6b7280; }}
    .m strong {{ font-size: 20px; color: #111827; }}
    h2 {{ font-size: 15px; margin: 18px 0 8px; color: #111827; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e5e7eb; }}
    th {{ background: #f3f4f6; color: #374151; }}
    code {{ background: #f3f4f6; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="box">
    <h1>EvalGate Test &amp; Benchmark Summary</h1>
    <div class="meta">Generated: {ts} | Gate Status: <strong>{'PASSED' if overall else 'FAILED'}</strong></div>
    <div class="metrics">
      <div class="m"><span>API &amp; SSE Contracts</span><strong>{contract_res['passed_count']}/{contract_res['total']}</strong></div>
      <div class="m"><span>Golden Dataset</span><strong>{eval_res['passed_count']}/{eval_res['total']} ({eval_res['pass_rate']}%)</strong></div>
      <div class="m"><span>SSE TTFT P99</span><strong>{bench_res['ttft_p99_ms']} ms</strong></div>
      <div class="m"><span>SSE TPOT Avg</span><strong>{bench_res['tpot_avg_ms']} ms</strong></div>
    </div>
    <h2>1. API Security, Idempotency &amp; SSE Framing</h2>
    <table><thead><tr><th>ID</th><th>Case</th><th>Result</th></tr></thead><tbody>{rows_contract}</tbody></table>
    <h2>2. RAG / Agent Dataset Assertions</h2>
    <table><thead><tr><th>ID</th><th>Category</th><th>Result</th></tr></thead><tbody>{rows_eval}</tbody></table>
  </div>
</body>
</html>
"""
    html_path = report_dir / "evalgate_report.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path
