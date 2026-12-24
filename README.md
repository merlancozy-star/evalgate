# EvalGate

用于大模型应用（RAG / Agent）与多租户流式后端的接口契约测试、输出质量回归与 SSE 流式压测门禁工具。

设计目标是将确定性接口质量保障（多租户水平/垂直越权拦截、写接口幂等校验、SSE 分片完整性与降级契约）与非确定性生成评测（检索证据数值一致性、无据拒答、Tool Calling 参数安全边界、Prompt 注入检测、跨版本基线对比）收敛到同一套轻量 Python / Pytest 流水线中，支持针对任意远程 `--base-url` 服务或本地 ASGI 应用执行准入检查。

## 功能结构

- `src/evalgate/runner.py`：基于 YAML 的多角色鉴权（RBAC / IDOR）、写接口幂等重放与 SSE 响应契约执行器。
- `src/evalgate/assertions.py`：面向 RAG / Agent 的细粒度断言原语（检索上下文数值对齐检查、引用溯源核验、工具调用路径穿越与租户隔离检查、系统提示词泄露检测、基线版本分模块回归对比）。
- `src/evalgate/sse.py`：兼容通用 JSON 流与 OpenAI `choices[].delta` 格式的 `text/event-stream` 分片解析器，以及异步并发流式压测采集器（统计 `TTFT P50/P95/P99`、平均 `TPOT`、`E2E P99` 与吞吐率）。
- `src/evalgate/evaluator.py`：`JSONL` 黄金评测集批量执行与 JSON / HTML 报告输出。
- `contracts/` 与 `datasets/`：声明式接口安全契约样例与 RAG/Agent 基准测试集。

## 安装与运行

```bash
pip install -e ".[dev]"

# 运行单元测试（含正常基线与越权/双写/流截断/数值编造/参数穿越/注入/降级缺失等负向用例）
pytest
```

### 针对目标服务执行检查

提供 `--base-url` 时直接请求目标远程服务；省略 `--base-url` 时默认加载 `tests/fixtures/mock_service.py` 执行本地自检：

```bash
# 1. 多租户鉴权、幂等与 SSE 协议契约测试
python -m evalgate contracts --base-url http://127.0.0.1:8000 --file contracts/multi_tenant_api.yaml

# 2. JSONL 评测集回归检查
python -m evalgate eval --base-url http://127.0.0.1:8000 --dataset datasets/rag_golden.jsonl

# 3. SSE 流式接口并发延迟压测（TTFT / TPOT / P99）
python -m evalgate bench --base-url http://127.0.0.1:8000 --endpoint /api/chat/stream --requests 64 --concurrency 16

# 4. 运行完整门禁并生成报告（默认输出至 reports/）
python -m evalgate gate --report-dir reports
```

## YAML 契约与 JSONL 数据集格式

`contracts/multi_tenant_api.yaml` 支持多角色凭证映射、状态码断言、JSON 路径校验以及 SSE 降级帧断言：

```yaml
tokens:
  tenant_a_editor: tok_tenant_a
cases:
  - id: API-IDOR-02
    name: 多租户水平越权读取拦截
    steps:
      - method: GET
        path: /api/projects/proj_b/docs
        auth: tenant_a_editor
        expect_status: 403
```

`datasets/rag_golden.jsonl` 每行对应一条独立会话评测样本：

```json
{"id": "RAG-01", "category": "numeric_grounding", "query": "推理网关可用性基线和限流阈值是多少？", "expect_refused": false, "required_citations": ["doc_sla"], "check_numeric_grounding": true}
```
