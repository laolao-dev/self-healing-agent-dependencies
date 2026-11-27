# self-healing-agent-dependencies

Experiments on detecting agent workflow regressions caused by MCP tool schema and description drift, using recorded baseline traces to select minimal regression suites.

**Status:** Experimental, not maintained

## Why

When an upstream MCP tool changes its parameter schema or natural-language description, ordinary unit tests often stay green while agent tool selection silently degrades. Re-running an entire end-to-end agent evaluation suite on every tool update is slow and expensive. This repository explores whether tool-call lineage from baseline traces can isolate only the affected evaluations (`v1`–`v3`) and where automated rollback/repair breaks down.

## Quickstart

Requires Python 3.12+. Use a fresh virtual environment from the repository root:

```sh
python -m venv .venv
# Activate .venv for your shell (e.g. .\.venv\Scripts\Activate.ps1 on PowerShell or source .venv/bin/activate)
python -m pip install -r requirements-v1.txt
python v1/run_experiment.py
python -m pytest v1/tests -q

python -m pip install -r requirements-v2-v3.txt
python v2/smoke.py
python -m pytest v2/tests v3/tests -q
```

All commands above run locally with deterministic fixtures (`0` paid API calls; `11` unit tests total across `v1`–`v3`).

## Findings

Summary metrics and per-stage boundaries are recorded in [evidence/historical-summary.json](evidence/historical-summary.json) and [VALIDATION.md](VALIDATION.md):

- **V1 (local MCP stdio loop, 4 workflows):** Mutating `mcp.support.lookup_ticket`'s description leaves unit tests passing while breaking `2/4` behavior checks; trace-based selection (`selection_source = "baseline observed tool_calls"`) selects the exact `2` affected workflows with `0` manual dependency annotations, and prescribed description rollback restores `4/4`.
- **V2 (Deep Agents graph replay, 24 filesystem cases, 3 interface mutations):** Trace-indexed selection cut median suite runtime by **`73.3%`** (`115.9 ms → 31.0 ms`) at **`1.0` precision and `1.0` regression recall** across the three controlled mutations.
- **V3 (stochastic tool-selection comparison):** Dependency localization reached `1.0` precision/recall across `180` recorded evaluations (`120` true positives, `60` true negatives), **but automated repair on semantic description narrowing was `INCONCLUSIVE`** (`status = "PASS_WITH_REPAIR_INCONCLUSIVE"`).

## Limitations

- **Not an automated repair tool:** V1's rollback is prescribed, and V3's stochastic description-mutation repair was inconclusive; this repository does not provide general self-healing for arbitrary tool drift.
- **Controlled replay & small scope:** V1 and V2 use deterministic routers/replay models rather than live frontier LLMs, covering 4 synthetic workflows (V1) and 4 filesystem tools under 3 controlled mutations (V2/V3).
- **Excluded local-model driver:** V3 includes the portable stochastic comparison/selection module (`v3/src/stochastic_validation.py`) and historical summary, without the machine-specific local-model runner.
- **Unmaintained research archive:** Released as a completed experimental record (`v0.1.0`); dependencies in `requirements-*.txt` are not actively updated.

## License

No license yet (see [RIGHTS.md](RIGHTS.md)).
