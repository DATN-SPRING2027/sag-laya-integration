"""CLI runner for M0 Cortex Evaluation Harness (smoke 5 cases or Project1 evaluation/*.jsonl)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

_API_ROOT = str(Path(__file__).resolve().parents[1])
if _API_ROOT not in sys.path:
    sys.path.insert(0, _API_ROOT)

from sag_api.cortex.eval_harness import (  # noqa: E402
    EvalSummary,
    compare_eval_runs,
    get_five_smoke_cases,
    load_project1_eval_cases,
    run_eval_suite,
    run_live_ai_chat_case,
)


async def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Run Cortex M0 AI-Chat Evaluation Harness")
    parser.add_argument("--suite", choices=["smoke", "project1"], default="smoke")
    parser.add_argument("--eval-dir", default="Dataset/Project1/evaluation")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--agent-id", default="")
    parser.add_argument("--thread-id", default="")
    parser.add_argument("--bearer-token", default="")
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--out", default="")
    parser.add_argument("--compare-baseline", default="", help="Path to baseline JSON summary to compare against")
    parser.add_argument("--dry-run", action="store_true", help="Validate and list cases without calling HTTP")
    args = parser.parse_args(argv)

    cases = (
        get_five_smoke_cases()
        if args.suite == "smoke"
        else load_project1_eval_cases(Path(args.eval_dir), split=args.split)
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "suite": args.suite,
                    "count": len(cases),
                    "unreviewed": sum(1 for c in cases if c.review_status == "unreviewed"),
                    "case_ids": [c.case_id for c in cases],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if not (args.agent_id and args.thread_id and args.bearer_token):
        print("Error: --agent-id, --thread-id, and --bearer-token are required unless --dry-run is set.", file=sys.stderr)
        return 2

    async def _runner(case):
        return await run_live_ai_chat_case(
            case,
            base_url=args.base_url,
            agent_id=args.agent_id,
            thread_id=args.thread_id,
            bearer_token=args.bearer_token,
        )

    summary, scores = await run_eval_suite(cases, runner=_runner, run_label=args.label)
    report: dict = {
        "summary": summary.model_dump(),
        "scores": [s.model_dump() for s in scores],
    }
    if args.compare_baseline:
        base_data = json.loads(Path(args.compare_baseline).read_text(encoding="utf-8"))
        base_summary = EvalSummary.model_validate(base_data["summary"])
        report["comparison"] = compare_eval_runs(base_summary, summary)

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main(sys.argv[1:])))
