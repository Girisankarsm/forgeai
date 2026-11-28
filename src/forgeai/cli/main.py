"""ForgeAI CLI — entry point for all forge commands."""

import typer

app = typer.Typer(
    name="forge",
    help="ForgeAI: agent that builds agents.",
    no_args_is_help=True,
)


@app.command()
def build(
    brief: str = typer.Argument(..., help="One-paragraph brief describing the agent."),
    docs: str = typer.Option(".", "--docs", "-d", help="Folder of documents."),
    run_id: str = typer.Option("", "--run-id", help="Resume an existing run."),
    auto: bool = typer.Option(False, "--auto", help="Non-interactive mode."),
) -> None:
    """Build an agent from a brief and document folder."""
    import asyncio
    import shutil
    import time
    import uuid
    from pathlib import Path

    from forgeai.llm.guard import verify_llm_production_guard
    from forgeai.llm.ollama import OllamaClient
    from forgeai.orchestrator.orchestrator import Orchestrator
    from forgeai.settings import get_settings

    settings = get_settings()
    actual_run_id = run_id or f"run_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    run_dir = settings.run_dir(actual_run_id)
    docs_dir = run_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    src_docs = Path(docs)
    if src_docs.exists():
        if src_docs.is_dir():
            for f in src_docs.glob("*"):
                if f.is_file():
                    shutil.copy2(f, docs_dir / f.name)
        elif src_docs.is_file():
            shutil.copy2(src_docs, docs_dir / src_docs.name)

    (run_dir / "brief.txt").write_text(brief, encoding="utf-8")

    llm = OllamaClient(base_url=settings.ollama_base_url, timeout=settings.request_timeout)
    verify_llm_production_guard(llm)

    orchestrator = Orchestrator(
        run_dir=run_dir,
        llm=llm,
        settings=settings,
        resume=bool(run_id),
        review_requirements=not auto,
    )

    typer.secho(f"\n=== FORGE BUILD: {actual_run_id} ===", bold=True)
    typer.echo(f"Brief: {brief[:120]}...")
    typer.echo(f"Docs folder: {docs}")
    typer.echo(f"Run folder: {run_dir}\n")

    async def _execute() -> None:
        async for event in orchestrator.run():
            ev = event.event
            data = event.data
            if ev == "stage_started":
                typer.secho(f"[{data.get('stage', '').upper()}] Started...", fg=typer.colors.CYAN)
            elif ev == "stage_done":
                typer.secho(f"[{data.get('stage', '').upper()}] Done", fg=typer.colors.GREEN)
            elif ev == "stage_skipped":
                typer.secho(
                    f"[{data.get('stage', '').upper()}] Skipped (cached)", fg=typer.colors.YELLOW
                )
            elif ev == "stage_failed":
                typer.secho(
                    f"[{data.get('stage', '').upper()}] FAILED: {data.get('error')}",
                    fg=typer.colors.RED,
                )
            elif ev == "log":
                typer.echo(f"  {data.get('msg', '')}")
            elif ev == "run_finished":
                typer.secho(
                    f"\n[BUILD COMPLETE] Artifacts written to {run_dir}",
                    bold=True,
                    fg=typer.colors.BRIGHT_GREEN,
                )

    asyncio.run(_execute())


@app.command()
def chat(
    agent: str = typer.Argument(..., help="Path to agent_final.json or agent_vN.json."),
) -> None:
    """Chat interactively with a generated agent definition."""
    import asyncio
    from pathlib import Path

    from forgeai.core.models import AgentDefinition
    from forgeai.llm.ollama import OllamaClient
    from forgeai.retrieval.hybrid import HybridRetriever
    from forgeai.runner.chat_runner import ChatRunner
    from forgeai.settings import get_settings

    agent_path = Path(agent)
    if not agent_path.exists():
        typer.secho(f"Error: Agent file not found at {agent_path}", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    settings = get_settings()
    data = agent_path.read_text()
    agent_def = AgentDefinition.model_validate_json(data)

    run_dir = agent_path.parent
    retriever = HybridRetriever.load(run_dir)
    client = OllamaClient(base_url=settings.ollama_base_url)
    runner = ChatRunner(
        definition=agent_def,
        retriever=retriever,
        client=client,
        model=settings.default_model,
    )

    typer.secho(f"\n=== FORGE CHAT: {agent_def.name} (v{agent_def.iteration}) ===", bold=True)
    typer.echo(f"Scope: {agent_def.system_prompt[:120]}...")
    typer.echo(f"Active tools: {[t.name for t in agent_def.tools] or 'None'}")
    typer.echo("Type 'exit' or press Ctrl+C to quit.\n")

    async def _loop() -> None:
        while True:
            try:
                user_msg = typer.prompt("You")
                if user_msg.strip().lower() in ("exit", "quit", "q"):
                    break
                resp = await runner.chat(user_msg)
                contract = resp.contract

                refusal_badge = " [REFUSED]" if contract.refusal_flag else ""
                typer.secho(f"\n{agent_def.name}{refusal_badge}:", bold=True, fg=typer.colors.CYAN)
                typer.echo(contract.answer)

                if contract.tool_calls_made:
                    typer.secho(
                        f"Tools called: {', '.join(contract.tool_calls_made)}",
                        fg=typer.colors.YELLOW,
                    )

                if contract.citations:
                    typer.secho("Citations:", dim=True)
                    for idx, c in enumerate(contract.citations, 1):
                        span_info = f"{c.source_file} ({c.span_start}-{c.span_end})"
                        typer.secho(
                            f'  [{idx}] {span_info}: "{c.text_preview}"',
                            dim=True,
                        )
                typer.echo("")
            except (KeyboardInterrupt, EOFError):
                break

    asyncio.run(_loop())
    typer.echo("\nSession ended.")


@app.command()
def eval(
    run_id: str = typer.Argument(..., help="Run ID to evaluate."),
) -> None:
    """Re-run evaluation on a completed run."""
    import asyncio
    import json
    import re

    from forgeai.core.models import AgentDefinition, IterationScore, Scorecard
    from forgeai.judge.judge_stage import run_judge
    from forgeai.judge.types import JudgeCaseInput, JudgeCitation
    from forgeai.llm.guard import verify_llm_production_guard
    from forgeai.llm.ollama import OllamaClient
    from forgeai.retrieval.hybrid import HybridRetriever
    from forgeai.runner.chat_runner import ChatRunner
    from forgeai.settings import get_settings

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
        typer.secho("Error: Invalid run ID.", fg=typer.colors.RED)
        raise typer.Exit(code=2)

    settings = get_settings()
    run_dir = settings.runs_dir / run_id
    agent_path = run_dir / "agent_final.json"
    eval_path = run_dir / "evalset.json"
    if not run_dir.is_dir() or not agent_path.is_file() or not eval_path.is_file():
        typer.secho(
            "Error: Run must contain agent_final.json and evalset.json before evaluation.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    async def _evaluate() -> None:
        agent = AgentDefinition.model_validate_json(agent_path.read_text(encoding="utf-8"))
        raw_eval = json.loads(eval_path.read_text(encoding="utf-8"))
        raw_cases = raw_eval.get("cases")
        if not isinstance(raw_cases, list) or not raw_cases:
            raise ValueError("evalset.json must contain a non-empty cases array.")

        llm = OllamaClient(base_url=settings.ollama_base_url, timeout=settings.request_timeout)
        verify_llm_production_guard(llm)
        retriever = HybridRetriever.load(run_dir)
        runner = ChatRunner(
            definition=agent,
            retriever=retriever,
            client=llm,
            model=settings.default_model,
        )
        cases: list[JudgeCaseInput] = []
        citations_by_case: dict[str, list[JudgeCitation]] = {}
        for index, raw_case in enumerate(raw_cases, 1):
            if not isinstance(raw_case, dict):
                raise ValueError(f"Eval case {index} is not an object.")
            case_id = str(raw_case.get("id") or f"case-{index:03d}")
            question = raw_case.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Eval case {case_id} has no question.")
            retrieved = await retriever.retrieve(
                question,
                client=llm,
                top_k=agent.retrieval.top_k,
                hybrid_alpha=agent.retrieval.hybrid_alpha,
                min_score=agent.retrieval.min_score,
            )
            citations = [
                JudgeCitation(
                    chunk_id=result.chunk.chunk_id,
                    text=result.chunk.text,
                    source_file=result.chunk.source_file,
                    score=result.score,
                )
                for result in retrieved
            ]
            citations_by_case[case_id] = citations
            runner.reset()
            response = await runner.chat(question)
            cited_ids = {citation.chunk_id for citation in response.contract.citations}
            citation_indices = [
                position
                for position, citation in enumerate(citations)
                if citation.chunk_id in cited_ids
            ]
            cases.append(
                JudgeCaseInput(
                    case_id=case_id,
                    question=question,
                    expected_answer=str(raw_case.get("expected_answer", "")),
                    actual_answer=response.contract.answer,
                    citation_indices=citation_indices,
                    out_of_scope=bool(
                        raw_case.get("must_refuse")
                        or raw_case.get("is_out_of_scope")
                        or raw_case.get("out_of_scope")
                    ),
                    expected_tool_calls=raw_case.get("expected_tool_calls", []),
                    actual_tool_calls=response.contract.tool_calls_made,
                )
            )

        output_dir = run_dir / "evaluation"
        outputs, calibration = await run_judge(
            cases,
            citations_by_case,
            llm,
            output_dir=output_dir,
            judge_model=settings.judge_model,
            trace_dir=run_dir,
            ci_seed=42,
        )
        report_data = json.loads((output_dir / "judge_report.json").read_text(encoding="utf-8"))
        summary = report_data["summary"]
        scorecard = Scorecard(
            run_id=run_id,
            final_score=summary["mean_score"],
            ci_seed=42,
            iterations=[
                IterationScore(
                    iteration=0,
                    score_mean=summary["mean_score"],
                    score_ci_low=summary["pass_rate_ci_low"],
                    score_ci_high=summary["pass_rate_ci_high"],
                    n_cases=summary["n"],
                    n_passed=summary["passed"],
                    pass_rate=summary["pass_rate"],
                    n_failing=summary["failed"],
                    judge_agreement=calibration.pearson_r,
                    judge_unavailable_count=summary["judge_unavailable_count"],
                )
            ],
        )
        (output_dir / "scorecard.json").write_text(
            scorecard.model_dump_json(indent=2), encoding="utf-8"
        )
        typer.echo(
            f"Evaluated {len(outputs)} cases; mean score "
            f"{summary['mean_score']:.4f}, pass rate {summary['pass_rate']:.4f}, "
            f"judge unavailable {summary['judge_unavailable_count']}."
        )
        typer.echo(f"Results: {output_dir}")

    try:
        asyncio.run(_evaluate())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.secho(f"Error: Evaluation failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc


@app.command()
def report(
    run_id: str = typer.Argument(..., help="Run ID to report on."),
) -> None:
    """Generate a report for a run."""
    import json
    import re

    from forgeai.core.models import AgentDefinition, Scorecard
    from forgeai.orchestrator.reporter import generate_markdown_report
    from forgeai.settings import get_settings

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
        typer.secho("Error: Invalid run ID.", fg=typer.colors.RED)
        raise typer.Exit(code=2)
    settings = get_settings()
    run_dir = settings.runs_dir / run_id
    agent_path = run_dir / "agent_final.json"
    if not run_dir.is_dir() or not agent_path.is_file():
        typer.secho("Error: Run or final agent artifact was not found.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    try:
        agent = AgentDefinition.model_validate_json(agent_path.read_text(encoding="utf-8"))
        evaluation_dir = run_dir / "evaluation"
        scorecard_path = evaluation_dir / "scorecard.json"
        if not scorecard_path.exists():
            scorecard_path = run_dir / "scorecard.json"
        scorecard = (
            Scorecard.model_validate_json(scorecard_path.read_text(encoding="utf-8"))
            if scorecard_path.exists()
            else None
        )
        judge_path = evaluation_dir / "judge_report.json"
        if not judge_path.exists():
            judge_path = run_dir / "judge_report.json"
        judge_data = (
            json.loads(judge_path.read_text(encoding="utf-8")) if judge_path.exists() else None
        )
        changelog_path = run_dir / "optimizer_changelog.json"
        changelog = (
            json.loads(changelog_path.read_text(encoding="utf-8"))
            if changelog_path.exists()
            else []
        )
        run_config_path = run_dir / "run_config.json"
        run_config = (
            json.loads(run_config_path.read_text(encoding="utf-8"))
            if run_config_path.exists()
            else {}
        )
        markdown = generate_markdown_report(
            run_dir,
            agent.name,
            scorecard=scorecard,
            judge_data=judge_data,
            changelog_data=changelog,
            builder_model=run_config.get("builder_model", settings.default_model),
            judge_model=run_config.get("judge_model", settings.judge_model),
        )
        report_path = run_dir / "report.md"
        report_path.write_text(markdown, encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.secho(f"Error: Report generation failed: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Report written to {report_path}")


if __name__ == "__main__":
    app()
