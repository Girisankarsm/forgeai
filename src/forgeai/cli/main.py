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
    typer.echo(f"[forge build] brief={brief!r} docs={docs!r} auto={auto} (M4+)")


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
    typer.echo(f"[forge eval] run_id={run_id!r} (M6+)")


@app.command()
def report(
    run_id: str = typer.Argument(..., help="Run ID to report on."),
) -> None:
    """Generate a report for a run."""
    typer.echo(f"[forge report] run_id={run_id!r} (M8+)")


if __name__ == "__main__":
    app()
