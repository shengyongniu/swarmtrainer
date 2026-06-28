"""Typer CLI for SwarmTrainer.

Commands:
  list-tasks   enumerate the bundled tasks
  doctor       check the environment (torch, langgraph, backend, brain)
  run          run the recursive swarm on a task and save the trajectory
  report       re-render a saved trajectory JSON
  leaderboard  render a leaderboard across saved trajectory JSONs

The CPU path (rule_based brain + local_cpu backend) needs zero cloud setup.
"""

from __future__ import annotations

import json
import os
from typing import Optional

import typer
from rich.console import Console
from rich.live import Live
from rich.table import Table

from swarmtrainer import report as report_mod
from swarmtrainer.backends import make_backend
from swarmtrainer.brain import make_brain
from swarmtrainer.graph import run_task
from swarmtrainer.schema import Budget, TrajectoryResult
from swarmtrainer.tasks_loader import list_task_ids, load_task

app = typer.Typer(
    help="A recursive multi-agent system that makes PyTorch DDP code correct and fast.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


@app.command("list-tasks")
def list_tasks() -> None:
    """List the bundled distributed-training tasks."""
    ids = list_task_ids()
    if not ids:
        console.print("[yellow]no tasks found[/yellow]")
        raise typer.Exit(code=1)
    table = Table(title="SwarmTrainer tasks")
    table.add_column("id", style="bold")
    table.add_column("title")
    table.add_column("graders")
    for tid in ids:
        spec, _ = load_task(tid)
        table.add_row(tid, spec.title, ", ".join(spec.graders))
    console.print(table)


@app.command()
def doctor(
    backend: str = typer.Option("local_cpu", help="backend to healthcheck"),
    brain: str = typer.Option("rule_based", help="brain to check"),
    bedrock_model_id: Optional[str] = typer.Option(
        None, help="override the Bedrock model id (defaults to Claude Opus)"
    ),
) -> None:
    """Check that the runtime can actually run the swarm."""
    table = Table(title="SwarmTrainer doctor")
    table.add_column("check", style="bold")
    table.add_column("status")
    table.add_column("detail")

    ok_all = True

    def check(name: str, ok: bool, detail: str) -> None:
        nonlocal ok_all
        ok_all = ok_all and ok
        status = "[green]ok[/green]" if ok else "[red]FAIL[/red]"
        table.add_row(name, status, detail)

    try:
        import torch

        check("torch", True, f"torch {torch.__version__}")
    except Exception as exc:
        check("torch", False, str(exc))

    try:
        import langgraph  # noqa: F401

        check("langgraph", True, "importable")
    except Exception as exc:
        check("langgraph", False, str(exc))

    try:
        be = make_backend(backend)
        be_ok, be_detail = be.healthcheck()
        check(f"backend:{backend}", be_ok, be_detail)
    except Exception as exc:
        check(f"backend:{backend}", False, str(exc))

    try:
        br = make_brain(brain, model_id=bedrock_model_id)
        detail = f"{br.name} (cost/call ${br.approx_cost_per_call_usd})"
        model = getattr(br, "model_id", None)
        if model:
            detail += f", model {model}"
        check(f"brain:{brain}", True, detail)
    except Exception as exc:
        check(f"brain:{brain}", False, str(exc))

    n_tasks = len(list_task_ids())
    check("tasks", n_tasks > 0, f"{n_tasks} task(s) bundled")

    console.print(table)
    if ok_all:
        console.print("[green]swarmtrainer is healthy[/green]")
    else:
        console.print("[red]swarmtrainer has problems[/red]")
        raise typer.Exit(code=1)


@app.command()
def run(
    task_id: str = typer.Argument(..., help="task id (see `swarmtrainer list-tasks`)"),
    brain: str = typer.Option("rule_based", help="rule_based | bedrock"),
    bedrock_model_id: Optional[str] = typer.Option(
        None, help="override the Bedrock model id (defaults to Claude Opus)"
    ),
    backend: str = typer.Option("local_cpu", help="local_cpu | ec2_ssm"),
    nproc: int = typer.Option(2, help="world size (processes / fake GPUs)"),
    max_rounds: int = typer.Option(6, help="max recursive rounds"),
    max_usd: float = typer.Option(5.0, help="budget cap in USD"),
    out: Optional[str] = typer.Option(None, help="path to write the trajectory JSON"),
    plot: bool = typer.Option(True, "--plot/--no-plot", help="save a PNG next to the JSON"),
    instance_id: Optional[str] = typer.Option(None, help="EC2 instance id (ec2_ssm)"),
    s3_bucket: Optional[str] = typer.Option(None, help="S3 bucket for staging (ec2_ssm)"),
    region: str = typer.Option("us-east-1", help="AWS region (ec2_ssm)"),
    remote_python: Optional[str] = typer.Option(None, help="remote python path (ec2_ssm)"),
) -> None:
    """Run the recursive swarm on a task and save the trajectory."""
    backend_kwargs: dict = {}
    if backend in ("ec2_ssm", "ec2", "ssm"):
        if not instance_id or not s3_bucket:
            console.print("[red]ec2_ssm backend needs --instance-id and --s3-bucket[/red]")
            raise typer.Exit(code=2)
        backend_kwargs = {"instance_id": instance_id, "s3_bucket": s3_bucket, "region": region}
        if remote_python:
            backend_kwargs["remote_python"] = remote_python

    be = make_backend(backend, **backend_kwargs)
    br = make_brain(brain, model_id=bedrock_model_id)
    budget = Budget(max_rounds=max_rounds, max_usd=max_usd)

    rows: list[tuple[str, str]] = []

    def render() -> Table:
        t = Table(title=f"running {task_id} (brain={brain}, backend={backend}, nproc={nproc})")
        t.add_column("stage", style="bold")
        t.add_column("detail")
        for stage, detail in rows[-12:]:
            t.add_row(stage, detail)
        return t

    with Live(render(), console=console, refresh_per_second=8) as live:
        def on_event(stage: str, payload: dict) -> None:
            rows.append((stage, json.dumps(payload, default=str)))
            live.update(render())

        result = run_task(task_id, br, be, budget=budget, nproc=nproc, on_event=on_event)

    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            f.write(result.model_dump_json(indent=2))
        console.print(f"[dim]wrote trajectory -> {out}[/dim]")
        if plot:
            png = os.path.splitext(out)[0] + ".png"
            written = report_mod.plot_trajectory(result, png)
            if written:
                console.print(f"[dim]wrote plot -> {written}[/dim]")
            else:
                console.print("[dim]matplotlib not installed; skipping plot[/dim]")

    report_mod.render_console(result, console)
    if not result.solved:
        raise typer.Exit(code=1)


def _load_result(path: str) -> TrajectoryResult:
    with open(path) as f:
        return TrajectoryResult.model_validate_json(f.read())


@app.command()
def report(
    result_json: str = typer.Argument(..., help="path to a saved trajectory JSON"),
    plot: bool = typer.Option(False, "--plot/--no-plot", help="also write a PNG"),
) -> None:
    """Re-render a saved trajectory JSON."""
    result = _load_result(result_json)
    report_mod.render_console(result, console)
    if plot:
        png = os.path.splitext(result_json)[0] + ".png"
        written = report_mod.plot_trajectory(result, png)
        if written:
            console.print(f"[dim]wrote plot -> {written}[/dim]")
        else:
            console.print("[dim]matplotlib not installed; skipping plot[/dim]")


@app.command()
def leaderboard(
    result_json: list[str] = typer.Argument(..., help="saved trajectory JSON files"),
) -> None:
    """Render a leaderboard across saved trajectory JSONs."""
    results = [_load_result(p) for p in result_json]
    console.print(report_mod.leaderboard(results))


if __name__ == "__main__":
    app()
