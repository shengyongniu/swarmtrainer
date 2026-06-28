"""Render a `TrajectoryResult` for humans: console, markdown, and a plot.

The swarm dumps a fully serialized `TrajectoryResult`; this module turns that
into (a) a rich console summary for interactive runs, (b) a markdown report for
PR comments / files, (c) an optional matplotlib figure, and (d) a leaderboard
comparing tasks and brains. matplotlib is imported lazily so the package works
without the `plot` extra.
"""

from __future__ import annotations

import os
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from swarmtrainer.schema import Evaluation, TrajectoryResult


def _efficiency_of(eval_: Optional[Evaluation]) -> Optional[float]:
    """Pull the scaling efficiency out of an evaluation, if it has one."""
    if eval_ is None:
        return None
    g = eval_.grader("scaling_efficiency")
    if g is None:
        return None
    eff = g.diagnostics.get("efficiency")
    return float(eff) if eff is not None else None


def _responsible(record) -> str:
    return record.credit.responsible.value if record.credit else "-"


def render_console(result: TrajectoryResult, console: Optional[Console] = None) -> None:
    """Print a rich summary of a trajectory to the console."""
    console = console or Console()

    table = Table(title=f"SwarmTrainer trajectory: {result.task_id}", expand=False)
    table.add_column("Round", justify="right")
    table.add_column("Action")
    table.add_column("Reward", justify="right")
    table.add_column("Passed", justify="center")
    table.add_column("Responsible")
    for rec in result.rounds:
        ev = rec.evaluation
        reward = f"{ev.reward:.3f}" if ev else "-"
        passed = "[green]yes[/green]" if (ev and ev.passed) else "[red]no[/red]"
        action = rec.plan.action if rec.plan else "-"
        table.add_row(str(rec.round), action, reward, passed, _responsible(rec))
    console.print(table)

    baseline_reward = result.baseline_eval.reward if result.baseline_eval else 0.0
    final_reward = result.final_eval.reward if result.final_eval else 0.0
    base_eff = _efficiency_of(result.baseline_eval)
    final_eff = _efficiency_of(result.final_eval)

    summary = Table.grid(padding=(0, 2))
    summary.add_column(justify="right", style="bold")
    summary.add_column()
    solved = "[green]SOLVED[/green]" if result.solved else "[red]NOT SOLVED[/red]"
    summary.add_row("status", f"{solved}  ({result.stop_reason})")
    summary.add_row("backend", result.backend.value)
    summary.add_row("rounds used", str(result.rounds_used))
    summary.add_row("reward", f"baseline {baseline_reward:.3f} -> final {final_reward:.3f} "
                              f"(best {result.best_reward:.3f})")
    if base_eff is not None or final_eff is not None:
        summary.add_row(
            "scaling efficiency",
            f"baseline {base_eff if base_eff is None else f'{base_eff:.2f}'} -> "
            f"final {final_eff if final_eff is None else f'{final_eff:.2f}'}",
        )
    if result.credit_totals:
        credits = ", ".join(
            f"{a}={s:+.2f}" for a, s in sorted(result.credit_totals.items())
        )
        summary.add_row("credit totals", credits)
    summary.add_row("cost", f"${result.total_cost_usd:.4f}")
    summary.add_row("wall time", f"{result.total_wall_s:.1f}s")
    console.print(Panel(summary, title="summary", expand=False))


def render_markdown(result: TrajectoryResult) -> str:
    """Render the same information as markdown (for files / PR comments)."""
    baseline_reward = result.baseline_eval.reward if result.baseline_eval else 0.0
    final_reward = result.final_eval.reward if result.final_eval else 0.0
    base_eff = _efficiency_of(result.baseline_eval)
    final_eff = _efficiency_of(result.final_eval)

    lines: list[str] = []
    status = "SOLVED" if result.solved else "NOT SOLVED"
    lines.append(f"## SwarmTrainer: `{result.task_id}` — {status}")
    lines.append("")
    lines.append(f"- **backend**: {result.backend.value}")
    lines.append(f"- **stop reason**: {result.stop_reason}")
    lines.append(f"- **rounds used**: {result.rounds_used}")
    lines.append(
        f"- **reward**: baseline {baseline_reward:.3f} -> final {final_reward:.3f} "
        f"(best {result.best_reward:.3f})"
    )
    if base_eff is not None or final_eff is not None:
        b = "n/a" if base_eff is None else f"{base_eff:.2f}"
        f = "n/a" if final_eff is None else f"{final_eff:.2f}"
        lines.append(f"- **scaling efficiency**: baseline {b} -> final {f}")
    lines.append(f"- **cost**: ${result.total_cost_usd:.4f}")
    lines.append(f"- **wall time**: {result.total_wall_s:.1f}s")
    if result.credit_totals:
        credits = ", ".join(
            f"{a}={s:+.2f}" for a, s in sorted(result.credit_totals.items())
        )
        lines.append(f"- **credit totals**: {credits}")
    lines.append("")
    lines.append("| Round | Action | Reward | Passed | Responsible |")
    lines.append("| ---: | --- | ---: | :---: | --- |")
    for rec in result.rounds:
        ev = rec.evaluation
        reward = f"{ev.reward:.3f}" if ev else "-"
        passed = "yes" if (ev and ev.passed) else "no"
        action = rec.plan.action if rec.plan else "-"
        lines.append(
            f"| {rec.round} | {action} | {reward} | {passed} | {_responsible(rec)} |"
        )
    return "\n".join(lines) + "\n"


def plot_trajectory(result: TrajectoryResult, out_path: str) -> Optional[str]:
    """Save a PNG of reward-per-round and baseline-vs-final efficiency.

    Returns the written path, or None if matplotlib is unavailable.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    rounds = [rec.round for rec in result.rounds]
    rewards = [rec.evaluation.reward if rec.evaluation else 0.0 for rec in result.rounds]
    baseline_reward = result.baseline_eval.reward if result.baseline_eval else 0.0
    base_eff = _efficiency_of(result.baseline_eval)
    final_eff = _efficiency_of(result.final_eval)

    fig, (ax_reward, ax_eff) = plt.subplots(1, 2, figsize=(10, 4))

    ax_reward.axhline(baseline_reward, color="gray", linestyle="--", label="baseline")
    if rounds:
        ax_reward.plot(rounds, rewards, marker="o", color="tab:blue", label="reward")
    ax_reward.set_title(f"{result.task_id}: reward per round")
    ax_reward.set_xlabel("round")
    ax_reward.set_ylabel("reward")
    ax_reward.set_ylim(0, 1.05)
    ax_reward.legend()

    if base_eff is not None or final_eff is not None:
        labels = ["baseline", "final"]
        values = [base_eff or 0.0, final_eff or 0.0]
        ax_eff.bar(labels, values, color=["gray", "tab:green"])
        ax_eff.set_title("scaling efficiency")
        ax_eff.set_ylabel("efficiency")
        ax_eff.set_ylim(0, max(1.0, *values) * 1.1)
    else:
        ax_eff.text(0.5, 0.5, "no efficiency metric", ha="center", va="center")
        ax_eff.set_axis_off()

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def leaderboard(results: list[TrajectoryResult]) -> str:
    """Markdown leaderboard grouping runs by task and brain (one row each)."""
    lines: list[str] = []
    lines.append("# SwarmTrainer leaderboard")
    lines.append("")
    lines.append("| Task | Brain | Backend | Solved | Rounds | Best reward | Final efficiency | Cost |")
    lines.append("| --- | --- | --- | :---: | ---: | ---: | ---: | ---: |")
    for r in sorted(results, key=lambda r: (r.task_id, r.brain or "", r.backend.value)):
        eff = _efficiency_of(r.final_eval)
        eff_s = "n/a" if eff is None else f"{eff:.2f}"
        solved = "yes" if r.solved else "no"
        lines.append(
            f"| {r.task_id} | {r.brain or '-'} | {r.backend.value} | {solved} | "
            f"{r.rounds_used} | {r.best_reward:.3f} | {eff_s} | ${r.total_cost_usd:.4f} |"
        )
    return "\n".join(lines) + "\n"
