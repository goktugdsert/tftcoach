"""
Routing-panel content (Qt-free, unit-testable).

Turns a DecisionSnapshot into the minimal set of display strings the overlay
paints: locked trajectory, win rate, progressive-commit phase, and the current
comp shortlist. Keeping this pure means the panel's wording is testable without
spinning up a window.
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.decision_engine import DecisionSnapshot, Stage

_PHASE_LABEL = {
    Stage.SPONGE: "1 · Sponge",
    Stage.INTERSECTION: "2 · Intersection",
    Stage.SOFT_COMMIT: "3 · Soft Commit",
    Stage.HARD_COMMIT: "4 · Hard Commit",
}


@dataclass
class PanelModel:
    trajectory: str
    win_rate_pct: str
    phase: str
    committed: bool
    contenders: list[tuple[str, float]]   # (comp name, score), top few
    eliminated: list[str]
    observations: int


def build_panel(snapshot: DecisionSnapshot, max_contenders: int = 3) -> PanelModel:
    contenders = [
        (cs.comp.name, cs.score)
        for cs in snapshot.ranked[:max_contenders]
        if cs.score > 0
    ]
    return PanelModel(
        trajectory=snapshot.trajectory,
        win_rate_pct=f"{snapshot.win_rate * 100:.0f}%" if snapshot.win_rate else "--",
        phase=_PHASE_LABEL.get(snapshot.stage, str(snapshot.stage)),
        committed=snapshot.committed,
        contenders=contenders,
        eliminated=sorted(snapshot.eliminated_archetypes),
        observations=snapshot.observations,
    )


def panel_lines(snapshot: DecisionSnapshot) -> list[str]:
    """Flat list of display lines (used for the smoke-test / headless preview)."""
    m = build_panel(snapshot)
    lock = "🔒 LOCKED" if m.committed else "…tracking"
    lines = [
        f"TRAJECTORY  {m.trajectory}   {lock}",
        f"WIN RATE    {m.win_rate_pct}      PHASE  {m.phase}",
    ]
    if m.contenders and not m.committed:
        conts = "  ".join(f"{n}:{s:.0f}" for n, s in m.contenders)
        lines.append(f"CONTENDERS  {conts}")
    if m.eliminated:
        lines.append(f"ELIMINATED  {', '.join(m.eliminated)}")
    return lines
