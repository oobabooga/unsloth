"""Which scene photographs which PR, and what the shot is supposed to prove.

`expect` is the point of this file. A scene that runs cleanly and produces two
identical images is the default failure mode of this whole exercise -- a missed
click, the wrong dropdown, or a Studio that never rebuilt all look like "the PR
changed nothing". Writing down the expected difference BEFORE running turns that
silent failure into a checkable claim.

`needs_model` marks scenes that must load real weights. Those are slow and need a
GPU; the cheap ones (Hub listings only) should be developed first.

`parity` inverts all of that for a PR whose claim is that the UI does NOT change,
e.g. a pure performance fix. Identical halves become the thesis rather than the
default failure, so the driver flips its guards instead of being waved through
with `--allow-identical`: it requires the facts to MATCH, and requires the scene
to have returned content, because a scene that rendered nothing also produces two
matching halves. Set it on the plan; there is nothing to remember at the command
line. `expect` still carries the weight, and on a parity plan it must name
POSITIVE content both halves show, never "no difference".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ScenePlan:
    pr: int
    scene: str
    what: str                       # the UI surface photographed
    expect: str                     # the difference that MUST be visible
    kwargs: dict = field(default_factory=dict)
    needs_model: bool = False
    parity: bool = False            # the claim is that NOTHING changed
    verified: Optional[str] = None  # what was actually observed, once run


REGISTRY: dict[int, ScenePlan] = {}


def plan_for(pr: int) -> ScenePlan:
    if pr not in REGISTRY:
        raise KeyError(
            f"no scene registered for PR {pr}. Add a ScenePlan to REGISTRY with an "
            f"`expect` describing the difference the screenshot must show."
        )
    plan = REGISTRY[pr]
    # Checked HERE, before anything expensive. The driver imports the scene only
    # after resolving SHAs and installing, so a plan naming a module that does not
    # ship fails tens of minutes in, on a machine that has already built twice.
    if not (Path(__file__).resolve().parent / f"{plan.scene}.py").exists():
        raise FileNotFoundError(
            f"PR {pr} is registered against scene {plan.scene!r}, which does not exist "
            f"in {Path(__file__).resolve().parent}"
        )
    return plan


def missing_scenes() -> dict[int, str]:
    """Plans whose scene module does not ship, as `{pr: scene}`. For a test."""
    here = Path(__file__).resolve().parent
    return {pr: p.scene for pr, p in REGISTRY.items()
            if not (here / f"{p.scene}.py").exists()}
