"""
Strategy layer for the Crokinole AI.
Classifies shots, identifies targets, and generates human-readable explanations.
"""

import math
from dataclasses import dataclass
from .board_state import (BoardState, DiscState, CENTER, DISC_RADIUS,
                          ZONE_15_RADIUS, ZONE_10_RADIUS, ZONE_5_RADIUS)
from .shot import Shot
from .evaluator import RobustEvaluation


@dataclass
class ShotPlan:
    """Complete shot plan with strategy and explanation."""
    shot: Shot
    evaluation: RobustEvaluation
    strategy_type: str              # "20_attempt", "attack", "place", "combo", "defend"
    target_disc: DiscState | None   # which opponent disc is targeted
    explanation: str                # human-readable strategy notes


def _find_closest_opponent_disc(board: BoardState, shot: Shot) -> DiscState | None:
    """Find which opponent disc the shot is most likely aimed at."""
    player = board.current_player
    opp_discs = board.opponent_discs()
    if not opp_discs:
        return None

    sx, sy, _ = shot.get_start_xy(player)
    aim_rad = shot.get_aim_rad(player)
    aim_dx = math.cos(aim_rad)
    aim_dy = math.sin(aim_rad)

    best_disc = None
    best_dist = float("inf")

    for d in opp_discs:
        # Project opponent disc onto the aim line
        dx = d.x - sx
        dy = d.y - sy
        # Distance along the aim line
        along = dx * aim_dx + dy * aim_dy
        if along < 0:
            continue  # behind the shooter
        # Perpendicular distance from the aim line
        perp = abs(dx * (-aim_dy) + dy * aim_dx)
        # Consider it a target if close to the aim line
        if perp < DISC_RADIUS * 4 and along < best_dist:
            best_dist = along
            best_disc = d

    return best_disc


def _zone_name(zone: int) -> str:
    """Human-readable zone name."""
    if zone == 20:
        return "20 hole"
    elif zone == 15:
        return "15 zone"
    elif zone == 10:
        return "10 zone"
    elif zone == 5:
        return "5 zone"
    return "off the board"


def _disc_position_desc(d: DiscState) -> str:
    """Describe a disc's position relative to board center."""
    dist = d.dist_from_center()
    zone = d.zone_score()
    dx = d.x - CENTER
    dy = d.y - CENTER

    # Direction
    if abs(dx) > abs(dy):
        direction = "right" if dx > 0 else "left"
    else:
        direction = "bottom" if dy > 0 else "top"

    return f"{_zone_name(zone)} ({direction} side)"


def classify_shot(board: BoardState, shot: Shot,
                  rob_eval: RobustEvaluation) -> ShotPlan:
    """
    Classify a shot and generate a human-readable plan.
    """
    base = rob_eval.base_eval
    target = _find_closest_opponent_disc(board, shot)
    has_opp = board.has_opponent_discs()

    # ── Classify strategy type ──
    if base.sunk_20:
        if has_opp and base.opponent_hit:
            strategy = "combo"
        else:
            strategy = "20_attempt"
    elif has_opp and base.opponent_discs_displaced > 0:
        if base.shot_disc_zone >= 10:
            strategy = "combo"
        else:
            strategy = "attack"
    elif has_opp and base.opponent_hit:
        strategy = "attack"
    elif not has_opp:
        strategy = "place"
    else:
        strategy = "defend"

    # ── Build explanation ──
    lines = []

    # Strategy headline
    headlines = {
        "20_attempt": "Aim for the 20 hole!",
        "attack": "Attack opponent disc.",
        "combo": "Attack + good placement.",
        "place": "Place disc in high-value zone.",
        "defend": "Defensive placement.",
    }
    lines.append(headlines.get(strategy, "Take the shot."))

    # Target description
    if target and has_opp:
        lines.append(f"Target: opponent disc in {_disc_position_desc(target)}.")

    # Shot outcome
    if base.sunk_20:
        lines.append("Expected: sink the 20!")
    elif base.shot_disc_zone > 0:
        lines.append(f"Expected: land in {_zone_name(base.shot_disc_zone)}.")
    else:
        lines.append("Expected: disc goes off the board.")

    if base.opponent_discs_displaced > 0:
        lines.append(f"Knocks {base.opponent_discs_displaced} opponent disc(s) off.")

    if base.foul:
        lines.append("WARNING: This shot fouls!")

    # Robustness assessment
    if rob_eval.std_score < 3:
        lines.append("Consistency: Very reliable shot.")
    elif rob_eval.std_score < 7:
        lines.append("Consistency: Moderately reliable.")
    else:
        lines.append("Consistency: Risky - high variance.")

    lines.append(f"Score: {rob_eval.mean_score:+.1f} avg "
                 f"(worst: {rob_eval.worst_case:+.0f}, "
                 f"best: {rob_eval.best_case:+.0f})")

    if rob_eval.legality_rate < 1.0:
        lines.append(f"Legal {rob_eval.legality_rate:.0%} of the time.")

    # Shot parameters
    lines.append(f"Pos: {shot.position:.0f} | "
                 f"Angle: {shot.angle:.1f}° | "
                 f"Power: {shot.power:.0f}")

    return ShotPlan(
        shot=shot,
        evaluation=rob_eval,
        strategy_type=strategy,
        target_disc=target,
        explanation="\n".join(lines),
    )
