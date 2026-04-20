"""
Shot evaluation for the Crokinole AI.
Simulates a shot, applies rules, and scores the outcome.
Includes robustness evaluation via perturbation sampling.
"""

import math
import random
from dataclasses import dataclass
from .board_state import (BoardState, DiscState, CENTER, DISC_RADIUS,
                          STARTING_LINE_RADIUS, ZONE_15_RADIUS, ZONE_10_RADIUS,
                          ZONE_5_RADIUS)
from .shot import Shot
from .physics_engine import simulate_shot, SimDisc


@dataclass
class ShotEvaluation:
    """Result of evaluating a single shot."""
    score: float                   # net point differential change for the shooter
    is_legal: bool                 # passes must-hit / free-shot rules
    foul: bool                     # shot was a foul
    sunk_20: bool                  # shot disc went into center hole
    shot_disc_zone: int            # zone value where shot disc ended up (0 if off/removed)
    opponent_discs_displaced: int  # opponent discs knocked off or to worse zones
    own_discs_lost: int            # own discs removed (foul penalty)
    opponent_hit: bool             # at least one opponent disc was hit


@dataclass
class RobustEvaluation:
    """Evaluation of a shot across multiple perturbations."""
    base_eval: ShotEvaluation      # evaluation of the exact shot
    mean_score: float              # average score across perturbations
    std_score: float               # standard deviation
    worst_case: float              # worst score among perturbations
    best_case: float               # best score among perturbations
    robust_score: float            # combined metric (mean - lambda * std)
    legality_rate: float           # fraction of perturbations that are legal


def _disc_zone_score_from_sim(d: SimDisc) -> int:
    """Score a simulation disc (mirrors board_state.DiscState.zone_score)."""
    if not d.active:
        return 0
    dist = d.dist_from_center()
    disc_outer = dist + DISC_RADIUS
    if disc_outer <= ZONE_15_RADIUS:
        return 15
    if dist <= ZONE_15_RADIUS:
        return 10
    if disc_outer <= ZONE_10_RADIUS:
        return 10
    if dist <= ZONE_10_RADIUS:
        return 5
    if disc_outer <= ZONE_5_RADIUS:
        return 5
    if dist <= ZONE_5_RADIUS:
        return 5
    if dist - DISC_RADIUS <= STARTING_LINE_RADIUS:
        return 5
    return 0


def evaluate_shot(board: BoardState, shot: Shot) -> ShotEvaluation:
    """
    Simulate a shot and evaluate the outcome.

    Returns a ShotEvaluation with the net score change and metadata.
    """
    player = board.current_player
    opp = board.opponent()
    had_opponent_discs = board.has_opponent_discs()

    # Points before the shot
    points_before = {
        player: board.board_points(player),
        opp: board.board_points(opp),
    }

    # Get shot parameters
    sx, sy, _ = shot.get_start_xy(player)
    vx, vy = shot.get_velocity(player)

    # Run simulation
    result = simulate_shot(board.discs, sx, sy, vx, vy, player)

    # ── Apply rules (mirrors _end_turn in crokinole.py) ──
    foul = False
    own_discs_lost = 0
    shot_d = result.shot_disc

    if had_opponent_discs and not result.opponent_hit:
        # FOUL: failed to hit opponent disc
        foul = True
        shot_d.active = False
        shot_d.sunk = False
        # Remove own disturbed discs
        for idx in result.own_discs_hit:
            d = result.final_discs[idx]
            d.active = False
            d.sunk = False
            own_discs_lost += 1

    # Free shot rule: must reach 15 zone
    if not had_opponent_discs and not foul:
        if shot_d.active and not shot_d.sunk:
            dist = shot_d.dist_from_center()
            disc_inner = dist - DISC_RADIUS
            if disc_inner > ZONE_15_RADIUS:
                shot_d.active = False

    # Remove discs touching starting line
    for d in result.final_discs:
        if d.active:
            dist = d.dist_from_center()
            if dist + DISC_RADIUS >= STARTING_LINE_RADIUS:
                d.active = False

    # ── Calculate scores after the shot ──
    points_after = {player: 0, opp: 0}
    sunk_20 = False
    for d in result.final_discs:
        if d.sunk:
            points_after[d.player] += 20
            if d is shot_d:
                sunk_20 = True
        elif d.active:
            points_after[d.player] += _disc_zone_score_from_sim(d)

    # Net score change (positive = good for shooter)
    my_change = points_after[player] - points_before[player]
    opp_change = points_after[opp] - points_before[opp]
    net_score = my_change - opp_change

    # Determine shot disc zone
    shot_zone = 0
    if shot_d.sunk:
        shot_zone = 20
    elif shot_d.active:
        shot_zone = _disc_zone_score_from_sim(shot_d)

    # Count opponent discs displaced (knocked off board or to worse zone)
    opp_displaced = 0
    for d in result.final_discs:
        if d.player == opp and d.was_hit:
            if not d.active:
                opp_displaced += 1

    return ShotEvaluation(
        score=net_score,
        is_legal=not foul,
        foul=foul,
        sunk_20=sunk_20,
        shot_disc_zone=shot_zone,
        opponent_discs_displaced=opp_displaced,
        own_discs_lost=own_discs_lost,
        opponent_hit=result.opponent_hit,
    )


def evaluate_robust(board: BoardState, shot: Shot,
                    n_samples: int = 16,
                    sigma_pos: float = 3.0,
                    sigma_angle: float = 2.0,
                    sigma_power: float = 3.0,
                    risk_aversion: float = 0.5) -> RobustEvaluation:
    """
    Evaluate a shot with perturbations to assess robustness.

    Samples nearby shots with Gaussian noise and computes statistics.
    The robust_score penalizes high-variance (difficulty) shots.
    """
    # Evaluate the base shot
    base_eval = evaluate_shot(board, shot)

    # Evaluate perturbed shots
    scores = [base_eval.score]
    legal_count = 1 if base_eval.is_legal else 0

    for _ in range(n_samples):
        perturbed = Shot(
            position=shot.position + random.gauss(0, sigma_pos),
            angle=shot.angle + random.gauss(0, sigma_angle),
            power=shot.power + random.gauss(0, sigma_power),
        ).clamp()
        ev = evaluate_shot(board, perturbed)
        scores.append(ev.score)
        if ev.is_legal:
            legal_count += 1

    total = len(scores)
    mean_s = sum(scores) / total
    variance = sum((s - mean_s) ** 2 for s in scores) / total
    std_s = math.sqrt(variance)
    worst = min(scores)
    best = max(scores)
    robust = mean_s - risk_aversion * std_s
    legality = legal_count / total

    # Heavy penalty if the base shot itself is illegal
    if not base_eval.is_legal:
        robust -= 50

    return RobustEvaluation(
        base_eval=base_eval,
        mean_score=mean_s,
        std_score=std_s,
        worst_case=worst,
        best_case=best,
        robust_score=robust,
        legality_rate=legality,
    )
