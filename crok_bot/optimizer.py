"""
Shot optimizer for the Crokinole AI.
Three-phase search: coarse grid → local refinement → robustness ranking.
"""

import math
from .board_state import BoardState, DiscState, CENTER, DISC_RADIUS
from .shot import Shot
from .evaluator import evaluate_shot, evaluate_robust, RobustEvaluation


def _generate_strategic_seeds(board: BoardState) -> list[Shot]:
    """
    Generate candidate shots based on strategic analysis of the board.
    These supplement the grid search to ensure obvious plays aren't missed.
    """
    player = board.current_player
    seeds = []

    if board.has_opponent_discs():
        # For each opponent disc, generate a shot aimed directly at it
        for opp_disc in board.opponent_discs():
            # Compute the shot parameters that aim at this disc
            # Try several positions on the arc and pick powers that would reach
            for pos in [-60, -30, 0, 30, 60]:
                shot_test = Shot(position=pos, angle=0, power=50)
                sx, sy, _ = shot_test.get_start_xy(player)

                # Angle from shoot position to opponent disc
                dx = opp_disc.x - sx
                dy = opp_disc.y - sy
                target_rad = math.atan2(dy, dx)

                # Base aim direction (toward center)
                base_rad = math.atan2(CENTER - sy, CENTER - sx)

                # Angle offset needed
                angle_offset = math.degrees(target_rad - base_rad)
                # Normalize to [-180, 180]
                while angle_offset > 180:
                    angle_offset -= 360
                while angle_offset < -180:
                    angle_offset += 360

                if abs(angle_offset) > 80:
                    continue  # can't reach this disc from this position

                # Estimate power based on distance
                dist = math.hypot(dx, dy)
                # power * 0.18 = initial speed. With friction, disc travels
                # roughly speed / (1 - FRICTION) * frame_step pixels
                # Empirical: power ~= dist * 0.35 works reasonably
                power = max(10, min(95, dist * 0.35))

                seeds.append(Shot(position=pos, angle=angle_offset, power=power))
                # Also try slightly more/less power to get through or stop short
                seeds.append(Shot(position=pos, angle=angle_offset,
                                  power=max(10, min(95, power * 0.85))))
                seeds.append(Shot(position=pos, angle=angle_offset,
                                  power=max(10, min(95, power * 1.15))))

    else:
        # Free shot: aim for the 20 hole or 15 zone
        for pos in [-40, -20, 0, 20, 40]:
            shot_test = Shot(position=pos, angle=0, power=50)
            sx, sy, _ = shot_test.get_start_xy(player)

            # Aim at center
            dx = CENTER - sx
            dy = CENTER - sy
            target_rad = math.atan2(dy, dx)
            base_rad = math.atan2(CENTER - sy, CENTER - sx)
            angle_offset = math.degrees(target_rad - base_rad)

            # Various powers for 20 attempt vs 15 zone placement
            for power in [30, 40, 50, 60, 70]:
                seeds.append(Shot(position=pos, angle=angle_offset, power=power))

    return seeds


def _grid_search(board: BoardState,
                 pos_steps: int = 11,
                 angle_steps: int = 9,
                 power_steps: int = 6) -> list[tuple[Shot, float]]:
    """
    Phase 1: Coarse grid scan over the shot parameter space.
    Returns list of (Shot, score) sorted by score descending.
    """
    candidates = []

    # Grid values
    positions = [i * 200 / (pos_steps - 1) - 100 for i in range(pos_steps)]
    angles = [i * 160 / (angle_steps - 1) - 80 for i in range(angle_steps)]
    powers = [5 + i * 95 / (power_steps - 1) for i in range(power_steps)]

    for pos in positions:
        for angle in angles:
            for power in powers:
                shot = Shot(position=pos, angle=angle, power=power)
                ev = evaluate_shot(board, shot)
                candidates.append((shot, ev.score))

    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates


def _coordinate_descent(board: BoardState, shot: Shot,
                        iterations: int = 3) -> tuple[Shot, float]:
    """
    Phase 2: Local refinement via coordinate descent.
    For each parameter, do a line search at progressively finer resolution.
    No scipy dependency needed.
    """
    best_shot = shot
    best_score = evaluate_shot(board, shot).score

    for iteration in range(iterations):
        # Shrink step size each iteration
        scale = 1.0 / (iteration + 1)

        # Position search
        for delta in [-20 * scale, -10 * scale, -5 * scale,
                      5 * scale, 10 * scale, 20 * scale]:
            candidate = Shot(
                position=max(-100, min(100, best_shot.position + delta)),
                angle=best_shot.angle,
                power=best_shot.power,
            )
            ev = evaluate_shot(board, candidate)
            if ev.score > best_score:
                best_score = ev.score
                best_shot = candidate

        # Angle search
        for delta in [-15 * scale, -8 * scale, -3 * scale,
                      3 * scale, 8 * scale, 15 * scale]:
            candidate = Shot(
                position=best_shot.position,
                angle=max(-80, min(80, best_shot.angle + delta)),
                power=best_shot.power,
            )
            ev = evaluate_shot(board, candidate)
            if ev.score > best_score:
                best_score = ev.score
                best_shot = candidate

        # Power search
        for delta in [-15 * scale, -8 * scale, -3 * scale,
                      3 * scale, 8 * scale, 15 * scale]:
            candidate = Shot(
                position=best_shot.position,
                angle=best_shot.angle,
                power=max(5, min(100, best_shot.power + delta)),
            )
            ev = evaluate_shot(board, candidate)
            if ev.score > best_score:
                best_score = ev.score
                best_shot = candidate

    return best_shot, best_score


def find_best_shot(board: BoardState,
                   top_k_grid: int = 10,
                   top_k_robust: int = 5,
                   robustness_samples: int = 16,
                   risk_aversion: float = 0.5) -> list[tuple[Shot, RobustEvaluation]]:
    """
    Full three-phase shot optimization.

    Returns list of (Shot, RobustEvaluation) sorted by robust_score descending.
    The first entry is the recommended shot.
    """
    # Phase 1: Coarse grid + strategic seeds
    grid_results = _grid_search(board)
    seed_results = []
    for seed in _generate_strategic_seeds(board):
        ev = evaluate_shot(board, seed)
        seed_results.append((seed, ev.score))

    # Combine and take top-K
    all_candidates = grid_results + seed_results
    all_candidates.sort(key=lambda x: x[1], reverse=True)
    top_candidates = all_candidates[:top_k_grid]

    # Phase 2: Local refinement
    refined = []
    seen = set()  # avoid duplicate shots
    for shot, _ in top_candidates:
        refined_shot, refined_score = _coordinate_descent(board, shot)
        # Round to avoid near-duplicates
        key = (round(refined_shot.position, 1),
               round(refined_shot.angle, 1),
               round(refined_shot.power, 1))
        if key not in seen:
            seen.add(key)
            refined.append((refined_shot, refined_score))

    refined.sort(key=lambda x: x[1], reverse=True)
    finalists = refined[:top_k_robust]

    # Phase 3: Robustness evaluation
    robust_results = []
    for shot, _ in finalists:
        rob_eval = evaluate_robust(board, shot,
                                   n_samples=robustness_samples,
                                   risk_aversion=risk_aversion)
        robust_results.append((shot, rob_eval))

    robust_results.sort(key=lambda x: x[1].robust_score, reverse=True)
    return robust_results
