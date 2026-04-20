"""
Top-level AI player interface for Crokinole.
Orchestrates board analysis, shot optimization, and strategy explanation.
"""

from .board_state import BoardState
from .shot import Shot
from .optimizer import find_best_shot
from .strategy import ShotPlan, classify_shot


class CrokinoleAI:
    """AI player that analyzes the board and recommends the best shot."""

    def __init__(self, player: int = 2,
                 risk_aversion: float = 0.5,
                 robustness_samples: int = 16):
        """
        Args:
            player: Which player the AI controls (1 or 2).
            risk_aversion: How much to penalize high-variance shots (0=aggressive, 1=safe).
            robustness_samples: Number of perturbation samples for difficulty assessment.
        """
        self.player = player
        self.risk_aversion = risk_aversion
        self.robustness_samples = robustness_samples

    def choose_shot(self, board: BoardState) -> ShotPlan:
        """
        Analyze the board and return the best shot with strategy explanation.

        This is the main entry point. It runs the full optimization pipeline:
        1. Coarse grid search over position/angle/power space
        2. Strategic seeds (aimed at opponent discs or center hole)
        3. Local refinement of top candidates
        4. Robustness ranking (how forgiving is the shot if slightly mis-executed?)
        5. Strategy classification and human-readable explanation
        """
        # Run the optimizer
        results = find_best_shot(
            board,
            top_k_grid=10,
            top_k_robust=5,
            robustness_samples=self.robustness_samples,
            risk_aversion=self.risk_aversion,
        )

        if not results:
            # Fallback: shoot straight at center with medium power
            fallback = Shot(position=0, angle=0, power=50)
            from .evaluator import evaluate_robust
            rob = evaluate_robust(board, fallback)
            return classify_shot(board, fallback, rob)

        best_shot, best_eval = results[0]
        return classify_shot(board, best_shot, best_eval)

    def get_top_shots(self, board: BoardState, n: int = 3) -> list[ShotPlan]:
        """Return the top N shot plans for analysis/display."""
        results = find_best_shot(
            board,
            top_k_grid=10,
            top_k_robust=max(n, 5),
            robustness_samples=self.robustness_samples,
            risk_aversion=self.risk_aversion,
        )

        plans = []
        for shot, rob_eval in results[:n]:
            plans.append(classify_shot(board, shot, rob_eval))
        return plans
