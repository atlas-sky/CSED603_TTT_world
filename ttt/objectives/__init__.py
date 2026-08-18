from ttt.objectives.base import TTTObjective, build_objective, register_objective
from ttt.objectives import action_consistency, latent_forecast  # noqa: F401

__all__ = ["TTTObjective", "build_objective", "register_objective"]
