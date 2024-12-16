"""
Transport package — flow matching, diffusion, and score matching.

Factory:
    build_transport(config) → FlowTransport | DiffusionTransport | ScoreTransport

Each transport class provides:
    loss(model, x1, y)   — training objective
    get_drift()          — drift function for ODE sampling
    check_interval()     — valid [t0, t1] integration bounds

DiffusionTransport and ScoreTransport additionally provide:
    get_score()          — score function for SDE sampling
    compute_diffusion()  — diffusion coefficient g(t)

Method / path mapping (enforced):
    flow      : linear (Rectified Flow) | vp (VP schedule)
    diffusion : vp
    score     : ve
"""

from .flow      import FlowTransport,      FlowConfig
from .diffusion import DiffusionTransport, DiffusionConfig
from .score     import ScoreTransport,     ScoreConfig

# Union type for any transport instance
Transport = FlowTransport | DiffusionTransport | ScoreTransport


def build_transport(config) -> Transport:
    """Instantiate the correct transport from a config object."""
    if isinstance(config, FlowConfig):
        return FlowTransport(config)
    if isinstance(config, DiffusionConfig):
        return DiffusionTransport(config)
    if isinstance(config, ScoreConfig):
        return ScoreTransport(config)
    raise TypeError(
        f"Unknown transport config type: {type(config).__name__}. "
        f"Expected one of: FlowConfig, DiffusionConfig, ScoreConfig"
    )


__all__ = [
    "FlowTransport",      "FlowConfig",
    "DiffusionTransport", "DiffusionConfig",
    "ScoreTransport",     "ScoreConfig",
    "Transport",
    "build_transport",
]
