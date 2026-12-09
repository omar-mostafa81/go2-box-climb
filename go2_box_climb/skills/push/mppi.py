"""MPPI (model predictive path integral control), batched over environments (torch).

Every replan (dt), for each environment: perturb the current command plan with Gaussian noise,
roll the K plans through the model, score them with the phase cost, and average them with
weights exp(-cost / lambda), lambda = temperature (a fixed number in cost units: the costs are
in meters and radians, see cost.py). The first command is sent; the plan shifts by one.
"""

import torch

from .config import PushParams
from .cost import phase_cost
from .model import step


def limits(phase: str, prm: PushParams, device) -> tuple[torch.Tensor, torch.Tensor]:
    lim = torch.tensor(prm.push_limits if phase == "push" else prm.walk_limits, device=device)
    return lim[:, 0], lim[:, 1]


def rollout_cost(phase: str, x0, U, ctx, u_prev, prm: PushParams) -> torch.Tensor:
    """Total cost (E, K) of command plans U (E, K, H, 3) from states x0 (E, 6)."""
    E, K, H, _ = U.shape
    x = x0[:, None, :].expand(E, K, 6)
    prev = u_prev[:, None, :].expand(E, K, 3)
    total = torch.zeros(E, K, device=U.device)
    for t in range(H):
        u = U[:, :, t]
        xn = step(x, u, prm)
        total = total + phase_cost(phase, x, xn, u, prev, ctx, prm, terminal=(t == H - 1))
        x = xn
        prev = u
    return total


def mppi_update(phase: str, x0, U_nom, ctx, u_prev, prm: PushParams, gen: torch.Generator | None = None):
    """One MPPI iteration. x0 (E, 6), U_nom (E, H, 3) -> new plan (E, H, 3) and the rollout costs (E, K)."""
    E, H, _ = U_nom.shape
    lo, hi = limits(phase, prm, U_nom.device)
    sigma = torch.tensor(prm.noise, device=U_nom.device)
    eps = torch.randn(E, prm.samples, H, 3, device=U_nom.device, generator=gen) * sigma
    eps[:, 0] = 0.0  # keep the current plan as one sample
    U = torch.clamp(U_nom[:, None] + eps, lo, hi)
    cost = rollout_cost(phase, x0, U, ctx, u_prev, prm)
    w = torch.softmax(-cost / prm.temperature, dim=1)
    return (w[:, :, None, None] * U).sum(dim=1), cost
