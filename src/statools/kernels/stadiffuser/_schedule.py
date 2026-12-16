"""The DDPM schedule and a step's coefficients, computed in float64."""

import math

import numpy as np


# ---------------------------------------------------------------- schedule
def schedule(n_train=1000, beta_start=1e-4, beta_end=2e-2):
    """``alphas_cumprod`` of DDPMScheduler(beta_schedule="linear"), float64.

    ``scheduling_ddpm.py:141-145`` builds betas with torch.linspace *in
    float32* and cumprods them; the float64 value here is the ideal those
    approximate, and the check holds this side to the ideal. Measured against
    the real scheduler (diffusers 0.17.1, torch 2.8), that choice is **not**
    a 1e-7 scalar: the table differs by 2.5e-7 relative, and ``step``'s
    ``current_beta_t = 1 - a/ap`` cancels two nearly equal numbers, so at
    small nonzero t the coefficients move by far more than the table --
    c0 is 2.3e-4 relative off at t=5 (1.1e-4 at t=1), and prev_sample 2.7e-5
    at t=1. That is torch's float32 rounding amplified, not an error in this
    side: reproducing a recorded run bit for bit would need torch's per-scalar
    float32 arithmetic, which no checked row claims. Rows at t = 1, 5, 10 are
    in check_stadiffuser.py so the small-t branch is measured rather than
    assumed.
    """
    betas = np.linspace(beta_start, beta_end, n_train)
    return np.cumprod(1.0 - betas)


def set_timesteps(n, n_train=1000):
    """``DDPMScheduler.set_timesteps(n)``: step_ratio = 1000//n, descending.

    Note this starts at ``1000 - step_ratio`` (n=4 -> [750, 500, 250, 0]), not
    at 999: a shortened run is a different trajectory, not the first n steps of
    the 1000-step one.
    """
    ratio = n_train // n
    return [ratio * i for i in range(n - 1, -1, -1)]


def prev_timestep(t, n=None, n_train=1000):
    """``DDPMScheduler.previous_timestep``: t - 1000//num_inference_steps."""
    return t - n_train // (n or n_train)


def step_coeffs(ac, t, prev):
    """The four constants one ``DDPMScheduler.step`` uses, in float64."""
    a = float(ac[t])
    ap = float(ac[prev]) if prev >= 0 else 1.0
    bp = 1.0 - a
    bpp = 1.0 - ap
    ca = a / ap
    cb = 1.0 - ca
    var = max((1.0 - ap) / (1.0 - a) * cb, 1e-20)
    return {
        "s1": math.sqrt(bp),
        "inv": 1.0 / math.sqrt(a),
        "c0": math.sqrt(ap) * cb / bp,
        "c1": math.sqrt(ca) * bpp / bp,
        "s2": math.sqrt(var) if t > 0 else 0.0,
        "noise": t > 0,
    }


def ddim_coeffs(ac, t, prev):
    """Stochastic DDIM with eta=1 and epsilon rederived after clipping.

    Expand sqrt(ap)*clip(x0) + direction*(x-sqrt(a)*clip(x0))/sqrt(1-a)
    into the existing WGSL affine update. The terminal state has ap=1.
    """
    a = float(ac[t])
    ap = float(ac[prev]) if prev >= 0 else 1.
    var = (1 - ap) * (1 - a / ap) / (1 - a)
    direction = math.sqrt(max(0., 1 - ap - var))
    c1 = direction / math.sqrt(1 - a)
    return {"s1": math.sqrt(1 - a), "inv": 1 / math.sqrt(a),
                "c0": math.sqrt(ap) - c1 * math.sqrt(a), "c1": c1,
                "s2": math.sqrt(var), "noise": prev >= 0}
