#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
import torch
import numpy as np
import torchvision.utils as vutils
from ipdb import set_trace as debug
from tada_utils.tada_dynamics import apply_cholesky_transform


def compute_multistep_force(fv, prev_fv, integral_norm, idx, r):
    """
    Compute the multi-step force (higher-order approximation) given current and previous force values.
    """
    multistep_force = 0
    max_order = min(idx, r)
    num_spatial = fv.ndim - 1

    for jj in range(max_order + 1):
        coef = integral_norm[idx][jj].to(torch.float32)
        last_col = coef[:, -1].reshape(1, -1, *(num_spatial * [1]))
        if jj == 0:
            aug = fv.unsqueeze(1) * last_col
        else:
            aug = prev_fv[jj - 1].unsqueeze(1) * last_col

        multistep_force = multistep_force + aug
    return multistep_force


def monte_carlo_integral(fn, t0, t1, num_sample):
    ts = torch.linspace(t0, t1, num_sample, device=t0.device)[:, None]
    return (fn(ts)).sum(0) * (t1 - t0) / num_sample


def phi_fn(t, s, N):
    bs = s.shape[0]
    dt = t - s
    phi = torch.eye(N, device=t.device).unsqueeze(0).repeat(bs, 1, 1)

    factorial = torch.exp(
        torch.lgamma(torch.arange(N + 1, device=t.device).float() + 1)
    )
    for k in range(1, N):
        idx = torch.arange(N - k)
        phi[:, idx, idx + k] = (dt**k) / factorial[k]

    return phi


def extrapolate_fn(dyn, ts, dts, i, j, r):
    def _fn(t):
        bs = t.shape[0]
        device = t.device
        z = torch.zeros(bs, dyn.nd, dyn.nd, device=device)
        z[:, -1, -1] = dyn.normalizer(t)[:, 0]
        prod = torch.eye(dyn.nd, device=device)
        for k in range(r + 1):
            if k != j:
                prod = prod * ((t - ts[i - k]) / (ts[i - j] - ts[i - k]))[:, None]
        phi_matrix = phi_fn(ts[i : i + 1] + dts[i : i + 1], t, dyn.nd)
        return phi_matrix @ z @ prod

    return _fn


def AB_fn(dyn, ts, r=0):
    dts = ts[1:] - ts[:-1]
    ts = ts[:-1]

    integral_norm = {}
    num_samples = 50000

    for idx, (t, dt) in enumerate(zip(ts, dts)):
        max_order = min(idx, r)
        integral_norm[idx] = {}

        for jj in range(max_order + 1):
            coef_fn = extrapolate_fn(dyn, ts, dts, idx, jj, max_order)
            coef = monte_carlo_integral(coef_fn, t, t + dt, num_samples)
            integral_norm[idx][jj] = coef

    return integral_norm


class DEIS_solver:
    """
    DEIS sampler for higher-order diffusion sampling.
    """

    def __init__(self, noise_schedule, dyn, benchmark):
        self.noise_schedule = noise_schedule
        self.dyn = dyn
        self.coef = None
        self.benchmark = benchmark

    def model_fn(self, x, t):
        return self.model(x, t.expand(x.shape[0]))

    def get_time_steps(self, diz, kappa_min, kappa_max, N, device):
        if diz == "edm":
            rho = 7.0
            ramp = np.linspace(0, 1, N + 1)
            ts = (
                kappa_max ** (1 / rho)
                + ramp * (kappa_min ** (1 / rho) - kappa_max ** (1 / rho))
            ) ** rho
            return self.dyn.kappa_to_tadat(
                torch.tensor(ts, device=device, dtype=torch.float32)
            )

        elif diz == "tada_ts":
            rho = 2.0
            tada_t0 = self.dyn.kappa_to_tadat([kappa_max]).item()
            tada_t1 = self.dyn.kappa_to_tadat([kappa_min]).item()
            tada_ts = torch.linspace(
                tada_t0 ** (1 / rho),
                tada_t1 ** (1 / rho),
                N,
                device=device,
                dtype=torch.float32,
            )
            tada_ts = tada_ts**rho
            tada_ts = tada_ts
            tada_ts = torch.cat(
                [tada_ts, 0.999 * torch.ones_like(tada_ts[:1])]
            )  # t_N = 0
            return tada_ts
        else:
            raise ValueError(f"Unsupported diz {diz}")

    @torch.no_grad()
    def sample(
        self,
        model_fn,
        y0,
        steps=20,
        kappa_max=None,
        kappa_min=None,
        diz=None,
        kappa_seq=None,
        order=3,
    ):
        r = order - 1
        nd = self.dyn.nd
        device = y0.device
        self.model = lambda x, t: model_fn(x, t)

        if kappa_seq is not None:
            tada_ts = self.dyn.kappa_to_tadat(kappa_seq.to(device))
        else:
            tada_ts = self.get_time_steps(diz, kappa_min, kappa_max, steps, device)

        if self.coef is None:
            self.coef = AB_fn(self.dyn, tada_ts, r=r)

        bs, *spatial_dims = y0.shape

        tada_t0 = tada_ts[0]
        mu = self.dyn.mean_fn(tada_t0, 1)
        Sigma = self.dyn.cov_fn(tada_t0)

        ###### Initialize Xs ############
        if self.benchmark:
            Sigmas_inv = torch.linalg.inv(Sigma)  # (bs, nd, nd)
            w = (Sigmas_inv @ mu.unsqueeze(-1)).squeeze(-1)
            alpha_t = self.noise_schedule.kappa_to_mu(
                torch.tensor([kappa_max], device=y0.device)
            ).to(y0.dtype)
            mu_norm = (w * mu).sum(-1).squeeze()
            eff_w = w / mu_norm * alpha_t
            target_latent = y0 * kappa_max * alpha_t

            x_cond, _, _ = self.dyn.conditional_gaussian_spatial(
                mu, Sigma, eff_w, target_latent, stochastic=True
            )
            Xs = x_cond.reshape(bs, -1, *spatial_dims[1:])
        else:
            iid_gaussian = torch.randn(bs, nd, *spatial_dims).to(y0.device)
            Xs = apply_cholesky_transform(iid_gaussian, Sigma, nd)
            Xs = Xs.reshape(bs, -1, *spatial_dims[1:])
        ###### Initialize Xs ############

        prev_forces = []
        est_x1 = None

        for idx, (tada_t, tada_t_next) in enumerate(zip(tada_ts[:-1], tada_ts[1:])):
            est_x1, force, yt, nn_time_cond = self.dyn.model_eval(
                model_fn, Xs, tada_t
            )  # yt and nn_time_cond were not used. This is simply just mapping back to diffusion model and one can play around the visualization to see the differences.

            multistep_force = compute_multistep_force(
                force, prev_forces, self.coef, idx, r
            )  # higher order solver, ln 6 in algo.1
            phi = phi_fn(tada_t_next[None, None], tada_t[None, None], nd)[
                0
            ]  # transition matrix
            Xs_ext = Xs.reshape(y0.shape[0], nd, -1, *Xs.shape[2:])
            Xs = (
                torch.einsum("ij,bj...->bi...", phi, Xs_ext) + multistep_force
            )  # ln.8 in algo.1
            Xs = Xs.reshape(y0.shape[0], nd * Xs.shape[2], *Xs.shape[3:])

            if len(prev_forces) < r:  # cache for multistep
                prev_forces.insert(0, force)
            else:
                prev_forces.pop(-1)
                prev_forces.insert(0, force)

        return est_x1
