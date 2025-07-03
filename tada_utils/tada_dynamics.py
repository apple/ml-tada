#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#


import torch
from ipdb import set_trace as debug
import numpy as np
import math
from typing import Union, Tuple, Optional


def apply_cholesky_transform(
    latents: torch.Tensor, cov: torch.Tensor, nd: int
) -> torch.Tensor:
    """
    Apply a batch of Cholesky factors to your latents.
    """
    bs, NC, *spatial = latents.shape
    if NC % nd != 0:
        raise ValueError(f"Channel dim {NC} is not divisible by nd={nd}")
    C = NC // nd

    if cov.ndim == 2:
        cov = cov.unsqueeze(0).expand(bs, nd, nd)
    elif cov.ndim == 3 and cov.shape[0] != bs:
        cov = cov.expand(bs, nd, nd)

    L = torch.linalg.cholesky(cov)  # (bs, nd, nd)

    grouped = latents.reshape(bs, nd, C, *spatial)
    flat_size = C * int(torch.tensor(spatial).prod().item()) if spatial else C
    grouped_flat = grouped.reshape(bs, nd, flat_size)

    transformed_flat = torch.bmm(L, grouped_flat)
    transformed = transformed_flat.reshape(bs, nd, C, *spatial)
    return transformed.flatten(start_dim=1, end_dim=2)


def compute_F(x1, x_series, t):
    """
    Compute F defined as:
      F = N!/(1-t)^N * ( x1 - sum_{k=0}^{N-1}[ x^{k} * (1-t)^k / k! ] )

    where:
      - x1 is a tensor of shape [bs, C, W, H]
      - x_series is a tensor of shape [bs, N*C, W, H] containing N series terms
      - t is either a scalar or a tensor broadcastable with x1

    Returns:
      A tensor F of shape [bs, C, W, H].
    """
    bs, total_channels, W, H = x_series.shape
    C = x1.shape[1]
    N = total_channels // C  # Number of series terms

    # Reshape x_series to shape [bs, N, C, W, H]
    x_series = x_series.reshape(bs, N, C, W, H)

    # Create a tensor for the exponents: k = 0, 1, ..., N-1
    k_tensor = torch.arange(N, device=x1.device, dtype=x1.dtype).reshape(1, N, 1, 1, 1)

    # If t is a tensor (not a scalar), unsqueeze to make it broadcastable
    if torch.is_tensor(t) and t.dim() > 0:
        # Assuming t is of shape [bs, C, W, H], unsqueeze to get [bs, 1, C, W, H]
        t = t.unsqueeze(1)

    one_minus_t = 1 - t

    # Compute (1-t)^k: this broadcasts one_minus_t ([bs, 1, C, W, H])
    # with k_tensor ([1, N, 1, 1, 1]) to give shape [bs, N, C, W, H]
    power_term = one_minus_t**k_tensor

    # Compute factorial denominators for k = 0, 1, ..., N-1.
    factorial_vals = torch.tensor(
        [math.factorial(int(k)) for k in range(N)], device=x1.device, dtype=x1.dtype
    ).reshape(1, N, 1, 1, 1)

    # Compute weighted series terms: x^{k} * (1-t)^k / k!
    weighted_terms = x_series * power_term / factorial_vals

    # Sum over the series dimension (k)
    series_sum = weighted_terms.sum(dim=1)  # shape: [bs, C, W, H]

    # Compute N! (again, for small N math.factorial is acceptable)
    N_factorial = math.factorial(N)

    # Compute the denominator (1-t)^N; note that one_minus_t is broadcastable
    denominator = one_minus_t**N
    # Final result F
    coef = (N_factorial / denominator).reshape(-1, 1, 1, 1)
    F = coef * (x1 - series_sum)
    return F


def build_mean_var_ctr(N, k):

    def ctred_phi_fn(t):
        """
        General analytic Phi(t,0) with optimal control, verified explicitly.

        Parameters:
            t (Tensor): shape (batch_size, 1)
            N (int): integrator order

        Returns:
            Phi (Tensor): shape (batch_size, N, N)
        """
        batch_size = t.shape[0]
        Phi = torch.zeros(batch_size, N, N, device=t.device, dtype=t.dtype)
        factorial = torch.exp(
            torch.lgamma(torch.arange(N + 1, device=t.device).double() + 1)
        )
        # debug()
        for i in range(N):
            for j in range(N):
                integrator_term = torch.zeros_like(t[:, 0])
                control_term = (
                    t ** (N - i) / factorial[N - i] * factorial[N] / factorial[j]
                )
                if j >= i:
                    integrator_term = (t[:, 0] ** (j - i)) / factorial[j - i]
                    Phi[:, i, j] = integrator_term - control_term.squeeze()
                else:
                    Phi[:, i, j] = -control_term.squeeze()

        return Phi

    def covariance_matrix(t):
        """
        Computes covariance matrix Sigma_t = Phi Phi^T

        Parameters:
            t (Tensor): Shape (...,)
            N (int): Dimension of integrator

        Returns:
            Sigma (Tensor): Shape (..., N, N)
        """
        t = t.reshape(-1, 1)
        Phi = ctred_phi_fn(t)
        Sigma0 = torch.eye(N, device=t.device, dtype=t.dtype)
        Sigma0[-1, -1] = k
        Sigma = torch.matmul(Phi, Sigma0[None, ...])
        Sigma = torch.matmul(Sigma, Phi.transpose(-1, -2))
        return Sigma

    def mean_vector(t, x1):
        """
        Computes the mean vector analytically for an N-th order integrator at time t.

        Parameters:
            t (Tensor): shape (batch_size, 1)
            N (int): order of integrator
            x1 (float or Tensor): target final position at t=1

        Returns:
            mean (Tensor): shape (batch_size, N)
        """
        t = t.reshape(-1, 1)
        k = torch.arange(N, device=t.device).reshape(1, N)  # [1, N]
        powers = N - k  # correct powers: N, N-1, ..., 1

        factorials = torch.tensor(
            [
                torch.exp(
                    torch.lgamma(torch.tensor(N + 1))
                    - torch.lgamma(torch.tensor(N - i + 1))
                )
                for i in range(N)
            ],
            device=t.device,
        ).reshape(
            1, N
        )  # shape [1, N]
        mean = x1 * factorials * (t**powers)  # broadcasting (batch_size, N)
        return mean

    def optimal_control(t, X, x1):
        """
        Computes optimal control u(t) at time t.

        Parameters:
            t (Tensor): Shape (...,)
            X (Tensor): Shape (..., N)
            x1 (Tensor): Shape (...,)

        Returns:
            u (Tensor): Shape (...,)
        """
        N = X.shape[-1]
        powers = torch.stack(
            [(1 - t) ** k / torch.lgamma(torch.tensor(k + 1)).exp() for k in range(N)],
            dim=-1,
        )
        weighted_sum = (X * powers).sum(dim=-1)
        u = (
            torch.lgamma(torch.tensor(N + 1)).exp()
            * (x1 - weighted_sum)
            / ((1 - t) ** N)
        )
        return u

    return mean_vector, covariance_matrix, optimal_control


def find_first_smaller(t, a):
    """
    Finds the first element in tensor `t` (from left to right)
    that is smaller than `a`.
    """
    # Create a mask where t < a
    indices = torch.nonzero(t < a, as_tuple=True)[0]
    if indices.numel() > 0:
        first_index = indices[0]  # Left-to-right: first occurrence
        return first_index, t[first_index]
    else:
        return None, None  # No element found


def find_first_larger_from_right(t, b):
    """
    Finds the first element in tensor `t` (from right to left)
    that is larger than `b`.
    """
    # Create a mask where t > b
    indices = torch.nonzero(t > b, as_tuple=True)[0]
    if indices.numel() > 0:
        first_index = indices[-1]  # Right-to-left: last occurrence in ascending order
        return first_index, t[first_index]
    else:
        return None, None  # No element found


class TADAdynamics:
    """
    TIVg: Time Variant g
    """

    def __init__(self, nd, k, ns=None):
        self.nd = nd
        mean_fn, cov_fn, _ = build_mean_var_ctr(nd, k)
        self.DPM_ns = ns
        self.mean_fn = mean_fn
        self.cov_fn = cov_fn

    def tadat_to_kappa(self, tadat):
        Sigmas = self.cov_fn(tadat)
        Sigmas_inv = torch.linalg.inv(Sigmas)
        mus = self.mean_fn(tadat, 1).to(torch.float32)
        snr = torch.einsum("bi,bij,bj->b", mus, Sigmas_inv, mus)
        kappa = torch.sqrt(1 / snr)
        return kappa

    def safe_f(self, t_tensor):
        """
        detect underflow for find_t_for_kappa_decreasing_underflow function
        """
        try:
            return self.tadat_to_kappa(t_tensor)
        except RuntimeError as e:
            # E.g. singular matrix error
            print(f"Warning: tadat_to_kappa failed at t={t_tensor} - {e}")
            return torch.tensor(
                float("inf"), device=t_tensor.device, dtype=t_tensor.dtype
            )

    def find_t_for_kappa_decreasing_underflow(
        self, kappa, t_left, f_left, max_steps_bracket=20, max_iter_bisect=50, tol=1e-12
    ):
        """
        For a *strictly decreasing* f on [t_left, 1), where f(t)->0 as t->1,
        find t s.t. f(t) = kappa, given that kappa <= f_left initially
        (since f_left = f(t_left), and f is decreasing so for any t>t_left, f(t)<=f_left).

        We expand from t_left -> 1 in small steps to bracket the solution,
        then bisection to get accurate t.
        """
        f = self.safe_f
        # If kappa >= f_left, then the solution is actually t_left or to the left of it.
        # But we said we handle the scenario "kappa <= f_left" in the main loop,
        # so let's just clamp if it happens:
        if kappa >= f_left:
            return t_left, f_left

        # Step 1: bracket by moving toward t=1 in a geometric fashion
        # since f is decreasing, we want to find a t_candidate such that f(t_candidate) <= kappa
        # Because kappa < f_left, we eventually want f(t_candidate) < kappa.
        alpha = 0.5
        t_candidate = t_left
        f_candidate = f_left

        for _ in range(max_steps_bracket):
            t_candidate = t_left + alpha * (1.0 - t_left)
            f_candidate = f(t_candidate[None])

            # If we reached or went below kappa, we bracket in [t_left, t_candidate]
            if f_candidate <= kappa:
                break

            # Move alpha closer to 1
            alpha = 1.0 - 0.5 * (1.0 - alpha)

        # If after expansions we still have f_candidate > kappa but alpha ~ 1,
        # that means we are extremely close to t=1 but haven't quite gone below kappa.
        # We'll clamp t_candidate slightly below 1 to avoid f(1) underflow:
        if f_candidate > kappa:
            t_candidate = torch.nextafter(
                torch.tensor(1.0, device=t_candidate.device, dtype=t_candidate.dtype),
                torch.tensor(0.0, device=t_candidate.device, dtype=t_candidate.dtype),
            )
            f_candidate = f(t_candidate[None])

        # Now we have a bracket [a, b] = [t_left, t_candidate]
        # with f(a) >= kappa >= f(b) for a decreasing function.
        a = t_left
        b = t_candidate
        fa = f_left - kappa  # >= 0
        fb = f_candidate - kappa  # <= 0

        # Step 2: bisection
        for _ in range(max_iter_bisect):
            mid = 0.5 * (a + b)
            fmid = f(mid[None]) - kappa
            if abs(fmid) < tol:
                return mid, f(mid[None])

            # For decreasing f, if f(mid) - kappa >= 0 => f(mid) >= kappa => mid is too far left
            if fmid >= 0:
                a = mid
                fa = fmid
            else:
                b = mid
                fb = fmid

        return mid, f(mid[None])

    def kappa_to_tadat(
        self, kappas, device="cuda", tol=1e-12, max_steps_bracket=20, max_iter_bisect=50
    ):
        """
        Invert a strictly DECREASING f on [0,1), where f(1)->0 => underflow near t=1.
        'kappas' is sorted in ASCENDING order, but for decreasing f,
        we expect t-values in DESCENDING order.

        We'll do a single pass from i=0..N-1 in ascending sigma order,
        reusing the bracket from the previous solution, but carefully
        adjusting it since t_i will move to the RIGHT as sigma_i goes DOWN.
        """
        kappas = torch.as_tensor(kappas, dtype=torch.float32, device=device)
        n = kappas.numel()
        ts = torch.zeros_like(kappas)
        f = self.safe_f
        # Evaluate f(0). We'll treat that as initial bracket left=0.
        t_prev = torch.tensor(0.0, device=device, dtype=torch.float32)
        f_prev = f(
            t_prev[None]
        )  # f(0). For decreasing f, this is the MAX value f can take.

        for i, kappa in enumerate(kappas):
            # If kappa > f(0), then there's no solution in [0,1).
            # We'll clamp t=0 or handle as you like:
            if kappa > f_prev:
                ts[i] = t_prev
                continue

            # Find t s.t. f(t) = kappa, starting bracket from t_prev
            t_sol, f_sol = self.find_t_for_kappa_decreasing_underflow(
                kappa=kappa,
                t_left=t_prev,
                f_left=f_prev,
                max_steps_bracket=max_steps_bracket,
                max_iter_bisect=max_iter_bisect,
                tol=tol,
            )
            ts[i] = t_sol

            # Move bracket for next iteration
            t_prev = t_sol
            f_prev = f_sol

        return ts

    def prepare_network_input(
        self, Xs, tadat, kappa_to_mu_fn=None, kappa_to_time_cond_fn=None
    ):
        kappa_to_mu = getattr(self.DPM_ns, "kappa_to_mu", kappa_to_mu_fn)
        kappa_to_time_fn = getattr(
            self.DPM_ns, "kappa_to_time_cond", kappa_to_time_cond_fn
        )
        # we must have a mu mapping
        assert kappa_to_mu is not None, "You must supply a kappa_to_mu function"

        bs, C_nd, *spatial_dims = Xs.shape
        kappa = self.tadat_to_kappa(tadat)
        nd = self.nd
        # sanity check
        if C_nd % nd != 0:
            raise ValueError(f"channel dim ({C_nd}) is not divisible by self.nd ({nd})")
        C = C_nd // nd

        tadat = tadat.to(Xs.dtype).reshape(-1).repeat(bs)

        Sigmas = self.cov_fn(tadat)  # (bs, nd, nd)
        Sigmas_inv = torch.linalg.inv(Sigmas)  # (bs, nd, nd)
        mus = self.mean_fn(tadat, 1)  # (bs, nd)

        # signal-to-noise ratio & sigma for the network
        snr = torch.einsum("bi,bij,bj->b", mus, Sigmas_inv, mus)  # (bs,)
        _kappa = torch.sqrt(1 / snr)  # (bs,)

        # --- compute reweighting vector w_k ---
        # w: (bs, nd)
        r = (Sigmas_inv @ mus.unsqueeze(-1)).squeeze(-1)
        reweight = r.reshape(bs, nd, *([1] * (1 + len(spatial_dims))))

        # --- group & collapse Xs over the nd dimension ---
        Xs_ext = Xs.reshape(bs, nd, C, *spatial_dims)
        # weighted sum over nd -> (bs, C, *spatial_dims)
        weighted_sum = (Xs_ext * reweight).sum(dim=1)

        # normalization scalar μ_post factor -> (bs, 1, *spatial_dims)
        mu_norm = (r * mus).sum(-1).reshape(bs, 1, *([1] * len(spatial_dims)))

        # this is exactly your “nn_input”
        yt = weighted_sum / mu_norm  # (bs, C, *spatial_dims)
        yt = yt * kappa_to_mu(kappa).reshape(
            1, *([1] * (1 + len(spatial_dims)))
        )  # TODO

        nn_input_time_cond = (
            None if kappa_to_time_fn is None else kappa_to_time_fn(kappa).repeat(bs)
        )

        return yt, nn_input_time_cond

    def model_eval(self, net, Xs, tada_t):
        """
        Evaluate the network and return:
        m has shape (bs, nd*C, *spatial_dims).
        """
        yt, time_cond = self.prepare_network_input(Xs, tada_t)
        est_x1 = net(yt, time_cond.flatten()).to(Xs.dtype)
        Force = self.get_est_Force(tada_t, est_x1, Xs)

        return est_x1, Force, yt, time_cond

    @torch.no_grad()
    def get_est_Force(self, t, x1, Xs):
        # split off batch size and any spatial dims
        bs, *spatial_dims = Xs.shape

        # reshape t to (bs,) then add back those dims as 1s for broadcasting
        t_flat = t.reshape(-1, 1)
        ones = [1] * len(spatial_dims)
        norm = self.normalizer(t_flat).reshape(-1, *ones)
        # compute & normalize
        fv = compute_F(x1, Xs, t)
        return fv / norm

    def normalizer(self, t):
        """
        simpliest normalizer, you can cutomize your code. The code will automatically take care of it.
        """
        norm = torch.ones_like(t)
        return norm

    def conditional_gaussian_spatial(
        self,
        mu: torch.Tensor,  # (1, n)
        Sigma: torch.Tensor,  # (1, n, n)
        r: torch.Tensor,  # (1, n)
        y: Union[float, torch.Tensor],  # (bs, *S)
        stochastic: bool = True,
        jitter: float = 1e-6,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute p(x|y) for x∼N(mu,Sigma) under the 1-D “measurement” r^T x = y,
        where y ∈ R^{bs×*S}.  Returns:
        x_cond  : (bs, n, *S)  — sample (or mean if !stochastic)
        mu_cond : (bs, n, *S)  — conditional mean
        Sigma_c : (bs, n, n)   — conditional covariance (same for all *S)
        """
        # — unpack dims —
        # make y into r tensor of shape (bs, *S)
        if not torch.is_tensor(y):
            y = torch.tensor(y, dtype=mu.dtype, device=mu.device)
        bs = y.shape[0] if y.ndim > 0 else 1
        S = y.shape[1:]  # spatial dims
        y = y.reshape(bs, *S)
        n = mu.shape[1]

        # 1) compute Sigma r  ->  (1, n)
        #     Sigma: (1, n, n), r: (1, n)
        Sigma_r = torch.einsum("bij,bj->bi", Sigma, r)  # (1, n)

        #    k = aᵀ Σ r  ->  (1,)
        k = (r * Sigma_r).sum(-1)  # (1,)

        # 2) conditional mean
        #    r^T mu  ->  (1,)
        rT_mu = (r * mu).sum(-1)  # (1,)

        #    bias = (y - rT_mu) / k  ->  (bs, *S)
        bias = (y - rT_mu.reshape(1, *([1] * len(S)))) / k.reshape(1, *([1] * len(S)))
        #    insert latent axis -> (bs, 1, *S)
        bias = bias.unsqueeze(1)

        #    mu_cond = mu + Sigma_r * bias
        #      mu:      (1, n)     -> (1, n, *S)
        #      Sigma_r: (1, n)     -> (1, n, *S)
        mu_expanded = mu.reshape(1, n, *([1] * len(S)))
        Sigma_a_exp = Sigma_r.reshape(1, n, *([1] * len(S)))
        mu_cond = mu_expanded + Sigma_a_exp * bias  # (bs, n, *S) via broadcast

        # 3) conditional covariance
        outer = torch.einsum("bi,bj->bij", Sigma_r, Sigma_r)  # (1,n,n)
        Sigma_c = Sigma - outer / k.reshape(1, 1, 1)  # (1, n, n)
        # replicate to batch: (bs, n, n)
        Sigma_c = Sigma_c.expand(bs, n, n)

        if not stochastic:
            return mu_cond, mu_cond, Sigma_c

        # 4) sample: x = mu_cond + L ξ,   ξ ~ N(0,I)
        def chol_jitter(M: torch.Tensor):
            eps = jitter
            for _ in range(7):
                try:
                    return torch.linalg.cholesky(M)
                except RuntimeError:
                    M = M + eps * torch.eye(n, device=M.device, dtype=M.dtype)
                    eps *= 10
            raise RuntimeError("Cholesky failed with jitter")

        # only one Sigma_c to decompose (same for all batch)
        L = chol_jitter(Sigma_c[0])  # (n, n)

        # noise ξ ∼ N(0,I) of shape (bs, n, *S)
        eps = torch.randn((bs, n, *S), device=mu.device, dtype=mu.dtype)
        noise = torch.einsum("ij,bj...->bi...", L, eps)  # (bs, n, *S)

        x_cond = mu_cond + noise  # (bs, n, *S)
        return x_cond, mu_cond, Sigma_c
