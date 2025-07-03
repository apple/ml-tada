#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#


import torch
import math
from typing import Any, Callable


class TADA_NoiseScheduleEDM:
    def kappa_to_mu(self, kappa):
        """
        Compute alpha_t of a given continuous-time label t in [0, T].
        """
        return torch.ones_like(kappa).to(torch.float64)

    def kappa_to_std(self, kappa):
        """
        Compute sigma_t of a given continuous-time label t in [0, T].
        """
        return kappa.to(torch.float64)

    def kappa_to_time_cond(self, kappa):
        """
        Compute lambda_t = log(alpha_t) - log(sigma_t) of a given continuous-time label t in [0, T].
        """

        return kappa.to(torch.float64)

    def time_cond_to_kappa(self, time_cond):
        """
        Compute lambda_t = log(alpha_t) - log(sigma_t) of a given continuous-time label t in [0, T].
        """

        return time_cond.to(torch.float64)


class TADA_NoiseScheduleFM:
    def kappa_to_mu(self, kappa):
        """
        Compute mu_t of standard diffusion model given kappa sigma_t/mu_t
        """
        return (1 - kappa / (1 + kappa)).to(torch.float64)

    def kappa_to_std(self, kappa):
        """
        Compute sigma_t of standard diffusion model given kappa sigma_t/mu_t
        """
        return (kappa / (1 + kappa)).to(torch.float64)

    def kappa_to_time_cond(self, kappa):
        """
        Compute time condition fed into neural network given kappa=sigma_t/mu_t
        """

        return kappa.to(torch.float64)

    def time_cond_to_kappa(self, time_cond):
        """
        Given time condition fed into neural network, then compute kappa=sigma_t/mu_t
        """

        return time_cond.to(torch.float64)


def TADA_model_wrapper(
    model: Callable, noise_schedule: Any, *cond_args: Any, **cond_kwargs: Any
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """

    You can bind any number of positional (cond_args) or keyword (cond_kwargs)
    “conditions” here.  At sampling you only call f(x, t).
    """

    def wrapped_model(x: torch.Tensor, t_continuous: torch.Tensor) -> torch.Tensor:
        # ensure batch‐shape for t
        bs = x.shape[0]
        t = t_continuous.view(-1)  # (bs,)
        # call your original model with the bound conditions
        output = model(x, t, *cond_args, **cond_kwargs)
        return output

    return wrapped_model
