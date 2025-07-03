#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Generate random images using the given model."""

import os
import re
import warnings
import click
import tqdm
import pickle
import numpy as np
import torch
import PIL.Image
from ipdb import set_trace as debug

from third_party.edm2.torch_utils import distributed as dist
from third_party.edm2 import dnnlib
from third_party.dpm_solver_v3.codebases.edm.samplers.dpm_solver import DPM_Solver
from third_party.dpm_solver_v3.codebases.edm.samplers.uni_pc import UniPC
from third_party.dpm_solver_v3.codebases.edm.samplers.heun import Heun
from third_party.dpm_solver_v3.codebases.edm.samplers.utils import (
    NoiseScheduleEDM,
    model_wrapper,
)

from tada_utils.solvers.DEIS import DEIS_solver
from tada_utils.tada_dynamics import TADAdynamics as TADAdyn
from tada_utils.utils import TADA_model_wrapper, TADA_NoiseScheduleEDM

warnings.filterwarnings("ignore", "`resume_download` is deprecated")
warnings.filterwarnings(
    "ignore", "You are using `torch.load` with `weights_only=False`"
)
warnings.filterwarnings("ignore", "1Torch was not compiled with flash attention")


# ----------------------------------------------------------------------------
# Configuration presets.

model_root = "https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions"

config_presets = {
    "edm2-img512-xs-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xs-2147483-0.135.pkl"
    ),  # fid = 3.53
    "edm2-img512-xs-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xs-2147483-0.200.pkl"
    ),  # fd_dinov2 = 103.39
    "edm2-img512-s-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-s-2147483-0.130.pkl"
    ),  # fid = 2.56
    "edm2-img512-s-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-s-2147483-0.190.pkl"
    ),  # fd_dinov2 = 68.64
    "edm2-img512-m-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-m-2147483-0.100.pkl"
    ),  # fid = 2.25
    "edm2-img512-m-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-m-2147483-0.155.pkl"
    ),  # fd_dinov2 = 58.44
    "edm2-img512-l-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-l-1879048-0.085.pkl"
    ),  # fid = 2.06
    "edm2-img512-l-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-l-1879048-0.155.pkl"
    ),  # fd_dinov2 = 52.25
    "edm2-img512-xl-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xl-1342177-0.085.pkl"
    ),  # fid = 1.96
    "edm2-img512-xl-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xl-1342177-0.155.pkl"
    ),  # fd_dinov2 = 45.96
    "edm2-img512-xxl-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xxl-0939524-0.070.pkl"
    ),  # fid = 1.91
    "edm2-img512-xxl-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xxl-0939524-0.150.pkl"
    ),  # fd_dinov2 = 42.84
    "edm2-img64-s-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img64-s-1073741-0.075.pkl"
    ),  # fid = 1.58
    "edm2-img64-m-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img64-m-2147483-0.060.pkl"
    ),  # fid = 1.43
    "edm2-img64-l-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img64-l-1073741-0.040.pkl"
    ),  # fid = 1.33
    "edm2-img64-xl-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img64-xl-0671088-0.040.pkl"
    ),  # fid = 1.33
    "edm2-img512-xs-guid-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xs-2147483-0.045.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.045.pkl",
        guidance=1.40,
    ),  # fid = 2.91
    "edm2-img512-xs-guid-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xs-2147483-0.150.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.150.pkl",
        guidance=1.70,
    ),  # fd_dinov2 = 79.94
    "edm2-img512-s-guid-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-s-2147483-0.025.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.025.pkl",
        guidance=1.40,
    ),  # fid = 2.23
    "edm2-img512-s-guid-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-s-2147483-0.085.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.085.pkl",
        guidance=1.90,
    ),  # fd_dinov2 = 52.32
    "edm2-img512-m-guid-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-m-2147483-0.030.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.030.pkl",
        guidance=1.20,
    ),  # fid = 2.01
    "edm2-img512-m-guid-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-m-2147483-0.015.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.015.pkl",
        guidance=2.00,
    ),  # fd_dinov2 = 41.98
    "edm2-img512-l-guid-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-l-1879048-0.015.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.015.pkl",
        guidance=1.20,
    ),  # fid = 1.88
    "edm2-img512-l-guid-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-l-1879048-0.035.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.035.pkl",
        guidance=1.70,
    ),  # fd_dinov2 = 38.20
    "edm2-img512-xl-guid-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xl-1342177-0.020.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.020.pkl",
        guidance=1.20,
    ),  # fid = 1.85
    "edm2-img512-xl-guid-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xl-1342177-0.030.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.030.pkl",
        guidance=1.70,
    ),  # fd_dinov2 = 35.67
    "edm2-img512-xxl-guid-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xxl-0939524-0.015.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.015.pkl",
        guidance=1.20,
    ),  # fid = 1.81
    "edm2-img512-xxl-guid-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xxl-0939524-0.015.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-2147483-0.015.pkl",
        guidance=1.70,
    ),  # fd_dinov2 = 33.09
    "edm2-img512-s-autog-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-s-2147483-0.070.pkl",
        gnet=f"{model_root}/edm2-img512-xs-0134217-0.125.pkl",
        guidance=2.10,
    ),  # fid = 1.34
    "edm2-img512-s-autog-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-s-2147483-0.120.pkl",
        gnet=f"{model_root}/edm2-img512-xs-0134217-0.165.pkl",
        guidance=2.45,
    ),  # fd_dinov2 = 36.67
    "edm2-img512-xxl-autog-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xxl-0939524-0.075.pkl",
        gnet=f"{model_root}/edm2-img512-m-0268435-0.155.pkl",
        guidance=2.05,
    ),  # fid = 1.25
    "edm2-img512-xxl-autog-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-xxl-0939524-0.130.pkl",
        gnet=f"{model_root}/edm2-img512-m-0268435-0.205.pkl",
        guidance=2.30,
    ),  # fd_dinov2 = 24.18
    "edm2-img512-s-uncond-autog-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-s-uncond-2147483-0.070.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-0134217-0.110.pkl",
        guidance=2.85,
    ),  # fid = 3.86
    "edm2-img512-s-uncond-autog-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img512-s-uncond-2147483-0.090.pkl",
        gnet=f"{model_root}/edm2-img512-xs-uncond-0134217-0.125.pkl",
        guidance=2.90,
    ),  # fd_dinov2 = 90.39
    "edm2-img64-s-autog-fid": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img64-s-1073741-0.045.pkl",
        gnet=f"{model_root}/edm2-img64-xs-0134217-0.110.pkl",
        guidance=1.70,
    ),  # fid = 1.01
    "edm2-img64-s-autog-dino": dnnlib.EasyDict(
        net=f"{model_root}/edm2-img64-s-1073741-0.105.pkl",
        gnet=f"{model_root}/edm2-img64-xs-0134217-0.175.pkl",
        guidance=2.20,
    ),  # fd_dinov2 = 31.85
}

# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# Wrapper for torch.Generator that allows specifying a different random seed
# for each sample in a minibatch.


class StackedRandomGenerator:
    def __init__(self, device, seeds):
        super().__init__()
        self.generators = [
            torch.Generator(device).manual_seed(int(seed) % (1 << 32)) for seed in seeds
        ]

    def randn(self, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack(
            [torch.randn(size[1:], generator=gen, **kwargs) for gen in self.generators]
        )

    def randn_like(self, input):
        return self.randn(
            input.shape, dtype=input.dtype, layout=input.layout, device=input.device
        )

    def randint(self, *args, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack(
            [
                torch.randint(*args, size=size[1:], generator=gen, **kwargs)
                for gen in self.generators
            ]
        )


# ----------------------------------------------------------------------------
# Generate images for the given seeds in a distributed fashion.
# Returns an iterable that yields
# dnnlib.EasyDict(images, labels, noise, batch_idx, num_batches, indices, seeds)


def generate_images(
    net,  # Main network. Path, URL, or torch.nn.Module.
    gnet=None,  # Guiding network. None = same as main network.
    encoder=None,  # Instance of training.encoders.Encoder. None = load from network pickle.
    outdir=None,  # Where to save the output images. None = do not save.
    subdirs=False,  # Create subdirectory for every 1000 seeds?
    seeds=range(16, 24),  # List of random seeds.
    class_idx=None,  # Class label. None = select randomly.
    max_batch_size=32,  # Maximum batch size for the diffusion model.
    encoder_batch_size=4,  # Maximum batch size for the encoder. None = default.
    verbose=True,  # Enable status prints?
    device=torch.device("cuda"),  # Which compute device to use.
    sampler_fn=None,  # Which sampler function to use.
    method=None,
    nfe=None,
    order=None,
    nd=None,
    sigma_max=None,
    diz=None,
    k=1,
    sigma_min=2e-3,
    unipc_variant=None,
    benchmark=0,
    **sampler_kwargs,  # Additional arguments for the sampler function.
):
    # Rank 0 goes first.
    if dist.get_rank() != 0:
        torch.distributed.barrier()

    # Load main network.
    if isinstance(net, str):
        if verbose:
            dist.print0(f"Loading main network from {net} ...")
        with dnnlib.util.open_url(net, verbose=(verbose and dist.get_rank() == 0)) as f:
            data = pickle.load(f)
        net = data["ema"].to(device)
        if encoder is None:
            encoder = data.get("encoder", None)
            if encoder is None:
                encoder = dnnlib.util.construct_class_by_name(
                    class_name="training.encoders.StandardRGBEncoder"
                )
    assert net is not None

    if isinstance(gnet, str):
        if verbose:
            dist.print0(f"Loading guiding network from {gnet} ...")
        with dnnlib.util.open_url(
            gnet, verbose=(verbose and dist.get_rank() == 0)
        ) as f:
            gnet = pickle.load(f)["ema"].to(device)
    if gnet is None:
        gnet = net

    # Initialize encoder.
    assert encoder is not None
    if verbose:
        dist.print0(f"Setting up {type(encoder).__name__}...")
    encoder.init(device)
    if encoder_batch_size is not None and hasattr(encoder, "batch_size"):
        encoder.batch_size = encoder_batch_size

    # Other ranks follow.
    if dist.get_rank() == 0:
        torch.distributed.barrier()

    ns = NoiseScheduleEDM()
    if method == "heun":
        heun = Heun(ns)

        def heun_sampler(model_fn, z):
            with torch.no_grad():
                x = heun.sample(
                    model_fn,
                    z,
                    steps=nfe,
                    t_start=sigma_max,
                    t_end=sigma_min,
                    skip_type=diz,
                )
                return x, nfe

        sampler_fn = heun_sampler

    elif method == "dpm_solver++":
        dpm_solver = DPM_Solver(ns, algorithm_type="dpmsolver++", correcting_x0_fn=None)

        def dpm_solver_sampler(model_fn, z):
            with torch.no_grad():
                x = dpm_solver.sample(
                    model_fn,
                    z * sigma_max,
                    steps=nfe,
                    t_start=sigma_max,
                    t_end=sigma_min,
                    order=order,
                    skip_type=diz,
                    lower_order_final=True,
                    denoise_to_zero=False,
                )
                return x, nfe

        sampler_fn = dpm_solver_sampler
    elif method == "uni_pc":
        uni_pc = UniPC(
            ns,
            algorithm_type="data_prediction",
            correcting_x0_fn=None,
            variant=unipc_variant,
        )

        def uni_pc_sampler(model_fn, z):
            with torch.no_grad():
                x = uni_pc.sample(
                    model_fn,
                    z * sigma_max,
                    steps=nfe,
                    t_start=sigma_max,
                    t_end=sigma_min,
                    order=order,
                    skip_type=diz,
                    lower_order_final=True,
                    denoise_to_zero=False,
                )
                return x, nfe

        sampler_fn = uni_pc_sampler

    elif method == "tada":
        ns = TADA_NoiseScheduleEDM()
        dyn = TADAdyn(nd, k, ns)
        deis_solver = DEIS_solver(ns, dyn, benchmark=benchmark)

        def tada_deis_sampler(model_fn, z):
            with torch.no_grad():
                x = deis_solver.sample(
                    model_fn,
                    z,
                    steps=nfe,
                    diz=diz,
                    kappa_max=sigma_max,
                    kappa_min=sigma_min,
                    kappa_seq=None,
                    order=order,
                )
                return x, nfe

        sampler_fn = tada_deis_sampler
    else:
        assert False, f"Method {method} not supported."

    # Divide seeds into batches.
    num_batches = (
        max((len(seeds) - 1) // (max_batch_size * dist.get_world_size()) + 1, 1)
        * dist.get_world_size()
    )
    rank_batches = np.array_split(np.arange(len(seeds)), num_batches)[
        dist.get_rank() :: dist.get_world_size()
    ]
    if verbose:
        dist.print0(f"Generating {len(seeds)} images...")

    # Return an iterable over the batches.
    class ImageIterable:
        def __len__(self):
            return len(rank_batches)

        def __iter__(self):
            # Loop over batches.
            for batch_idx, indices in enumerate(rank_batches):
                r = dnnlib.EasyDict(
                    images=None,
                    labels=None,
                    noise=None,
                    batch_idx=batch_idx,
                    num_batches=len(rank_batches),
                    indices=indices,
                )
                r.seeds = [seeds[idx] for idx in indices]
                if len(r.seeds) > 0:

                    # Pick noise and labels.
                    rnd = StackedRandomGenerator(device, r.seeds)
                    r.noise = rnd.randn(
                        [
                            len(r.seeds),
                            net.img_channels,
                            net.img_resolution,
                            net.img_resolution,
                        ],
                        device=device,
                    )
                    r.labels = None
                    if net.label_dim > 0:
                        r.labels = torch.eye(net.label_dim, device=device)[
                            rnd.randint(
                                net.label_dim, size=[len(r.seeds)], device=device
                            )
                        ]
                        if class_idx is not None:
                            r.labels[:, :] = 0
                            r.labels[:, class_idx] = 1
                    # Generate images.
                    noise_pred_fn = (
                        TADA_model_wrapper(net, ns, r.labels)
                        if method == "tada"
                        else model_wrapper(net, ns, r.labels)
                    )
                    samples_raw, n = sampler_fn(noise_pred_fn, r.noise)
                    r.images = encoder.decode(samples_raw)

                    # Save images.
                    if outdir is not None:
                        for seed, image in zip(
                            r.seeds, r.images.permute(0, 2, 3, 1).cpu().numpy()
                        ):
                            image_dir = (
                                os.path.join(outdir, f"{seed//1000*1000:06d}")
                                if subdirs
                                else outdir
                            )
                            os.makedirs(image_dir, exist_ok=True)
                            PIL.Image.fromarray(image, "RGB").save(
                                os.path.join(image_dir, f"{seed:06d}.png")
                            )

                # Yield results.
                torch.distributed.barrier()  # keep the ranks in sync
                yield r

    return ImageIterable()


# ----------------------------------------------------------------------------
# Parse a comma separated list of numbers or ranges and return a list of ints.
# Example: '1,2,5-10' returns [1, 2, 5, 6, 7, 8, 9, 10]


def parse_int_list(s):
    if isinstance(s, list):
        return s
    ranges = []
    range_re = re.compile(r"^(\d+)-(\d+)$")
    for p in s.split(","):
        m = range_re.match(p)
        if m:
            ranges.extend(range(int(m.group(1)), int(m.group(2)) + 1))
        else:
            ranges.append(int(p))
    return ranges


# ----------------------------------------------------------------------------
# Command line interface.
