#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
import os, sys
import random
import argparse
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from ipdb import set_trace as debug
import hpsv2
from diffusers import UniPCMultistepScheduler, SASolverScheduler
from tada_utils.solvers.scheduling_deis_multistep_momentum import (
    momentumDEISMultistepScheduler,
)
from sd3_pipeline import StableDiffusion3Pipeline as FM


def initialize_distributed():
    rank, world_size = 0, 1
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(rank)
    return rank, world_size


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_pipeline(name, args):

    pipe = FM.from_pretrained(
        "stabilityai/stable-diffusion-3.5-large", torch_dtype=torch.bfloat16
    ).to("cuda")
    if name == "tada":
        pipe.scheduler = momentumDEISMultistepScheduler(
            use_flow_sigmas=True,
            prediction_type="flow_prediction",
            flow_shift=3,
            nd=args.nd,
            k=args.k,
            benchmark=args.benchmark,
            solver_order=(3 if args.cfg == 1.0 else 2),
        )
    elif name == "sa":
        pipe.scheduler = SASolverScheduler(
            use_flow_sigmas=True,
            prediction_type="flow_prediction",
            flow_shift=3,
        )
    else:
        pipe.scheduler = UniPCMultistepScheduler(
            use_flow_sigmas=True,
            prediction_type="flow_prediction",
            flow_shift=3,
            solver_order=(3 if args.cfg == 1.0 else 2),
        )
    return pipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["tada", "sa", "unipc"], required=True)
    parser.add_argument("--nfe", type=int, default=15)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--nd", type=int, default=2)
    parser.add_argument("--k", type=float, default=1)
    parser.add_argument("--benchmark", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # ─── distributed + per‐rank seed ───────────────────────────────────────────────
    rank, world_size = initialize_distributed()

    # each rank just gets a unique stream:
    seed = args.seed + rank
    set_seed(seed)
    generator = torch.Generator("cuda").manual_seed(seed)

    # ─── load the requested pipeline ────────────────────────────────────────────────
    pipe = load_pipeline(args.pipeline, args)

    # ─── prompts + output dirs ─────────────────────────────────────────────────────
    all_prompts = hpsv2.benchmark_prompts("all")
    artifact_root = "experiment_results"

    for style, prompts in all_prompts.items():
        out_dir = os.path.join(
            artifact_root, f"nfe{args.nfe}_cfg{args.cfg}", args.pipeline, style
        )
        if rank == 0:
            os.makedirs(out_dir, exist_ok=True)
        if dist.is_initialized():
            dist.barrier()

        # each rank handles a slice
        for idx, prompt in list(enumerate(prompts))[rank::world_size]:

            latent = None
            if not args.benchmark and args.pipeline == "tada":
                resolution = 1024
                c, w, h = (
                    pipe.vae.config.latent_channels,
                    resolution // pipe.vae_scale_factor,
                    resolution // pipe.vae_scale_factor,
                )
                latent = pipe.scheduler.init_tada_latent([len([prompt]), c, w, h])

            result = pipe(
                [prompt],
                num_inference_steps=args.nfe,
                num_images_per_prompt=1,
                guidance_scale=args.cfg,
                zero_steps=0,
                generator=generator,
                latents=latent,
            )
            img = result.images[0] if hasattr(result, "images") else result[0][0]
            img.save(os.path.join(out_dir, f"{idx:05d}.jpg"))

        if dist.is_initialized():
            dist.barrier()

    if rank == 0:
        print(f"Done sampling  {os.path.join(artifact_root, args.pipeline)}")


if __name__ == "__main__":
    main()
