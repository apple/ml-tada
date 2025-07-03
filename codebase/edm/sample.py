#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
import os, sys


from ipdb import set_trace as debug
from absl import app
from absl import flags
import torchvision.utils as vutils
import tqdm
import os
import torch
import numpy as np


from third_party.dpm_solver_v3.codebases.edm.samplers.dpm_solver import DPM_Solver
from third_party.dpm_solver_v3.codebases.edm.samplers.uni_pc import UniPC
from third_party.dpm_solver_v3.codebases.edm.samplers.heun import Heun
from third_party.dpm_solver_v3.codebases.edm.samplers.utils import NoiseScheduleEDM, model_wrapper
from third_party.edm import dnnlib
from third_party.edm.torch_utils import distributed as dist
from third_party.edm.fid import calculate_inception_stats,calculate_fid_from_inception_stats

from tada_utils.solvers.DEIS import DEIS_solver
from tada_utils.tada_dynamics import TADAdynamics as TADAdyn
from tada_utils.utils import TADA_model_wrapper,TADA_NoiseScheduleEDM
import pickle
import sys
import PIL.Image
import pandas as pd

FLAGS = flags.FLAGS

flags.DEFINE_string(  "method",           None,       "Method: heun/dpm_solver++/uni_pc/dpm_solver_v3")
flags.DEFINE_string(  "unipc_variant",    "bh1",      "UniPC variant: bh1/bh2")
flags.DEFINE_integer( "steps",            10,         "Number of sampling steps")
flags.DEFINE_integer( "order",            3,          "Order for sampling")
flags.DEFINE_integer( "nd",               2,          "Number of N variables")
flags.DEFINE_float(   "k",                1.0,        "The scaling of std of last variable")
flags.DEFINE_integer( "benchmark",        0,          "Whether or not using benchmark for exactly same comparison. It will hurt TADA because we need to compromise the IID assumption.")
flags.DEFINE_float(   "sigma_max",        80.0,       "Starting std for prior")
flags.DEFINE_boolean( "denoise_to_zero",  False,      "Denoise at the last step")
flags.DEFINE_string(  "diz",              "logSNR",   "The timestep schedule for sampling")

flags.mark_flags_as_required(["method"])

class StackedRandomGenerator:
    def __init__(self, device, seeds):
        super().__init__()
        self.generators = [torch.Generator(device).manual_seed(int(seed) % (1 << 32)) for seed in seeds]

    def randn(self, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randn(size[1:], generator=gen, **kwargs) for gen in self.generators])

    def randn_like(self, input):
        return self.randn(input.shape, dtype=input.dtype, layout=input.layout, device=input.device)

    def randint(self, *args, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randint(*args, size=size[1:], generator=gen, **kwargs) for gen in self.generators])

def main(argv):
    sample(
        FLAGS.method,
        FLAGS.steps,
        FLAGS.nd,
        FLAGS.order,
        FLAGS.diz,
        FLAGS.denoise_to_zero,
        FLAGS.unipc_variant,
        sigma_max=FLAGS.sigma_max,
        k=FLAGS.k,
        benchmark=FLAGS.benchmark,
    )


def sample(
    method,
    steps,
    nd,
    order,
    diz,
    denoise_to_zero,
    unipc_variant,
    batch_size=256,
    sigma_min=0.002,
    sigma_max=80,
    k=1,
    kappa_seq=None, #you can also input a sequence of kappa (sigma/mu), if it is none then we will generate a seq
    benchmark=0,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dist.init()
    seeds           = np.arange(0,50000)
    num_batches     = ((len(seeds) - 1) // (64 * dist.get_world_size()) + 1) * dist.get_world_size()
    all_batches     = torch.as_tensor(seeds).tensor_split(num_batches)
    rank_batches    = all_batches[dist.get_rank() :: dist.get_world_size()]

    # Rank 0 goes first.
    if dist.get_rank() != 0:
        torch.distributed.barrier()

    # Load network.
    ckpt_path="https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-imagenet-64x64-cond-adm.pkl"
    dist.print0(f'Loading network from "{ckpt_path}"...')
    with dnnlib.util.open_url(ckpt_path, verbose=(dist.get_rank() == 0)) as f:
        net = pickle.load(f)['ema'].to(device)

    if dist.get_rank() == 0:
        torch.distributed.barrier()
        

    if method == "heun":
        ns      = NoiseScheduleEDM()
        heun    = Heun(ns)

        def heun_sampler(model_fn, z):
            with torch.no_grad():
                x = heun.sample(
                    model_fn,
                    z,
                    steps=steps,
                    t_start=sigma_max,
                    t_end=sigma_min,
                    diz=diz,
                )
                return x, steps

        sampling_fn = heun_sampler

    elif method == "dpm_solver++":
        ns          = NoiseScheduleEDM()
        dpm_solver  = DPM_Solver(ns, algorithm_type="dpmsolver++", correcting_x0_fn=None)

        def dpm_solver_sampler(model_fn, z):
            with torch.no_grad():
                x = dpm_solver.sample(
                    model_fn,
                    z*sigma_max,
                    steps=steps - 1 if denoise_to_zero else steps,
                    t_start=sigma_max,
                    t_end=sigma_min,
                    order=order,
                    skip_type=diz,
                    lower_order_final=True,
                    denoise_to_zero=denoise_to_zero,
                )
                return x, steps

        sampling_fn = dpm_solver_sampler
    elif method == "uni_pc":
        ns      = NoiseScheduleEDM()
        uni_pc  = UniPC(ns, algorithm_type="data_prediction", correcting_x0_fn=None, variant=unipc_variant)

        def uni_pc_sampler(model_fn, z):
            with torch.no_grad():
                x = uni_pc.sample(
                    model_fn,
                    z*sigma_max,
                    steps=steps - 1 if denoise_to_zero else steps,
                    t_start=sigma_max,
                    t_end=sigma_min,
                    order=order,
                    skip_type=diz,
                    lower_order_final=True,
                    denoise_to_zero=denoise_to_zero,
                )
                return x, steps

        sampling_fn = uni_pc_sampler

    elif method == "tada":
        ns = TADA_NoiseScheduleEDM()
        dyn= TADAdyn(nd,k,ns)
        deis_solver=DEIS_solver(ns,dyn,benchmark=benchmark) #you can customize your own solver. Now we only consider DEIS(https://arxiv.org/abs/2204.13902)
        def tada_deis_sampler(model_fn, z):
            with torch.no_grad():
                x = deis_solver.sample(
                    model_fn,
                    z,
                    steps=steps,
                    diz=diz,
                    kappa_max=sigma_max, #kappa := sigma_t/mu_t
                    kappa_min=sigma_min,
                    kappa_seq=kappa_seq, #you can also input a sequence of kappa
                    order=order,
                )
                return x, steps

        sampling_fn = tada_deis_sampler
    else:
        assert False, f"Method {method} not supported."


    for batch_seeds in tqdm.tqdm(rank_batches, unit='batch', disable=(dist.get_rank() != 0)):
        torch.distributed.barrier()
        batch_size = len(batch_seeds)
        if batch_size == 0:
            continue

        # Pick latents and labels.
        rnd     = StackedRandomGenerator(device, batch_seeds)
        latents = rnd.randn([batch_size, net.img_channels, net.img_resolution, net.img_resolution], device=device)

        class_labels = None
        if net.label_dim:
            class_labels = torch.eye(net.label_dim, device=device)[rnd.randint(net.label_dim, size=[batch_size], device=device)]
    
        model_pred_fn   = TADA_model_wrapper(net, ns, class_labels) if method == 'tada' else model_wrapper(net, ns, class_labels)
        samples_raw, n  = sampling_fn(model_pred_fn, latents)
        samples_raw     = (samples_raw + 1) / 2
        samples         = (samples_raw * 255).clip(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        images_np       = samples.reshape((-1, net.img_resolution, net.img_resolution, net.img_channels))

        for seed, image_np in zip(batch_seeds, images_np):
            image_dir   = os.path.join('out', f'{seed-seed%1000:06d}')
            os.makedirs(image_dir, exist_ok=True)
            image_path  = os.path.join(image_dir, f'{seed:06d}.png')

            if image_np.shape[2] == 1:
                PIL.Image.fromarray(image_np[:, :, 0], 'L').save(image_path)
            else:
                PIL.Image.fromarray(image_np, 'RGB').save(image_path)

    torch.distributed.barrier()

    ref_path='https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/imagenet-64x64.npz' # we do not do experiments on cifar10 cuz simply the results are too close and the problem by itself is too toy.

    with dnnlib.util.open_url(ref_path) as f:
        ref = dict(np.load(f))
        
    mu, sigma   = calculate_inception_stats(image_path='out', num_expected=50000, seed=0, max_batch_size=512)
    fid_val     = calculate_fid_from_inception_stats(mu, sigma, ref['mu'], ref['sigma'])

    experiment_result={'method':method,
                        'order':order,
                        'nfe':steps,
                        'nd':nd,
                        'k':k,
                        'sigma_max':sigma_max,
                        'unipc_variant':unipc_variant,
                        'benchmark':benchmark,
                        'diz':diz}

    experiment_result['fid']=fid_val
    df_new = pd.DataFrame([experiment_result])

    exp_folder      = 'experiment_results'
    results_file    = exp_folder+'/edm.csv'
    os.makedirs(exp_folder, exist_ok=True)

    if dist.get_rank()==0:
        if os.path.exists(results_file):
            df_new.to_csv(results_file, mode='a', header=False, index=False)
            print("Appended new experiment results to the existing table.")
        else:
            df_new.to_csv(results_file, mode='w', header=True, index=False)
            print("Created a new table with experiment results.")

    torch.distributed.barrier()
    dist.print0('Done.')
    torch.distributed.destroy_process_group()
    sys.exit()
    

if __name__ == "__main__":
    app.run(main)
