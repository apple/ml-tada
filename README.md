
# TADA: Improved Diffusion Sampling with Training-free Augmented DynAmics

This is the official Repo for [TADA: Improved Diffusion Sampling with Training-free Augmented DynAmics](https://arxiv.org/pdf/2506.21757)

---
<!-- Top: full-width dynamic-prop diagram -->
<p align="center">
  <div style="display:inline-block; background:#fff; padding:8px;">
    <img src="asset/demo.png"
         alt="Full demo (solver + efficiency/diversity)"
         style="max-width:100%; height:auto; display:block;"/>
  </div>
</p>


## Requirement
```
bash install/setup.sh
```
Dependent repo will be downloed at the `third_party` folder.

---
## Getting started
1. For the typical model, we recommend to use the `model_wrapper` similar to [DPM_Solver++](https://github.com/LuChengTHU/dpm-solver). See example in `tada_util/utils.py`.

2. For simplicity, you need to define the the map between time condition injected into network and $\kappa_t:=\sigma_t/\mu_t$. See example in `tada_util/utils.py`.

3. Once you obtain $\kappa_t$, we provide function `kappa_to_tada_t` and `tadat_to_kappa` in `tada_util/tada_dynamics.py`, by which you can easily switch between TADA time to the typical diffusion time schedule.  

<p align="center">
  <img
    src="asset/time_cond.png"
    alt="Full demo (solver + efficiency/diversity)"
    style="width:50%; height:auto; display:inline-block;"
  />
</p>

4. For TADA dynamics, there is a function called `prepare_network_input` in `tada_util/tada_dynamics.py`. This is the core function to prepare multi-variable $X_t$ to $y_t$ and send it to the pretrained network.


We also provide the diffuser scheduler, and one can simply use it as 
```python
from tada_utils.solvers.scheduling_deis_multistep_momentum import momentumDEISMultistepScheduler

...

pipe.scheduler = momentumDEISMultistepScheduler(
    use_flow_sigmas=True,
    prediction_type="flow_prediction",
    flow_shift=3,
    nd=args.nd, #number of variables
    k=args.k, #last variable initial standard deviation
    benchmark=args.benchmark, #X_0 induce y_0 or y_0 induce X_0
    solver_order=(3 if args.cfg == 1.0 else 2),
)
```
The example and reproduce code is provided at `codebase/SD3/sample.py`. The benchmark means whether you use exactly same initial network input $y_0$. It will hurt TADA performance because now each variable is not iid sampled Gaussian, due to the fact that we need to make sure $r_0^TX_0=y_0$. If we turn off the benchmark, then the initial condition is sampled iid gaussian and $y_0$ is induced by $X_0$.
## Code Reproduce

**Comparision of EDM checkpoint**
```
bash codebase/edm/sample.sh
```
**Ablation of EDM with different N**
```
bash codebase/edm/N_ablation.sh
```
**Comparision of EDM2 checkpoint**
```
bash codebase/edm2/sample.sh
```
The numerical evaluation results for edm and EDM2 will be stored in `<edm/edm2>_experiment_results.csv`


**Comparision of SD3 checkpoint**

Before running the SD3 experiments, please do remember to login your huggingface account in order to download the checkpoint:

```
huggingface-cli login --token <your_token>
```
Then you can run:
```
bash codebase/SD3/sample.sh
```
To evaluate the hpsv2 score of generated results, simply run
```python
import hpsv2

# <image_path> is the same as <image_path> in the prevoius part.
# <hps_version> is the version of HPS model, it can be v2 or v2.1. Default to v2.1.
hpsv2.evaluate("<images_path>", hps_version="<hps_version>") 
```