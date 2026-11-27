# rtnhmc: round-trip updates of learned nonequilibrium Hamiltonian paths

Code for the paper *Round-Trip Updates of Learned Nonequilibrium Hamiltonian Paths: Predictable Acceptance and
Generalization in Lattice Field Theory* (M. Qian, [arXiv:2607.15682](https://arxiv.org/abs/2607.15682)).

Neural nonequilibrium Hamiltonian Monte Carlo (NHMC) learns a multistage path of stochastic Hamiltonian stages that
carries a simple initial field to configurations of a lattice field theory. A round-trip update walks back from the
current configuration along a reverse path to an intermediate field, generates a new configuration forward from the
same field, and accepts it with a Metropolis test that preserves the target distribution for any model parameters.
Its mean acceptance is approximately erfc(σ_s/2), where σ_s² is the conditional work variance at the shared
intermediate field. σ_s² can be measured on forward paths before any chain is run. The autocorrelation time of full
round trips follows τ_int ≈ C(1/α − 1/2) with C = 1.19. This repository holds a minimal version of the code for
two-dimensional φ⁴ theory.

**Links:** paper [arXiv:2607.15682](https://arxiv.org/abs/2607.15682) ·
blog post (English / Chinese) <https://qxxmax.github.io/assets/blog/nhmc/> ·
data, trained models and figure scripts: Zenodo, DOI [10.5281/zenodo.24163330](https://doi.org/10.5281/zenodo.24163330)

## Quick start (CPU is fine)

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt (Python 3.10-3.13)
conda activate rtnhmc
python code/build_notebook.py rtnhmc_demo.ipynb
jupyter lab rtnhmc_demo.ipynb
```

The notebook uses the trained model in `model/` (L = 8, κ = 0.27, T = 16 stages). It measures σ_s² on forward paths,
predicts the acceptance, runs short path-IMH, full and truncated round-trip chains, and compares acceptance, τ_int
and log Z with the predictions and with the long chains of the paper (`results/`). Without an NVIDIA GPU it uses a
laptop-sized setting (`MODE` in the first code cell), about 10 to 15 minutes on a laptop CPU.

## What the notebook shows

1. **The model and the three updates:** the path work W, path-IMH, full round trips (RT) and truncated round trips
   through stage s = 12 (pRT, the last four stages redrawn).
2. **Forward paths:** effective sample fraction of the weights, Pareto k̂, SNIS log Z.
3. **Conditional work variance:** σ_s² for s = 0 and s = 12 from 16 continuations per intermediate field, against
   the stored jackknife values, and the predicted acceptance erfc(σ_s/2).
4. **Short chains** of the three updates from forward-path starts.
5. **Acceptance and τ_int(|m|)** against erfc(σ/2), against C(1/α − 1/2) with C = 1.19, and against the paper's long
   chains of the same model; the longest rejection runs of path-IMH and of round trips.
6. **Free energy:** SNIS, one-way reverse and BAR bridge estimates of log Z from the RT chain, against the
   thermodynamic-integration reference.

## Repository layout

| Path | Contents |
|---|---|
| `code/phi4.py` | action, force and observables |
| `code/networks.py`, `code/kernels.py` | conditional networks, NHMC stage kernel, Z2 wrapper, initial distribution, model loading |
| `code/paths.py`, `code/updates.py` | forward and reverse paths with their work; path-IMH, RT and pRT transitions |
| `code/tau.py`, `code/free_energy.py` | τ_int rule and jackknife; SNIS, reverse and BAR estimates of log Z |
| `code/train_phi4.py` | training of a native model |
| `code/exp_wtail_var.py` | conditional work variance σ_s² with jackknife |
| `code/exp_chains.py` | long chains with the adaptive length rule of the paper |
| `code/build_notebook.py` | writes the demo notebook |
| `code/METHODS.md` | conventions (τ_int rule, burn-in, convergence criteria, jackknife, estimators) |
| `model/` | the notebook model: weights, configuration and training logs |
| `results/` | data used by the notebook: long chains and σ_s² of this model, log Z references |
| `tests/` | reversibility test of path-IMH, RT and pRT on an exactly solvable L = 2 lattice; τ_int rule on AR(1) chains |

## Train and run

```bash
python code/train_phi4.py --kernel nhmc_resid2 --use-z2 --odd-nets --fixed-pflip 0.5 --L 8 --n-leapfrog 5 \
    --batch-size 48 --buffer --buffer-start 1000 --buffer-chains 64 --buffer-every 2 --buffer-size 20000 \
    --buffer-weight 1.0 --kappa-min 0.27 --kappa-max 0.27 --num-steps 16 --epochs 20000 --seed 0 \
    --device cuda --save-dir runs/L8_k0.27_buf_s0
python code/exp_wtail_var.py --run-dir runs/L8_k0.27_buf_s0 --kappa 0.27 --n 16384 --R 16 --threads 4 --out runs/sigma2_L8_k027.json
python code/exp_chains.py --run-dir runs/L8_k0.27_buf_s0 --ckpt kernel_final.pt --kappa 0.27 --method rt \
    --n-chains 4 --device cpu --out runs/chains_L8_k027_rt.json
```

`--method` is `imh`, `rt` or `rtp:s`. `--L` and `--L2` run a frozen model on another lattice size. Tests:
`python -m pytest -s tests`.

## Data

Trained models, chains, references, figure data and plotting scripts: Zenodo, DOI
[10.5281/zenodo.24163330](https://doi.org/10.5281/zenodo.24163330) (CC-BY-4.0).
