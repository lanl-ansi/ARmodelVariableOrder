# Sampling-using-AR-models

This repository accompanies the manuscript *Graph-Informed Variable Ordering for Autoregressive Ising Models*. It contains code and saved results for studying how the order in which spins are sampled affects the accuracy of learned autoregressive models, particularly when training data are limited.

## Experiments

All models are trained on finite samples. For each ordering, we learn the conditional spin distributions and generate configurations by ancestral sampling.

| System | Method | Orderings | Evaluation |
| --- | --- | --- | --- |
| 5 × 5 ferromagnetic and spin-glass Ising models | Polynomial interaction screening (ISE) in Julia | Sequential, checkerboard, diagonal, greedy | Total variation (TV) distance and forward and reverse KL divergences per spin, plus generated-sample errors in the appendix |
| 10 × 10 ferromagnetic and spin-glass Ising models | Neural interaction screening (NeurISE) in Python | Sequential, diagonal, greedy | Held-out negative log-likelihood (NLL) and a reverse-KL surrogate, both per spin |
| D-Wave 2X device data, 62 spins | ISE for graph reconstruction and NeurISE for conditional distributions | Sequential, cross, greedy | Held-out NLL per spin and empirical TV distance |

For the 5 × 5 lattices, we enumerate all 2²⁵ configurations to evaluate the learned distributions exactly. For the larger systems, a single neural network represents all spin conditionals for each fitted model.

## Saved results

The Julia experiments use JLD2 files (`.jld2`). The Python experiments use PyTorch checkpoints (`.pt`) containing fitted network parameters and evaluation scores.

For files distributed through [GitHub Releases](../../releases), download the relevant assets and place the extracted results in `Results/` relative to the notebook's working directory. Keep the original checkpoint filenames.

### 5 × 5 lattices

The Julia scripts cover learning and sampling for both the ferromagnetic and spin-glass models. To inspect a saved result, load the `results` entry with JLD2.

```julia
using JLD2

results = load("Results/results_5x5_ferro_beta=02.jld2", "results")
summary = results[:summary]
trial_errors = results[:trial_errors]
```

The main figures compare the learned distribution with the exact target. The appendix compares empirical distributions from generated samples with the same target.

### 10 × 10 lattices

- `Learning_Sampling_Neurise_Ferro_clean.ipynb` covers the ferromagnet at β = 0.2, 0.44, and 0.6.
- `Learning_Sampling_Neurise_SpinGlass_clean.ipynb` covers the spin glass at β = 0.6, 0.8, and 1.0.

Select the inverse temperature and set `mode = "paper"` to load the saved results. Set `mode = "train"` to fit new networks using the corresponding sample data and, for the spin glass, the coupling realizations. New runs are saved under `Results/reruns/`.

### D-Wave 2X

Use `Learning_Sampling_Neurise_DWave.ipynb` with the consolidated checkpoint `results_DWave_Ml_sweep_T5_TVref100K.pt`. The notebook uses the orderings and parent sets saved after graph reconstruction.

| Mode | What it does |
| --- | --- |
| `"paper"` | Regenerates the figure from the saved scores. |
| `"evaluate"` | Recomputes the scores using the saved networks. |
| `"train"` | Fits and evaluates new networks. |

The evaluation and training modes also require `Data/Samples_D-Wave.csv` with the original row order and frequency counts. The NLL uses 20,000 held-out device reads. The TV calculation compares each of 20 generated batches of 100,000 configurations with a fixed reference of 100,000 device reads.

## License

This code is provided under a BSD license as part of the Optimization, Inference and Learning for Advanced Networks project, C18014.

## Reference

The citation below refers to the earlier preprint. The manuscript revision corresponding to these experiments has yet to be posted on arXiv.

```bibtex
@article{biswal2026selecting,
  title={Selecting Optimal Variable Order in Autoregressive Ising Models},
  author={Biswal, Shiba and Vuffray, Marc and Lokhov, Andrey Y},
  journal={arXiv preprint arXiv:2602.20394},
  year={2026}
}
```
