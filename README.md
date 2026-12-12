# CNN decoder for the surface code

A fully convolutional neural-network decoder for the surface code, combined with a minimum-weight perfect matching (MWPM) mop-up decoder. The approach follows Gicev, Hollenberg & Usman, *A scalable and fast artificial neural network syndrome decoder for surface codes* ([arXiv:2110.05854](https://arxiv.org/abs/2110.05854), Quantum 7, 1058, 2023).

The network is trained on one code distance and applied, with the same weights, to larger codes.

## Overview

| Component | Implementation |
|---|---|
| Code | Unrotated planar surface code, [[d² + (d−1)², 1, d]], built from scratch on a (2d−1)×(2d−1) grid |
| Noise | Code-capacity depolarizing noise on data qubits (X, Y, Z each with probability p/3) |
| Baseline | MWPM with [PyMatching](https://github.com/oscarhiggott/PyMatching), X and Z decoded independently |
| Input | 4-channel image: Z-check syndrome, X-check syndrome, X-boundary mask, Z-boundary mask |
| Model | 3 × Conv2d 11×11 (4 → 9 → 9 → 2 channels), ReLU, same padding; 16,355 parameters; receptive-field radius 15 |
| Output | Per-qubit logits for P(X error) and P(Z error); a Y error is both |
| Training | d = 7, on-the-fly GPU data generation, masked binary cross-entropy, curriculum p: 3% → 15%, Adam + cosine schedule |
| Decoding | Iterative CNN passes (threshold, flip, update syndrome), then MWPM on the residual syndrome |

## Results

**MWPM baseline.** Logical error rate (20,000 shots per point):

| d \ p | 0.05 | 0.08 | 0.10 | 0.12 | 0.14 | 0.16 |
|---|---|---|---|---|---|---|
| 5 | 0.0145 | 0.0566 | 0.0993 | 0.1613 | 0.2193 | 0.2921 |
| 7 | 0.0062 | 0.0338 | 0.0735 | 0.1385 | 0.2117 | 0.2969 |
| 9 | 0.0019 | 0.0208 | 0.0554 | 0.1163 | 0.2075 | 0.3011 |

The curves cross at p ≈ 15%, consistent with the known MWPM threshold for this noise model. Below threshold, each increase of d by 2 suppresses the logical error rate by about 3×.

**CNN.**
- At p = 10%, the network reaches a per-qubit loss of 0.088 against 0.245 for a constant-prior baseline (recall 66.5%, precision 82.9%).
- One CNN pass removes about 70–75% of syndrome defects, and five passes about 90–95%. This holds unchanged from d = 5 to d = 15, although the network was trained only at d = 7.

**CNN + MWPM vs MWPM.** With 5 passes and a 0.5 threshold, CNN + MWPM has a higher logical error rate than MWPM alone, and the gap grows with d. The diagnostics isolate the cause (d = 9, p = 5%, 20,000 shots):

| Threshold | 0 passes | 1 pass | 2 passes | 5 passes |
|---|---|---|---|---|
| 0.5 | 0.00150 | 0.00220 | 0.00450 | 0.01040 |
| 0.7 | 0.00150 | 0.00155 | 0.00225 | 0.00395 |
| 0.9 | 0.00150 | 0.00120 | 0.00125 | 0.00135 |

- **0 passes reproduces MWPM exactly**, so the pipeline itself is correct.
- **A single high-confidence pass performs on par with MWPM.**
- **Repeated passes degrade accuracy.** The network is trained only on fresh syndromes, so the residual syndromes after the first pass are out of distribution.

## Roadmap

- [ ] CNN diagnostics: single-error tests, degenerate patterns, calibration, capacity and training-length sweeps
- [ ] Canonical (degeneracy-reduced) training labels
- [ ] Training on residual syndromes for multi-pass decoding
- [ ] CNN probabilities as per-sample MWPM edge weights
- [ ] Circuit-level noise with [Stim](https://github.com/quantumlib/Stim) and a 3D (space-time) CNN

## Usage

Open `cnn_surface_code_decoder.ipynb` in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/azadprajapat/cnn-surface-code-decoder/blob/main/cnn_surface_code_decoder.ipynb)

Select a GPU runtime and run the cells in order. Dependencies: `numpy`, `torch`, `pymatching`, `matplotlib` (PyMatching is installed in the first cell).

## References

- S. Gicev, L. C. L. Hollenberg, M. Usman, *A scalable and fast artificial neural network syndrome decoder for surface codes*, Quantum 7, 1058 (2023). [arXiv:2110.05854](https://arxiv.org/abs/2110.05854)
- O. Higgott, C. Gidney, *Sparse Blossom: correcting a million errors per core second with minimum-weight matching* (2023). [arXiv:2303.15933](https://arxiv.org/abs/2303.15933)
- K. Meinerz, C.-Y. Park, S. Trebst, *Scalable neural decoder for topological surface codes*, PRL 128, 080505 (2022). [arXiv:2101.07285](https://arxiv.org/abs/2101.07285)
