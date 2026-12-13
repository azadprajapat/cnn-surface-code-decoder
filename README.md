# CNN decoder for the surface code

A fully convolutional neural-network decoder for the surface code, combined with a minimum-weight perfect matching (MWPM) mop-up decoder. The approach follows Gicev, Hollenberg & Usman, *A scalable and fast artificial neural network syndrome decoder for surface codes* ([arXiv:2110.05854](https://arxiv.org/abs/2110.05854), Quantum 7, 1058, 2023).

The network is trained at one code distance (d = 7) and applied, with the same weights, to codes up to d = 15.

**Main result:** under code-capacity depolarizing noise, one CNN pass followed by MWPM gives **19–50% fewer logical errors than MWPM alone** at every distance and error rate tested. That is about 2× fewer below p = 8%. The threshold stays at about 15.5%.

## How it works

```
syndrome (Z checks, X checks)
        │
        ▼
4-channel image  ──►  CNN (3 conv layers, 11×11)  ──►  P(X error), P(Z error) per data qubit
                                                              │
                                              flip qubits with P > 0.5, update syndrome
                                                              │
                                                              ▼
                                              MWPM (PyMatching) on the residual syndrome
                                                              │
                                                              ▼
                                         total correction = CNN flips ⊕ MWPM correction
```

The CNN is fully convolutional, so the same weights apply to any code distance. It sees the X- and Z-check syndromes together, which lets it exploit the X/Z correlation of Y errors that independent MWPM ignores. MWPM guarantees that the final correction clears the syndrome.

## Overview

| Component | Implementation |
|---|---|
| Code | Unrotated planar surface code, [[d² + (d−1)², 1, d]], built from scratch on a (2d−1)×(2d−1) grid |
| Noise | Code-capacity depolarizing noise on data qubits (X, Y, Z each with probability p/3) |
| Baseline | MWPM with [PyMatching](https://github.com/oscarhiggott/PyMatching), X and Z decoded independently |
| Input | 4-channel image: Z-check syndrome, X-check syndrome, X-boundary mask, Z-boundary mask |
| Model | 3 × Conv2d 11×11 (4 → 32 → 32 → 2 channels), ReLU, same padding; 147,202 parameters; receptive-field radius 15 |
| Output | Per-qubit logits for P(X error) and P(Z error); a Y error is both |
| Training | d = 7, 20,000 steps × batch 512, on-the-fly GPU data generation, masked binary cross-entropy, per-sample p ∈ [1%, p_max] with p_max ramped 3% → 16% over the first 30% of steps, Adam + cosine schedule; the checkpoint with the best logical error rate on a fixed benchmark is kept |
| Decoding | One CNN pass (flip qubits with P > 0.5, update the syndrome), then MWPM on the residual syndrome |

## Results

### CNN + MWPM vs MWPM

![CNN + MWPM vs MWPM](images/cnn_vs_mwpm.png)

Solid lines: MWPM. Dashed lines: CNN + MWPM. Error bars: 1σ binomial.

Logical error rate. Each pair of numbers uses the same error samples (100,000 shots at p = 5%, 30,000 elsewhere):

| d | decoder | p = 0.05 | 0.08 | 0.10 | 0.12 | 0.14 | 0.16 |
|---|---|---|---|---|---|---|---|
| 5 | MWPM | 0.01625 | 0.05733 | 0.10083 | 0.15817 | 0.22240 | 0.28940 |
| | CNN + MWPM | **0.00814** | **0.03413** | **0.06713** | **0.11177** | **0.17303** | **0.23520** |
| 7 | MWPM | 0.00571 | 0.03513 | 0.07357 | 0.13210 | 0.20943 | 0.29977 |
| | CNN + MWPM | **0.00305** | **0.01983** | **0.04950** | **0.09660** | **0.16127** | **0.24403** |
| 9 | MWPM | 0.00194 | 0.01973 | 0.05303 | 0.11623 | 0.20067 | 0.29670 |
| | CNN + MWPM | **0.00109** | **0.01270** | **0.03513** | **0.08320** | **0.15477** | **0.24097** |
| 15 | MWPM | 0.00008 | 0.00427 | 0.02200 | 0.07470 | 0.17827 | 0.31227 |
| | CNN + MWPM | **0.00003** | **0.00217** | **0.01363** | **0.04823** | **0.12933** | **0.25273** |

- **The improvement is largest at low p:** −44% to −50% at p = 5%, falling to −19% at p = 16%. (d = 15 at p = 5% has only 8 vs 3 failures, too few to quantify.)
- **It transfers to unseen sizes.** At d = 15, which the network was never trained on, the reduction is −38% at p = 10% and −49% at p = 8%.
- **Same error suppression with distance.** From d = 7 to d = 9 at p = 5%, the logical error rate drops by ×2.9 for MWPM and ×2.8 for CNN + MWPM. The CNN lowers the prefactor without changing the scaling.

### Threshold

![Threshold crossings](images/threshold.png)

Sweep over d = 7, 9, 11, 13 and p = 13–19% (20,000 shots per point). Interpolating the crossing of the d = 7 and d = 13 curves:

| Decoder | Threshold |
|---|---|
| MWPM (this work) | ≈ 15.4% |
| **CNN + MWPM (this work)** | **≈ 15.5%** |

The two thresholds agree within the statistical uncertainty (about ±0.2%). The CNN shifts every curve down by a roughly constant factor but does not move the crossing point.

For context, published thresholds for the same noise model:

| Decoder | Threshold |
|---|---|
| Gicev et al. (5 CNN passes + HDRG) | ~13.8% |
| MWPM, X and Z decoded independently | ~15% |
| Correlation-aware matching | 17.76% ([arXiv:2202.11239](https://arxiv.org/abs/2202.11239)) |
| Wootton & Loss (Markov chain Monte Carlo) | 18.5% ([arXiv:1202.4316](https://arxiv.org/abs/1202.4316)) |
| Optimal decoder (statistical-mechanics bound) | ~18.9% |

Gicev et al. use HDRG as the mop-up decoder, which is faster but less accurate than MWPM. The improvement here therefore comes at a higher decoding cost and is not a like-for-like comparison.

**Interpretation.** MWPM ignores the correlation between X and Z errors that a Y error creates. The CNN sees both syndromes together and uses this correlation in its single local pass, which removes most of the easy errors. The residual syndrome is still decoded by MWPM with X and Z treated independently. Near threshold, most of the decoding is done by MWPM, so the benefit fades. Raising the threshold would require the correlation inside the matching itself.

### MWPM baseline

![MWPM baseline](images/mwpm_baseline.png)

The from-scratch code and PyMatching baseline reproduce the known MWPM behaviour: the curves cross at p ≈ 15%, and below threshold each increase of d by 2 suppresses the logical error rate by about 3×.

### Diagnostics

The first version (hidden width 9, 4,000 training steps, 5 passes) was **worse** than MWPM. A set of diagnostics isolated the causes:

| Test | Finding |
|---|---|
| Single-error inputs | Every single X, Z and Y error is corrected exactly. The network learned the code structure, the boundaries and the Y correlation. |
| Degenerate patterns | For two-defect patterns with two equally likely explanations, the per-qubit marginals are near 0.5 and mutually inconsistent. Thresholding at 0.5 gives half-corrections or flips a whole stabilizer, which makes no progress. |
| Calibration (p = 10%) | Predicted probabilities match observed frequencies closely. 52% of real errors receive P > 0.7, 25% fall in 0.3–0.7 (degeneracy), and 22% receive P < 0.3 (errors in the interior of chains, which produce no local syndrome). |
| Capacity and training length | Validation loss 0.088 (width 9, 4k steps) → 0.073 (width 9, 12k or width 32, 4k) → **0.061 (width 32, 12k)**. The original model was too small and undertrained. |
| Number of passes | With the small model, each additional pass increased the logical error rate, because the residual syndromes are out of distribution and the hard 0.5 decisions compound. |

![Calibration and output distribution](images/calibration.png)

Left: the CNN's probabilities are well calibrated. Right: the confident peak near P = 1 holds about half of the real errors; the rest sit in the degenerate middle range or are invisible locally.

### Training ablation

Each variant was trained for 20,000 steps with width 32. Scores are logical error rates on a fixed benchmark; MWPM gives 0.0217 / 0.0552 / 0.0248.

| Variant | d = 9, p = 8% | d = 9, p = 10% | d = 15, p = 10% | d = 9, p = 10%, 5 passes |
|---|---|---|---|---|
| A: raw labels | **0.0118** | 0.0363 | 0.0148 | 0.0477 |
| B: canonical labels | 0.0138 | 0.0372 | 0.0214 | 0.0733 |
| C2: raw labels + residual training | 0.0126 | **0.0343** | **0.0136** | 0.0440 |

Run B is shown at 14,000 steps, where it was interrupted.

- **Model size and training length account for almost all of the gain.**
- **Canonical labels hurt, especially when transferring to d = 15.** Errors were reduced to a fixed representative by a sequential sweep over all stabilizers. That makes a qubit's label depend on distant parts of the lattice and on the lattice size, which a local CNN cannot reproduce. A strictly local canonicalization rule may behave differently.
- **Residual training does not fix multi-pass decoding.** 30% of each batch was the leftover after 1–2 passes of the current model. One pass is as good as with A, within noise, but 5 passes remain worse than 1, and much worse at d = 15.
- **One pass is the best operating point for every variant.** Model A is used for the results above.

## Roadmap

- [x] CNN diagnostics: single-error tests, degenerate patterns, calibration, capacity and training-length sweeps
- [x] Canonical (degeneracy-reduced) training labels (global rule; did not help)
- [x] Training on residual syndromes for multi-pass decoding (did not fix multi-pass)
- [ ] CNN probabilities as per-sample MWPM edge weights (soft information, aimed at the threshold rather than the prefactor)
- [ ] Local canonicalization rule
- [ ] Circuit-level noise with [Stim](https://github.com/quantumlib/Stim) and a 3D (space-time) CNN

## Repository layout

```
cnn_surface_code_decoder.ipynb   code construction, noise, MWPM baseline, CNN, training, evaluation, diagnostics
images/                          figures used in this README
```

## Usage

Open `cnn_surface_code_decoder.ipynb` in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/azadprajapat/cnn-surface-code-decoder/blob/main/cnn_surface_code_decoder.ipynb)

Select a GPU runtime and run the cells in order. Dependencies: `numpy`, `torch`, `pymatching`, `matplotlib` (PyMatching is installed in the first cell). Checkpoints and logs are written to Google Drive (`MyDrive/cnn_decoder`). Each ablation run takes about 10 minutes on a T4, or about 27 minutes for the canonical-label run.

## References

- S. Gicev, L. C. L. Hollenberg, M. Usman, *A scalable and fast artificial neural network syndrome decoder for surface codes*, Quantum 7, 1058 (2023). [arXiv:2110.05854](https://arxiv.org/abs/2110.05854)
- O. Higgott, C. Gidney, *Sparse Blossom: correcting a million errors per core second with minimum-weight matching* (2023). [arXiv:2303.15933](https://arxiv.org/abs/2303.15933)
- K. Meinerz, C.-Y. Park, S. Trebst, *Scalable neural decoder for topological surface codes*, PRL 128, 080505 (2022). [arXiv:2101.07285](https://arxiv.org/abs/2101.07285)
- J. R. Wootton, D. Loss, *High threshold error correction for the surface code*, PRL 109, 160503 (2012). [arXiv:1202.4316](https://arxiv.org/abs/1202.4316)
