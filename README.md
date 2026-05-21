Variational Neural Quantum Systems
This project is about Learning Quantum Systems Using Neural Networks (Neural Quantum States) 
# Diagnosing Excited-State Failures in Neural Variational Wavefunctions

**Insights from the Quantum Harmonic Oscillator**

Jassmaira Singh, Pradeep Kumar Sharma, Abhishek Negi — supervised by Dr. Sanjay Pant
Graphic Era (Deemed to be University) / Graphic Era Hill University, Dehradun

---

## What this repository is

This repository contains the Python implementation for the paper *Diagnosing Excited-State Failures in Neural Variational Wavefunctions: Insights from the Quantum Harmonic Oscillator*, presented at ICHM 2026 (March 2026), with a journal manuscript in preparation.

The code trains small neural networks to approximate quantum wavefunctions of the harmonic oscillator using the variational principle, and systematically tests what happens when physical constraints are added one at a time. The goal is not high-accuracy quantum chemistry. The goal is to understand *why* neural variational methods fail on excited states, and *which* constraints are necessary to fix them.

---

## The core question

Neural networks are flexible function approximators. So why do they struggle to learn excited quantum states, even when they are expressive enough to represent them in principle?

This project shows that the answer is not about network capacity. It is about missing physical structure in the training objective. Specifically:

- Without any constraints, the network collapses toward the ground state every time, even when you initialize it near an excited state.
- Adding parity symmetry helps, but does not stop the collapse.
- Adding a nodal constraint (forcing the wavefunction to have a zero crossing) helps more, but residual overlap with the ground state persists.
- Only when you explicitly penalize overlap with lower-energy states (orthogonality constraint) does the network reliably learn the excited state.

This hierarchy of constraints is the central result of the paper.

---

## Who this is for

The code is written to be readable alongside the paper. If you have a basic familiarity with Python and some background in quantum mechanics at the undergraduate level, you should be able to follow what each section does and why. You do not need a background in machine learning or deep learning.

If you are completely new to the variational principle in quantum mechanics, the short version is: instead of solving the Schrodinger equation directly, you parameterize a trial wavefunction, compute its energy expectation value, and minimize that energy by adjusting the parameters. The lowest energy you can reach within your function class is your best approximation to the true ground state.

---

## Repository structure

```
.
README.md                  this file
nqs_ho_diagnostics.py      main script: training, sweeps, all plots
requirements.txt           Python dependencies
plots/
  plot1_final_energy.png   final variational energy vs neuron count
  plot2_convergence.png    energy convergence curves during training
  plot3_overlap.png        wavefunction overlap with exact eigenstates
  plot4_wavefunctions.png  learned vs exact wavefunction shapes
  plot5_heatmap.png        energy error heatmap across modes and neuron counts
```

---

## What the code does

The script runs in two phases.

**Phase 1** trains a ground-state reference model for each network size. These are needed later for the orthogonality constraint, which explicitly penalizes overlap with the ground state.

**Phase 2** runs the excited-state sweep across four constraint modes and five neuron counts (4, 8, 16, 32, 64 neurons per hidden layer):

| Mode | What it enforces |
|---|---|
| `unconstrained` | Nothing. Minimize energy directly. |
| `parity` | Antisymmetry under x to minus x, enforced by construction. |
| `nodal` | A zero crossing at the origin, enforced by multiplying the network output by x. |
| `orthogonality` | A penalty term that suppresses overlap with the ground state. |

After training, the script produces five diagnostic plots and a summary table printed to the terminal.

---

## The neural network architecture

Each model is a shallow feedforward network with two hidden layers, tanh activations, and a scalar output representing the wavefunction value at a given point x. The network takes a single real number as input and returns a single real number.

The energy expectation value is computed by numerical integration over a grid from minus 6 to 6 with 2000 points, using automatic differentiation (TensorFlow GradientTape) to obtain the kinetic energy term. No stochastic sampling is used. This is a deliberate choice that keeps the training deterministic and reproducible, at the cost of not capturing certain noise effects present in full variational Monte Carlo.

---

## How to run

**Install dependencies**

```bash
pip install tensorflow numpy matplotlib
```
The full list of dependencies is:
tensorflow>=2.10.0
numpy>=1.23.0
matplotlib>=3.6.0
All three are standard scientific Python packages. TensorFlow is used for the neural network and automatic differentiation. NumPy handles the numerical grid and integration. Matplotlib produces all five diagnostic plots. No other packages are required.

**Run the full sweep**

```bash
python nqs_ho_diagnostics.py
```

Training will take a few minutes depending on your machine. Progress is printed every 500 steps. Plots are saved to the working directory and also displayed interactively.

**Expected output at the end**

A summary table showing final energy, energy error, wavefunction overlap with the exact excited state, parameter count, and training time for each (mode, neuron count) combination.

---

## Key results in brief

Across all network sizes, the unconstrained mode fails to learn the excited state. The energy collapses to near 0.5 (the ground state energy) regardless of initialization.

Parity constraints improve things but are not enough on their own. The orthogonality-constrained mode is the only one that reliably converges to the correct excited-state energy of 1.5, with high overlap with the exact wavefunction and a stable node at the origin.

The fact that this holds across neuron counts from 4 to 64 supports the paper's central claim: the failure is not about expressivity. A 64-neuron network fails in exactly the same way as a 4-neuron network when constraints are absent.

---

## Reproducing the paper figures

The five plots generated by the script correspond directly to the figures and table discussed in the paper. Plot 1 and Plot 5 correspond to the energy analysis in Section 7.1. Plots 3 and 4 correspond to the wavefunction fidelity discussion in Section 7.2. The summary table corresponds to Table 1 in the paper, now with exact numerical values rather than qualitative descriptors.

---

## Constraints in detail

**Parity constraint**

For the first excited state of the harmonic oscillator, the exact wavefunction is odd under spatial inversion. The parity-constrained model enforces this by construction:

```
psi(x) = 0.5 * (model(x) - model(-x))
```

This guarantees odd parity regardless of the network weights. It does not, however, guarantee anything about nodal position or orthogonality.

**Nodal constraint**

The first excited state has exactly one node at the origin. Multiplying the raw network output by x forces a zero crossing there:

```
psi(x) = x * model(x)
```

This stabilizes the sign structure but does not prevent the wavefunction from having finite overlap with the ground state.

**Orthogonality constraint**

A penalty term is added to the variational energy:

```
Loss = E_variational + lambda * (overlap with ground state)^2
```

where overlap is computed as the inner product between the current wavefunction and the trained ground-state reference model. The penalty parameter lambda is set to 50.0. Values in the range 10 to 100 produce qualitatively identical results. Below about 5, the constraint becomes too weak to prevent collapse. Above 200, it can interfere with energy minimization.

---

## Connection to the broader NQS literature

The failure modes studied here are not unique to the harmonic oscillator. Variational collapse, loss of nodal structure, and orthogonality violations are expected to become more severe in higher-dimensional and many-body systems, where nodal manifolds are complex and harder to encode. The harmonic oscillator is used precisely because it is exactly solvable, which means deviations introduced by the neural approximation can be measured without ambiguity.

The connection to the neural quantum states literature is discussed in the paper, including comparisons with Ceperley and Bernu (1988) on excited-state VMC, Pfau et al. (2024) on neural network excited states in molecular systems, and recent work on classical shadows and quantum state certification.

---

## Citation

If you use this code or build on this work, please cite:

```
Pant, S., Sharma, P. K., Singh, J., Negi, A.
Diagnosing Excited-State Failures in Neural Variational Wavefunctions:
Insights from the Quantum Harmonic Oscillator.
Presented at ICHM 2026, March 2026. Manuscript in preparation.
```

---

## Contact

Jassmaira Singh: jassmairasingh@gmail.com
GitHub: https://github.com/jazz-dev/Neural-Quantum-States-Reversible-Computing
