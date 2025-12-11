# A Lagrangian Field-Theoretic Interpretation of Discounted MDPs

**Author:** Yoonseok Ra (Seoul National University)  
**Date:** December 16, 2025  

## 📖 Overview

This repository contains the experimental code for the Final Project Paper of Stochastic Processes and Reinforcement Learning **"A Lagrangian Field-Theoretic Interpretation of Discounted Markov Decision Processes"**.

The paper establishes a theoretical correspondence between the **Dual Linear Programming (LP)** formulation of discounted MDPs and **Classical Lagrangian Field Theory**. Specifically, it demonstrates that the discount factor $\gamma$ in Reinforcement Learning acts as a physical **mass dissipation rate** $\kappa$ in a fluid dynamics context.

This code reproduces **Figure 1** of the paper, empirically validating the equivalence between:
1.  **Discrete MDP:** The discounted state-action occupancy measure $d^\pi(s)$.
2.  **Continuous Field Theory:** The stationary solution of a dissipative continuity equation.

---

## 📊 Experimental Results

The script generates a comparison between the discrete and continuous formulations in a grid-world navigation task with obstacles.

![Comparison Result](fig_mdp_field_comparison.png)

> **Figure 1:** Comparison between the discrete and continuous formulations.  
> **(a)** Discrete discounted occupancy $d^\pi(s)$ computed via the Dual LP (Fixed-point iteration).  
> **(b)** Continuous density $\rho(\mathbf{x})$ obtained by solving the dissipative continuity equation $\partial_t \rho + \nabla \cdot (\rho u_\pi) = -\kappa \rho$.  
>
> The white streamlines in (b) represent the policy-induced velocity field $u_\pi(\mathbf{x})$. The results confirm that the discount factor induces an intrinsic mass decay mechanism, consistent with dissipative fluid dynamics.

---

## ⚙️ Requirements

The code is written in **Python 3** and requires the following scientific computing libraries:

* `numpy`
* `matplotlib`

You can install the dependencies using pip:

```bash
pip install numpy matplotlib
