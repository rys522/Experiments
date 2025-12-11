"""
Experimental Illustration for the Final Project Paper of Stochastic Processes and Reinforcement Learning:
"A Lagrangian Field-Theoretic Interpretation of Discounted Markov Decision Processes"

Author: Yoonseok Ra (Seoul National University)
Date: December 16, 2025
Description:
    This script reproduces Figure 1 of the paper, demonstrating the correspondence 
    between the discrete discounted occupancy measure (Dual LP) and the continuous 
    dissipative probability density (Field Theory).

    - Panel (a): Solves the discrete MDP occupancy using fixed-point iteration.
    - Panel (b): Solves the continuous continuity equation with a sink term using Finite Difference Method (FDM).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.axes_grid1 import make_axes_locatable

# ------------------------------------------------
# Plotting Configuration (Publication Quality)
# ------------------------------------------------
plt.rcParams.update({
    'font.size': 14,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],  # Matches standard academic formatting
    'mathtext.fontset': 'stix',         # LaTeX-like math rendering
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'axes.linewidth': 1.0,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05
})

# ------------------------------------------------
# 1. Environment & Hyperparameters
# ------------------------------------------------
GRID_SIZE = 60
GAMMA = 0.99
KAPPA = -np.log(GAMMA)  # Dissipation rate derived from discount factor
DT = 0.05 

n_states = GRID_SIZE * GRID_SIZE
n_actions = 4
actions = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # Up, Right, Down, Left

def to_idx(y, x): return y * GRID_SIZE + x
def to_coord(idx): return (idx // GRID_SIZE, idx % GRID_SIZE)

START_POS = (15, 15)
GOAL_POS  = (45, 45)

# Define Obstacles (Wall)
WALL_SET = set()
wall_y_center = 30
for w_x in range(15, 45):
    WALL_SET.add((wall_y_center, w_x))

# ------------------------------------------------
# 2. Discrete MDP Solver (Value Iteration)
# ------------------------------------------------
R = np.zeros(n_states)
P = np.zeros((n_states, n_actions), dtype=int)

# Build Transition Matrix P and Reward R
for y in range(GRID_SIZE):
    for x in range(GRID_SIZE):
        s = to_idx(y, x)
        if (y, x) == GOAL_POS: R[s] = 10.0
        for a_idx, (dy, dx) in enumerate(actions):
            ny, nx = y + dy, x + dx
            # Boundary and obstacle checks
            if not (0 <= ny < GRID_SIZE and 0 <= nx < GRID_SIZE) or (ny, nx) in WALL_SET:
                ny, nx = y, x
            P[s, a_idx] = to_idx(ny, nx)

# Solve for Value Function V(s)
V = np.zeros(n_states)
for _ in range(3000):
    Q = np.zeros((n_states, n_actions))
    for a in range(n_actions):
        next_states = P[:, a]
        Q[:, a] = R[next_states] + GAMMA * V[next_states]
    V_new = np.max(Q, axis=1)
    if np.max(np.abs(V - V_new)) < 1e-5: break
    V = V_new

# ------------------------------------------------
# 3. Policy Extraction & Vector Field Construction
# ------------------------------------------------
temperature = 0.2
policy = np.zeros((n_states, n_actions))
u_field_y = np.zeros((GRID_SIZE, GRID_SIZE))
u_field_x = np.zeros((GRID_SIZE, GRID_SIZE))

for s in range(n_states):
    y, x = to_coord(s)
    # Compute Softmax Policy (Boltzmann)
    qs = np.array([R[P[s, a]] + GAMMA * V[P[s, a]] for a in range(n_actions)])
    qs = qs - np.max(qs) # Stability
    exps = np.exp(qs / temperature)
    probs = exps / np.sum(exps)
    policy[s] = probs
    
    # Map Policy to Continuous Vector Field u(x)
    if (y, x) == GOAL_POS or (y, x) in WALL_SET:
        u_field_y[y, x] = 0; u_field_x[y, x] = 0
    else:
        u_field_y[y, x] = sum(probs[a] * actions[a][0] for a in range(n_actions))
        u_field_x[y, x] = sum(probs[a] * actions[a][1] for a in range(n_actions))

# ------------------------------------------------
# 4. Simulation: Discrete vs. Continuous
# ------------------------------------------------
source_mask = np.zeros((GRID_SIZE, GRID_SIZE)); source_mask[START_POS] = 1.0
wall_mask = np.zeros((GRID_SIZE, GRID_SIZE))
for (wy, wx) in WALL_SET: wall_mask[wy, wx] = 1

mdp_d = np.zeros(n_states)
field_rho = np.zeros((GRID_SIZE, GRID_SIZE))

# (A) Discrete: Solve Dual LP Flow Constraint via Iteration
def step_real_mdp(d_curr):
    d_next = np.zeros(n_states)
    start_idx = to_idx(*START_POS)
    d_next[start_idx] += (1 - GAMMA) # Inflow at start
    nonzero = np.where(d_curr > 1e-12)[0]
    for s in nonzero:
        val = d_curr[s]
        for a in range(n_actions):
            d_next[P[s, a]] += GAMMA * policy[s, a] * val
    return d_next

# (B) Continuous: Solve Dissipative Continuity Equation via FDM
def step_field_theory(rho):
    # Boundary conditions (Repeating/Neumann for simplicity in this grid)
    rho_E = np.roll(rho, -1, axis=1); rho_E[:, -1] = rho[:, -1]
    rho_W = np.roll(rho,  1, axis=1); rho_W[:, 0] = rho[:, 0]
    rho_S = np.roll(rho, -1, axis=0); rho_S[-1, :] = rho[-1, :]
    rho_N = np.roll(rho,  1, axis=0); rho_N[0, :] = rho[0, :]
    
    # Compute Flux (Upwind Scheme)
    F_x = np.zeros((GRID_SIZE, GRID_SIZE + 1))
    F_y = np.zeros((GRID_SIZE + 1, GRID_SIZE))
    
    u_face_x = 0.5 * (u_field_x[:, :-1] + u_field_x[:, 1:])
    rho_face_x = np.where(u_face_x > 0, rho[:, :-1], rho[:, 1:])
    F_x[:, 1:-1] = rho_face_x * u_face_x
    
    u_face_y = 0.5 * (u_field_y[:-1, :] + u_field_y[1:, :])
    rho_face_y = np.where(u_face_y > 0, rho[:-1, :], rho[1:, :])
    F_y[1:-1, :] = rho_face_y * u_face_y
    
    div_flux = (F_x[:, 1:] - F_x[:, :-1]) + (F_y[1:, :] - F_y[:-1, :])
    
    # Update with Dissipation (-kappa * rho) and Source
    nu = 0.05 # Artificial viscosity for numerical stability
    laplacian = (rho_N + rho_S + rho_E + rho_W - 4*rho)
    d_rho = -div_flux + nu * laplacian - (KAPPA * rho) + (KAPPA * source_mask)
    
    rho_next = rho + d_rho * DT
    rho_next = np.maximum(rho_next, 0.0)
    rho_next[wall_mask == 1] = 0
    return rho_next

print("Generating Data for Plotting...")
for i in range(4000):
    mdp_d = step_real_mdp(mdp_d)
    field_rho = step_field_theory(field_rho)

mdp_grid = mdp_d.reshape((GRID_SIZE, GRID_SIZE))

# ------------------------------------------------
# 5. Visualization (Figure 1 in Paper)
# ------------------------------------------------
mask_valid = (wall_mask == 0)
mdp_vec = mdp_grid[mask_valid].ravel()
rho_vec = field_rho[mask_valid].ravel()
# Normalize scale for visual comparison
alpha_star = np.sum(mdp_vec * rho_vec) / (np.sum(mdp_vec**2) + 1e-12)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
(ax1, ax2) = axes
cmap = plt.cm.inferno
vmax = max(np.percentile(mdp_grid, 99) * alpha_star, np.percentile(field_rho, 99))

# --- Panel (a): Discrete MDP ---
im1 = ax1.imshow(mdp_grid * alpha_star, cmap=cmap, origin='upper', vmin=0, vmax=vmax)
ax1.set_title(r"(a) Discrete MDP Occupancy $d^\pi(s)$", fontsize=18, pad=10)
ax1.set_xticks([]) 
ax1.set_yticks([])

# --- Panel (b): Continuous Field ---
im2 = ax2.imshow(field_rho, cmap=cmap, origin='upper', vmin=0, vmax=vmax)
ax2.set_title(r"(b) Continuous Field Density $\rho(\mathbf{x})$", fontsize=18, pad=10)
ax2.set_xticks([])
ax2.set_yticks([])

# Streamlines: Visualizing the velocity field u_pi
Y, X = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE]
skip = 2
ax2.streamplot(X[::skip, ::skip], Y[::skip, ::skip], 
               u_field_x[::skip, ::skip], u_field_y[::skip, ::skip], 
               color='white', linewidth=0.5, density=0.9, arrowsize=0.7)

# Draw Environment (Walls, Start, Goal)
for ax in axes:
    for (wy, wx) in WALL_SET:
        ax.add_patch(patches.Rectangle((wx - 0.5, wy - 0.5), 1, 1, color='#404040'))
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.scatter(START_POS[1], START_POS[0], c='lime', s=80, edgecolors='black', linewidth=1.2, zorder=10)
    ax.scatter(GOAL_POS[1], GOAL_POS[0], c='cyan', marker='*', s=180, edgecolors='black', linewidth=1.0, zorder=10)

# Colorbars
divider1 = make_axes_locatable(ax1)
cax1 = divider1.append_axes("right", size="5%", pad=0.1)
cb1 = fig.colorbar(im1, cax=cax1)
cb1.outline.set_linewidth(1.0)
cb1.ax.tick_params(labelsize=11)

divider2 = make_axes_locatable(ax2)
cax2 = divider2.append_axes("right", size="5%", pad=0.1)
cb2 = fig.colorbar(im2, cax=cax2)
cb2.set_label('Density', rotation=270, labelpad=15, fontsize=14)
cb2.outline.set_linewidth(1.0)
cb2.ax.tick_params(labelsize=11)

plt.tight_layout()

# Save Figures
plt.savefig("fig_mdp_field_comparison.pdf", format='pdf', dpi=300, bbox_inches='tight')
plt.savefig("fig_mdp_field_comparison.png", format='png', dpi=300, bbox_inches='tight')

print("Files saved: 'fig_mdp_field_comparison.pdf' and 'fig_mdp_field_comparison.png'")
plt.show()