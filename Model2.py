import numpy as np
from scipy.linalg import solve_banded
import matplotlib.pyplot as plt

# ---------------- PARAMETERS ----------------
N = 150  # grid points
z_top_km = 500.0  # top altitude [km]
z = np.linspace(0.0, z_top_km * 1e3, N)  # ascending altitude [m]
dz = z[1] - z[0]

dt = 100.0  # time step [s]
nt = 500  # number of time steps
alpha = dt * 0.5  # Crank-Nicolson factor (dt/2)

# ---------------- PHYSICS: K(z) ----------------
# Example: K increases slowly with altitude
K0 = 1e5  # base diffusion [m^2/s]
K = K0 * (1.0 + 0.0005 * z / 1e3)  # sample altitude-dependent K

# ---------------- INITIAL CONDITION & SOURCE ----------------
C = np.exp(-z / 50e3)  # initial concentration profile
# Optional point source (uncomment and tune)
# S = np.zeros_like(C)
# src_idx = np.argmin(np.abs(z - 10.0))  # 10 m
# S[src_idx] = 1e-6  # conc per second

# ---------------- BUILD A_banded = (I - alpha * discrete diffusion) ----------------
# A is tridiagonal. SciPy banded layout (l=1,u=1) -> shape (3, N)
A_banded = np.zeros((3, N))

# Fill interior columns (i = 1 ... N-2 corresponds to unknowns C[i])
for i in range(1, N - 1):
    Kp = 0.5 * (K[i] + K[i + 1])  # K at i+1/2 (right edge)
    Km = 0.5 * (K[i] + K[i - 1])  # K at i-1/2 (left edge)

    upper = -alpha * Kp / dz**2  # coefficient multiplying C[i+1] (at column i)
    main = 1.0 + alpha * (Kp + Km) / dz**2
    lower = -alpha * Km / dz**2  # coefficient multiplying C[i-1] (stored at col i-1)

    A_banded[0, i] = upper  # upper diag stored at row 0, column i (first col unused)
    A_banded[1, i] = main  # main diag stored at row 1
    A_banded[2, i - 1] = lower  # lower diag placed one column left

# Neumann (no flux) at bottom (i=0): use mirrored point -> factor 2
K0_edge = 0.5 * (K[0] + K[1])
A_banded[1, 0] = 1.0 + 2.0 * alpha * K0_edge / dz**2  # main diag at i=0
A_banded[0, 1] = -2.0 * alpha * K0_edge / dz**2  # upper at col 1 handles i=0 equation

# Neumann at top (i=N-1)
K_top_edge = 0.5 * (K[-1] + K[-2])
A_banded[1, -1] = 1.0 + 2.0 * alpha * K_top_edge / dz**2
A_banded[2, -2] = -2.0 * alpha * K_top_edge / dz**2

# Sanity check: no NaNs/Infs in A_banded
if not np.all(np.isfinite(A_banded)):
    raise RuntimeError("A_banded contains NaN/Inf. Check dz and K(z).")


# ---------------- Helper: compute rhs directly (no L) ----------------
def build_rhs(C_local):
    """Compute rhs = C^n + alpha * L(C^n) in component form (Crank-Nicolson explicit half)."""
    rhs = np.zeros_like(C_local)

    # interior nodes
    for i in range(1, N - 1):
        Kp = 0.5 * (K[i] + K[i + 1])
        Km = 0.5 * (K[i] + K[i - 1])
        flux_term = (
            Kp * (C_local[i + 1] - C_local[i]) - Km * (C_local[i] - C_local[i - 1])
        ) / dz**2
        rhs[i] = C_local[i] + alpha * flux_term

    # Neumann boundaries (mirror -> combined coefficient 2*K_edge)
    rhs[0] = C_local[0] + 2.0 * alpha * K0_edge * (C_local[1] - C_local[0]) / dz**2
    rhs[-1] = (
        C_local[-1] + 2.0 * alpha * K_top_edge * (C_local[-2] - C_local[-1]) / dz**2
    )

    # If you had a source S (conc/s), add dt * S here as trapezoidal/exact as needed:
    # rhs += dt * S

    return rhs


# ---------------- TIME-STEPPING ----------------
mass0 = np.sum(C) * dz
print(f"Initial total column mass = {mass0:.6e} (conc * m)")

for n in range(nt):
    rhs = build_rhs(C)

    # debug guard
    if not np.all(np.isfinite(rhs)):
        print("Non-finite rhs at step", n)
        raise RuntimeError("Detected NaN/Inf in rhs. Inspect K(z), dt, dz, and C.")

    # solve banded system A * C_new = rhs
    # solve_banded accepts 1D rhs; returns 1D solution
    C = solve_banded((1, 1), A_banded, rhs)

    # avoid tiny negative roundoff
    C[C < 0] = 0.0

# ---------------- DIAGNOSTICS & PLOTTING ----------------
# mass_final = np.sum(C) * dz
# print(f"Final total column mass   = {mass_final:.6e} (conc * m)")
# print(f"Mass change (final - init)= {mass_final - mass0:.6e} (conc * m)")

plt.figure(figsize=(6, 5))
plt.plot(C, z / 1e3, label=f"t = {dt*nt/3600.0:.2f} h")
plt.gca().invert_yaxis()
plt.xlabel("Concentration")
plt.ylabel("Altitude [km]")
plt.title("1D vertical diffusion (Crank-Nicolson Scheme)")
plt.grid(True)
plt.legend()
plt.gca().invert_yaxis()
plt.show()
