# %%
import matplotlib.pyplot as plt
from scipy import interpolate
import numpy as np

np.set_printoptions(threshold=np.inf)


# %%
# ------------ Defining Vertical Grid -----------
z_min = 0
z_max = 500
N = 150

z = np.linspace(z_min, z_max, N)

# stretch = np.logspace(0, 1, n_layers, base=10)  # from 1 to 10
# stretch = (stretch - stretch.min()) / (stretch.max() - stretch.min())
# z = z_min + (z_max - z_min) * stretch  # altitude levels [km]

dz = z[1] - z[0]  # change in height

# for i in range(len(z)-1):
#     diff = z[i+1] - z[i]
#     dz.append(float(diff))

# ------------ Solving the Equations ----------
dt = 100  # [s]
nt = 500  # number of time steps

K0 = 1e5
K_z = K0 * (z / 1e3)
C = np.exp(-z / 50e3)
alpha = dt / 2.0

A_banded = np.zeros((3, N))
rhs = np.zeros(N)


for i in range(1, N - 1):
    Kp = 0.5 * (K_z[i + 1] + K_z[i])
    Km = 0.5 * (K_z[i] + K_z[i - 1])
    rhs = C[i] + alpha * (Kp * (C[i + 1] - C[i]) - Km * (C[i] - C[i - 1])) / (dz) ** 2
