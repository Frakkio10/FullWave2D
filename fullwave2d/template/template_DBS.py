#%%
from fullwave2d.core.wrapper import fw2d_wrapper, InputData, OutputData
from fullwave2d import definitions
import time
from mpi4py import MPI
from numpy import pi
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.constants import c as C

#%%
# ----------------------------------------------------------------
# Parallelization setup
# ----------------------------------------------------------------
root = 0
comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()
is_root = rank == root
save_diag = True if is_root else False

#%%
# ----------------------------------------------------------------
# Simulation parameters
# ----------------------------------------------------------------
mode           = 'O'           # O-mode polarization
f0             = 60e9          # probing frequency (Hz)
nx, ny, dx     = 1024, 1024, 2e-4  # grid size and resolution (m)
angle          = 15            # DBS: tilt angle (deg) selects k_theta via Bragg condition
nt             = 3000          # number of time steps
waist          = 150 * dx      # Gaussian beam waist (m)
yante          = int(ny/2 - 250) * dx  # beam center offset from grid center (m)

# ----------------------------------------------------------------
# Informative simulation name
# ----------------------------------------------------------------
subdir = 'DBS_test'
name = (
    f'DBS'
    f'_{mode}mode'
    f'_f{int(f0*1e-9)}GHz'
    f'_angle{angle}deg'
    f'_waist{int(waist/dx)}cells'
    f'_nt{nt}'
    f'_noturb'
)

# ----------------------------------------------------------------
# Density profile (smooth linear profile, no turbulence)
# ----------------------------------------------------------------
ne_lin = np.zeros((nx, ny))
x = np.linspace(0, nx * dx, nx)
for i in range(ny):
    ne_lin[:, i] = -50 * (x - x.max()) * 1.6e19 + 3e17

if size == 1:
    plt.figure()
    plt.pcolormesh(ne_lin.T, cmap='terrain')
    plt.colorbar()
    plt.title('density profile')
    plt.show()

#%%
# ----------------------------------------------------------------
# Build InputData
# DBS uses Gaussian beam, single scalar output (ampl_ant, fase_ant)
# n_recv = 0 disables PCR output entirely
# ----------------------------------------------------------------
inp = InputData(
    name         = name,
    subdir       = subdir,
    f0           = f0,
    nt           = nt,
    nx           = nx,
    ny           = ny,
    dx           = dx,
    ne           = None,       # set later before fw2d_wrapper
    angle        = angle,
    yante        = yante,
    waist        = waist,
    save_diag    = save_diag,
    mode         = mode,
    antenna_type = 'gaussian', # Gaussian beam for DBS
    n_recv       = 0,          # 0 = DBS mode, no PCR output
)

#%%
# ----------------------------------------------------------------
# Run simulation
# ----------------------------------------------------------------
if not size == 1:
    pass  # MPI to be added later
else:
    t0 = time.time()
    inp.ne = ne_lin.T.astype(np.double)
    ampl, phase = fw2d_wrapper(inp)
    print(f'ampl: {ampl:.4f}, phase: {phase:.4f} rad')
    print('time (s) : ', time.time() - t0)

#%%
# ----------------------------------------------------------------
# Load and plot results
# ----------------------------------------------------------------
if size == 1:
    inp  = InputData.load_pickle(name, subdir=subdir)
    outp = OutputData(inp.name, subdir=inp.subdir)

    # --- E field snapshot ---
    fig, ax = plt.subplots(figsize=(5, 5))
    Ez = outp.ez[int(inp.TFSF/2) : inp.ny + int(inp.TFSF/2),
                 int(inp.TFSF/2) : inp.nx + int(inp.TFSF/2)]
    ax.pcolormesh(np.flip(Ez, axis=1), cmap='jet')

    x_ant      = inp.nx - inp.xante
    rect_width = 6

    # transmitter rectangle (white): height = waist in grid points
    tx_y      = int(inp.yante / inp.dx) + ny//2
    tx_height = int(inp.waist / inp.dx)
    ax.add_patch(Rectangle(
        (x_ant - rect_width/2, tx_y - tx_height//2),
        width=rect_width, height=tx_height,
        linewidth=1.5, edgecolor='white', facecolor='white', alpha=0.5, zorder=5))
    ax.text(x_ant + rect_width, tx_y, 'TX/RX', color='white', fontsize=7, va='center')

    ax.set_xlabel('x (cells)')
    ax.set_ylabel('y (cells)')
    ax.set_title(name)
    plt.tight_layout()
    plt.show()

    # --- received signal time trace ---
    fig, axes = plt.subplots(2, 1, figsize=(6, 4), sharex=True)
    axes[0].plot(outp.ampl)
    axes[0].set_ylabel('amplitude')
    axes[1].plot(outp.phase)
    axes[1].set_ylabel('phase (rad)')
    axes[1].set_xlabel('timestep')
    plt.suptitle('DBS received signal')
    plt.tight_layout()
    plt.show()

    print(f'Final amplitude: {outp.ampl[-1]:.4f}')
    print(f'Final phase:     {outp.phase[-1]:.4f} rad')
# %%
