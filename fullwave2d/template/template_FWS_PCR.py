#%%
from fullwave2d.main.mpi_maxwell import scatterv_maxwell_from_h5
from fullwave2d.core.wrapper import fw2d_wrapper, InputData, OutputData
import time
from mpi4py import MPI
from numpy import pi
import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import c as C
import h5py as h5
from config.definitions import HD5_DIR
from pathlib import Path

#%%
# ----------------------------------------------------------------
# Parallelization setup
# ----------------------------------------------------------------
simulations_per_CPU = 4
root = 0
comm = MPI.COMM_WORLD
size = comm.Get_size()
rank = comm.Get_rank()
is_root = rank == root
save_diag = True if is_root else False

#%%
# ----------------------------------------------------------------
# Read turbulence file
# ----------------------------------------------------------------
# filename = HD5_DIR.joinpath('kolmogorov_advection.h5')
filename = '/home/FO278650/Bureau/FullWave2D_FO/data/maps/mixed/mixed_advection_3.h5'
with h5.File(filename, "r") as f:
    Nt, Ny, Nx = f["fields/n"].shape
    n_0xky     = f['fields/n'][0,:].astype(np.complex128)
    x, y       = f['grid/x'][()], f['grid/y'][()]
    dx         = f.attrs['dx']
    beta       = f['spectrum/beta'][()]
    U0         = f.attrs['U0']

#%%
# ----------------------------------------------------------------
# Simulation parameters
# ----------------------------------------------------------------
mode           = 'O'
f0, nx, ny, dx = 60e9, x.size, y.size, dx
angle          = 0              # PCR: normal incidence
nt             = int(500)
yante          = int(ny / 2) * dx

# ----------------------------------------------------------------
# PCR receiver array parameters
# ----------------------------------------------------------------
n_recv          = 5
delta_y         = 10 * dx      # spacing between receivers
recv_width      = 2            # half-width in grid points
antenna_height  = 20 * dx      # physical height of each receiver

horn_width      = (n_recv - 1) * delta_y * 1.5   # covers full array with margin
horn_length     = 0.5          # m

# ----------------------------------------------------------------
# Simulation name
# ----------------------------------------------------------------
subdir = 'FWS_PCR'
name   = (
    f'PCR_advection'
    f'_f{int(f0*1e-9)}GHz'
    f'_nrecv{n_recv}'
    f'_dy{int(delta_y/dx)}cells'
    f'_hw{int(horn_width/dx)}cells'
    f'_nt{nt}'
)

#%%
# ----------------------------------------------------------------
# Background density profile
# ----------------------------------------------------------------
ne_lin = np.zeros((nx, ny))
for i in range(ny):
    ne_lin[:, i] = -10 * (x - x.max()) * 1.2e19 + 3e19

#%%
# ----------------------------------------------------------------
# Build InputData
# ----------------------------------------------------------------
inp = InputData(
    name         = name,
    subdir       = subdir,
    f0           = f0,
    nt           = nt,
    nx           = nx,
    ny           = ny,
    dx           = dx,
    ne           = None,
    angle        = angle,
    yante        = yante,
    save_diag    = save_diag,
    mode         = mode,
    antenna_type = 'gaussian',   # or 'horn'
    waist        = horn_width,   # for gaussian, waist = horn_width
    n_recv       = n_recv,
    yrecv        = np.zeros(n_recv, dtype=np.int32),  # placeholder
    recv_width   = recv_width,
)

# ----------------------------------------------------------------
# Correct yrecv to C grid coordinates
# ----------------------------------------------------------------
y_center_grid = ny//2 + inp.TFSF
yrecv = np.round(
    np.arange(n_recv) * (delta_y/dx)
    + y_center_grid - (n_recv//2) * (delta_y/dx)
).astype(np.int32)
inp.yrecv = yrecv

if is_root:
    print(f'yrecv: {yrecv}')
    print(f'y_center_grid: {y_center_grid}')
    print(f'lambda0/dx: {C/f0/dx:.1f}')
    print(f'no overlap: {int(delta_y/dx)} > {2*recv_width}: {int(delta_y/dx) > 2*recv_width}')

#%%
# ----------------------------------------------------------------
# Run simulation
# ----------------------------------------------------------------
if not size == 1:
    t0 = time.time()
    outp_gathered = scatterv_maxwell_from_h5(
        inp, ne_lin, filename,
        t_start=0, t_end=None,
        root=0,
        fluct_lvl=0.02,
        simulations_per_CPU=simulations_per_CPU
    )
    if rank == root:
        print(f'outp_gathered shape: {outp_gathered.shape}')
        # columns: [amp_dbs, phase_dbs, ampl_r0, phase_r0, ..., ampl_r4, phase_r4]
        np.save(inp.get_outp_dir() / 'ampl_phase_pcr.npy', outp_gathered)
        print('time (s): ', time.time() - t0)

else:
    # single process test
    t0 = time.time()
    delta_ne = np.fft.irfft(n_0xky, axis=1)
    ne_tot   = ne_lin * (1 + 0.02 * delta_ne)
    inp.ne   = ne_tot.T.astype(np.double)
    fw2d_wrapper(inp)
    print('time (s): ', time.time() - t0)

#%%
# ----------------------------------------------------------------
# Load and plot results (single process only)
# ----------------------------------------------------------------
if size == 1:
    inp  = InputData.load_pickle(name, subdir=subdir)
    outp = OutputData(inp.name, subdir=inp.subdir)

    # --- E field ---
    fig, ax = plt.subplots(figsize=(5, 5))
    Ez = outp.ez[int(inp.TFSF/2) : inp.ny + int(inp.TFSF/2),
                 int(inp.TFSF/2) : inp.nx + int(inp.TFSF/2)]
    ax.pcolormesh(x, y, np.flip(Ez, axis=1), cmap='jet')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(name)
    plt.tight_layout()
    plt.show()

    # --- PCR receiver signals ---
    fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
    for r in range(inp.n_recv):
        axes[0].plot(outp.recv_ampl[:, r], label=f'RX{r}')
        axes[1].plot(outp.recv_phase[:, r], label=f'RX{r}')
    axes[0].set_ylabel('amplitude')
    axes[1].set_ylabel('phase (rad)')
    axes[1].set_xlabel('timestep')
    axes[0].legend()
    axes[1].legend()
    plt.suptitle('PCR receiver signals')
    plt.tight_layout()
    plt.show()

#%%
# ----------------------------------------------------------------
# Post-processing of gathered results (root only, MPI case)
# ----------------------------------------------------------------
if size > 1 and rank == root:
    
    data = np.load(inp.get_outp_dir() / 'ampl_phase_pcr.npy')
    # shape: (Nt_sel, 2 + 2*n_recv)
    
    amp_dbs   = data[:, 0]
    phase_dbs = data[:, 1]
    
    # complex signal per receiver per snapshot
    # shape: (Nt_sel, n_recv)
    S = np.zeros((data.shape[0], n_recv), dtype=complex)
    for r in range(n_recv):
        S[:, r] = data[:, 2 + 2*r] * np.exp(1j * data[:, 3 + 2*r])

    # --- plot amplitude convergence across snapshots ---
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in range(n_recv):
        ax.plot(np.abs(S[:, r]), label=f'RX{r}')
    ax.set_xlabel('snapshot')
    ax.set_ylabel('amplitude')
    ax.legend()
    ax.set_title('PCR amplitude per receiver across snapshots')
    plt.tight_layout()
    plt.show()

    # --- cross-correlation between receivers ---
    # Gamma[r1, r2] = mean over snapshots of S[r1] * conj(S[r2])
    Gamma = np.zeros((n_recv, n_recv), dtype=complex)
    for r1 in range(n_recv):
        for r2 in range(n_recv):
            Gamma[r1, r2] = np.mean(S[:, r1] * np.conj(S[:, r2]))

    # --- k_theta spectrum via FFT of Gamma diagonal ---
    # take Gamma as function of delta_y = (r2 - r1) * delta_y
    gamma_1d = np.array([Gamma[0, r] for r in range(n_recv)])
    k_theta  = np.fft.fftfreq(n_recv, d=delta_y)
    S_ktheta = np.abs(np.fft.fft(gamma_1d))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(np.fft.fftshift(k_theta), np.fft.fftshift(S_ktheta))
    ax.set_xlabel(r'$k_\theta$ (m$^{-1}$)')
    ax.set_ylabel(r'$S(k_\theta)$')
    ax.set_title('PCR k_theta spectrum')
    plt.tight_layout()
    plt.show()

    print(f'k_theta_max: {np.pi/delta_y:.1f} m-1')
    print(f'k_theta_res: {2*np.pi/(n_recv*delta_y):.1f} m-1')