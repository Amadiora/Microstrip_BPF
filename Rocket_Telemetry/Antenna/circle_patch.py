import os
import tempfile
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib import cm, colors
from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import C0, EPS0

# Circular Patch - Same substrate & resonant band parameters (~720 MHz)
Sim_Path = os.path.join(tempfile.gettempdir(), 'Circ_Patch')
os.makedirs(Sim_Path, exist_ok=True)

post_proc_only = False

# Circular patch radius (mm) — 54.5 mm radius (~109 mm diameter) resonates around ~720 MHz
patch_radius = 54.5

# Substrate & Ground Plane setup (same dielectric & thickness as simple_patch.py)
substrate_epsR      = 4.00
substrate_kappa     = 1e-3 * 2 * np.pi * 2.45e9 * EPS0 * substrate_epsR
substrate_radius    = 90.0   # Circular ground/substrate radius (mm)
substrate_thickness = 10.4
substrate_cells     = 4

# Setup coaxial probe feeding (radial offset rho_0 along -x from center)
feed_pos = -16.5  # ~0.3 * patch_radius for 50 Ohm match
feed_R   = 50.0   # feed resistance

# Size of the simulation box (mm)
SimBox = np.array([250, 250, 180])

# Setup FDTD parameter & excitation function (400 MHz to 1.6 GHz)
f0 = 1.0e9  # center frequency
fc = 0.6e9  # 20 dB corner frequency
FDTD = openEMS(NrTS=30000, EndCriteria=1e-4)
FDTD.SetGaussExcite(f0, fc)
FDTD.SetBoundaryCond(['MUR', 'MUR', 'MUR', 'MUR', 'MUR', 'MUR'])

CSX = ContinuousStructure()
FDTD.SetCSX(CSX)
mesh = CSX.GetGrid()
mesh.SetDeltaUnit(1e-3)
mesh_res = C0 / (f0 + fc) / 1e-3 / 20

# Initialize the mesh with the "air-box" dimensions
mesh.AddLine('x', [-SimBox[0]/2, SimBox[0]/2])
mesh.AddLine('y', [-SimBox[1]/2, SimBox[1]/2])
mesh.AddLine('z', [-SimBox[2]/3, SimBox[2]*2/3])

# Create circular radiating patch at z = substrate_thickness
patch = CSX.AddMetal('patch')
patch.AddCylinder(
    start=[0, 0, substrate_thickness],
    stop=[0, 0, substrate_thickness],
    radius=patch_radius,
    priority=10
)

# Refine rectilinear mesh over the circular patch footprint to resolve curved edge
fine_res = mesh_res / 2.5
mesh.AddLine('x', np.arange(-patch_radius, patch_radius + fine_res, fine_res))
mesh.AddLine('y', np.arange(-patch_radius, patch_radius + fine_res, fine_res))

# Create circular dielectric substrate (z = 0 to substrate_thickness)
substrate = CSX.AddMaterial('substrate', epsilon=substrate_epsR, kappa=substrate_kappa)
substrate.AddCylinder(
    start=[0, 0, 0],
    stop=[0, 0, substrate_thickness],
    radius=substrate_radius,
    priority=0
)

# Add extra cells to discretize the substrate thickness
mesh.AddLine('z', np.linspace(0, substrate_thickness, substrate_cells + 1))

# Create circular ground plane at z = 0
gnd = CSX.AddMetal('gnd')
gnd.AddCylinder(
    start=[0, 0, 0],
    stop=[0, 0, 0],
    radius=substrate_radius,
    priority=10
)

# Apply the coaxial probe excitation & 50 Ohm resistor at x = feed_pos, y = 0
start = [feed_pos, 0, 0]
stop  = [feed_pos, 0, substrate_thickness]
port = FDTD.AddLumpedPort(1, feed_R, start, stop, 'z', 1.0, priority=5, edges2grid='xy')

mesh.SmoothMeshLines('all', mesh_res, 1.4)

# Add the nf2ff recording box
nf2ff = FDTD.CreateNF2FFBox()

# Write CSX XML so AppCSXCAD can display the 3D circular antenna model
CSX_file = os.path.join(Sim_Path, 'circ_patch.xml')
CSX.Write2XML(CSX_file)

if not post_proc_only:
    FDTD.Run(Sim_Path, cleanup=True)

# ==============================================================================
# Post-Processing: S11, Zin, 3D Model Viewer, and 3D Radiation Pattern
# ==============================================================================
f = np.linspace(max(0.2e9, f0 - fc), f0 + fc, 401)
port.CalcPort(Sim_Path, f)
s11 = port.uf_ref / port.uf_inc
s11_dB = 20.0 * np.log10(np.abs(s11))
Zin = port.uf_tot / port.if_tot

# Search within fundamental TM110 band (500 MHz to 1100 MHz) to avoid higher harmonics
search_mask = (f >= 0.5e9) & (f <= 1.1e9)
f_res_idx = np.where(search_mask)[0][np.argmin(s11_dB[search_mask])]
f_res = f[f_res_idx]
print(f"Fundamental Resonant Frequency: {f_res/1e6:.2f} MHz | Min S11: {s11_dB[f_res_idx]:.2f} dB")

# Plot 1: S11 Return Loss
fig1, ax1 = plt.subplots(num="S11", tight_layout=True)
ax1.plot(f / 1e9, s11_dB, 'k-', linewidth=2, label='S11')
ax1.axvline(f_res / 1e9, color='b', linestyle='--', alpha=0.6, label=f'f_res = {f_res/1e6:.1f} MHz')
ax1.grid(True)
ax1.set_xmargin(0)
ax1.set_xlabel('Frequency (GHz)')
ax1.set_ylabel('S-Parameter (dB)')
ax1.set_title("Circular Patch Input Matching")
ax1.legend()

# Plot 2: Input Impedance
fig2, ax2 = plt.subplots(num="Zin", tight_layout=True)
ax2.plot(f / 1e9, np.real(Zin), 'k-', linewidth=2, label=r'$\Re\{Z_{in}\}$')
ax2.plot(f / 1e9, np.imag(Zin), 'r--', linewidth=2, label=r'$\Im\{Z_{in}\}$')
ax2.grid(True)
ax2.set_xmargin(0)
ax2.set_xlabel('Frequency (GHz)')
ax2.set_ylabel('Zin (Ohm)')
ax2.set_title("Circular Patch Input Impedance")
ax2.legend()

# Launch 3D Antenna Model Viewer (AppCSXCAD)
env = os.environ.copy()
env["LIBGL_ALWAYS_SOFTWARE"] = "1"
subprocess.Popen(["AppCSXCAD", CSX_file], env=env)

# Calculate Full 3D Spherical Far-Field Radiation Pattern at Fundamental Resonance
theta = np.arange(0.0, 180.0 + 5.0, 5.0)
phi   = np.arange(0.0, 360.0 + 5.0, 5.0)

nf2ff_3d = nf2ff.CalcNF2FF(
    Sim_Path,
    f_res,
    theta,
    phi,
    center=[0, 0, substrate_thickness / 2.0]
)

D_lin = nf2ff_3d.Dmax[0] * (nf2ff_3d.E_norm[0] / np.max(nf2ff_3d.E_norm[0]))**2
D_dBi = 10.0 * np.log10(np.maximum(D_lin, 1e-6))

r_min = -20.0
r = np.maximum(D_dBi - r_min, 0.0)

THETA, PHI = np.meshgrid(np.deg2rad(theta), np.deg2rad(phi), indexing='ij')
X = r * np.sin(THETA) * np.cos(PHI)
Y = r * np.sin(THETA) * np.sin(PHI)
Z = r * np.cos(THETA)

# Plot 3: Interactive 3D Far-Field Pattern
fig3 = plt.figure(num="3D Radiation Pattern", figsize=(8, 7))
ax3 = fig3.add_subplot(111, projection='3d')

norm = colors.Normalize(vmin=r_min, vmax=np.max(D_dBi))
ax3.plot_surface(
    X, Y, Z,
    facecolors=cm.jet(norm(D_dBi)),
    rstride=1, cstride=1,
    linewidth=0.2, antialiased=True, alpha=0.9
)

mappable = cm.ScalarMappable(norm=norm, cmap=cm.jet)
mappable.set_array(D_dBi)
cbar = fig3.colorbar(mappable, ax=ax3, shrink=0.65, pad=0.1)
cbar.set_label('Directivity (dBi)')

ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.set_zlabel('Z (Broadside +Z)')
ax3.set_title(f'Circular Patch 3D Pattern at {f_res/1e6:.1f} MHz (Max: {10*np.log10(nf2ff_3d.Dmax[0]):.2f} dBi)')
ax3.set_box_aspect([1, 1, 1])

plt.show()
