import warnings
warnings.simplefilter("ignore")

import matplotlib
matplotlib.use('Agg')  # ensures compatibility on clusters/headless systems
import matplotlib.pyplot as plt
import MDAnalysis as mda
from MDAnalysis.analysis import rms, align
from MDAnalysis.analysis.rms import RMSF
import numpy as np

# === USER INPUT ===
top_file = "strip.white_tyr_longer_solv.prmtop"
traj_file = "tutorial.nc"
ref_file = None  # or "reference.pdb" if you have one
atom_selection = "protein"  # for RMSD/F

# Residues/atoms for distance calculation
res1, atom1 = 167, "NE2"   # example: residue 45 CA
res2, atom2 = 442, "CU"  # example: residue 120 CA

# Residues/atoms for angle calculation (A–B–C)
resA, atomA_name = 167, "NE2"
resB, atomB_name = 442, "CU"
resC, atomC_name = 189, "NE2"

# === LOAD SYSTEM ===
u = mda.Universe(top_file, traj_file)
ref = mda.Universe(top_file, ref_file) if ref_file else u

# === RMSD ===
rmsd = rms.RMSD(u, ref, select=atom_selection, ref_frame=0)
rmsd.run()

np.savetxt("rmsd.dat", rmsd.results.rmsd, fmt="%.4f")
plt.plot(rmsd.results.rmsd[:, 1], rmsd.results.rmsd[:, 2])
plt.xlabel("Frame")
plt.ylabel("RMSD (Å)")
plt.title("RMSD vs Time")
plt.tight_layout()
plt.savefig("rmsd.png")
plt.close()

# === RMSF ===
align.AlignTraj(u, ref, select=atom_selection, in_memory=True).run()
rmsf = RMSF(u.select_atoms(atom_selection)).run()
resids = u.select_atoms(atom_selection).resids
np.savetxt("rmsf.dat", np.column_stack((resids, rmsf.results.rmsf)), fmt=["%d", "%.4f"])
plt.plot(resids, rmsf.results.rmsf)
plt.xlabel("Residue")
plt.ylabel("RMSF (Å)")
plt.title("RMSF per Residue")
plt.tight_layout()
plt.savefig("rmsf.png")
plt.close()

# === DISTANCE ===
atomA = u.select_atoms(f"resid {res1} and name {atom1}")
atomB = u.select_atoms(f"resid {res2} and name {atom2}")

distances = []
for ts in u.trajectory:
    dist = np.linalg.norm(atomA.positions[0] - atomB.positions[0])
    distances.append(dist)

np.savetxt("distance.dat", np.column_stack((range(len(distances)), distances)), fmt=["%d", "%.4f"])
plt.plot(distances)
plt.xlabel("Frame")
plt.ylabel("Distance (Å)")
plt.title(f"Distance between {res1}:{atom1} and {res2}:{atom2}")
plt.tight_layout()
plt.savefig("distance.png")
plt.close()

# === ANGLE ===
atomA_angle = u.select_atoms(f"resid {resA} and name {atomA_name}")
atomB_angle = u.select_atoms(f"resid {resB} and name {atomB_name}")
atomC_angle = u.select_atoms(f"resid {resC} and name {atomC_name}")

angles = []
for ts in u.trajectory:
    A = atomA_angle.positions[0]
    B = atomB_angle.positions[0]
    C = atomC_angle.positions[0]

    vec1 = A - B
    vec2 = C - B

    cos_theta = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    angle_deg = np.degrees(np.arccos(cos_theta))
    angles.append(angle_deg)

np.savetxt("angle.dat", np.column_stack((range(len(angles)), angles)), fmt=["%d", "%.4f"])
plt.plot(angles)
plt.xlabel("Frame")
plt.ylabel("Angle (°)")
plt.title(f"Angle between {resA}:{atomA_name} - {resB}:{atomB_name} - {resC}:{atomC_name}")
plt.tight_layout()
plt.savefig("angle.png")
plt.close()

print("✅ Analysis complete! Files written: rmsd.dat, rmsf.dat, distance.dat, angle.dat")

