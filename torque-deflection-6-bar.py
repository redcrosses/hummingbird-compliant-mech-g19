import os
from mechanism import *
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.widgets import Slider
import pandas as pd
from scipy.optimize import fsolve
from scipy.interpolate import CubicSpline
from run_ansys_apdl import run_ansys

from ansys.mapdl.core import launch_mapdl

scale = 1
E = 2.5e3 #PLA
yield_str = 76 #PLA: bending strength 
endurance_lim = 20 #PLA
# E = 185e3 #[N/mm^2] steel 1.4310, from datasheet, h+s
# yield_str = 1000 #[N/mm^2] from virgamet 
# endurance_lim = 550 #[N/mm^2] from datasheet, h+s

O2, O4, A, B, C, D, P = get_joints('O2 O4 A B C D P')
P.follow = True
params = pd.read_csv('final_design/six_bar_loop_parameters.csv')
lengths = params[['Value']].to_numpy().flatten()

fabr_state = pd.read_csv('final_design/fab_angles.csv')[['Value']].to_numpy().flatten() * np.pi/180

gammas = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1])
L1, L2, L3, L4, L5, L6, L7, L8, L9, theta1, psi, alpha, beta, gamma = lengths

L1, L2, L3, L4, L5, L6, L7, L8, L9 = scale * gammas * np.array([L1, L2, L3, L4, L5, L6, L7, L8, L9])
theta1, psi, alpha, beta, gamma = np.deg2rad([theta1, psi, alpha, beta, gamma])

r1 = Vector((O2, O4), r=L1, theta=theta1, style='ground')
r2 = Vector((O2, A), r=L2) #input
r3 = Vector((A, B), r=L3)
r4 = Vector((P, B), r=L4)
r5 = Vector((P, A), r=L5)
r6 = Vector((O4, B), r=L6)
r7 = Vector((O4, D), r=L7)
r8 = Vector((C, D), r=L8)
r9 = Vector((C, P), r=L9)

#x: theta3 theta6 theta8 theta9
def loops(x, inp):
    temp = np.zeros((2, 2))
    temp[0] = r2(inp) + r3(x[0]) - r1() - r6(x[1])
    temp[1] = r2(inp) + r8(x[2]) - r5(x[0] - alpha + np.pi) - r9(x[3]) - r7(x[1] - beta) - r1()
    return temp.flatten()

T = 1
N = 100
omega = 2 * np.pi / T
t = np.linspace(0, T, N, endpoint=True)
theta2 = fabr_state[0] - omega*t
theta2_deg = theta2*180/np.pi

# initial guess; roughly
guess = np.array([fabr_state[1], fabr_state[4], fabr_state[6], fabr_state[7]])

mechanism = Mechanism(vectors=(r1, r2, r3, r5, r6, r7, r8, r9), origin=O2, loops=loops, guess=(guess, ), pos=theta2,) #vel=omega*np.ones_like(t),) #acc=np.zeros_like(t))
mechanism.iterate()
ani, fig1, ax1 = mechanism.get_animation(show_joints=True)

# make room for the slider and add it to the animation figure
fig1.set_size_inches(8,8)
fig1.subplots_adjust(bottom=0.18)
ax_s = fig1.add_axes([0.15, 0.05, 0.7, 0.04])
slider = Slider(ax_s, r'$\theta_2$ [deg]', theta2_deg.min(), theta2_deg.max(),
                valinit=theta2_deg[0])
ax_s.invert_xaxis()

def on_slide(val):
    i = int(np.argmin(np.abs(theta2_deg - val)))   # nearest solved frame
    ani.pause(); ani.going = False                 # stop playback while scrubbing
    ani.i = i
    ani.func(i)                                    # redraws links, joint labels and the stamp
    fig1.canvas.draw_idle()

slider.on_changed(on_slide)

sol = np.zeros((N, 4))
x0 = guess
for i in range(N):
    x, info, ier, msg = fsolve(loops, x0, args=(theta2[i],), full_output=True)
    if ier != 1:
        print(f"step {i} did not converge: {msg}")
    sol[i] = x
    x0 = x

th3, th6, th8, th9 = sol.T
th5 = th3 - alpha + np.pi
th4 = th5 - (fabr_state[3] - fabr_state[2])
th7 = th6 - beta

state = np.column_stack([theta2, th3, th4, th5, th6, th7, th8, th9])
deflections = state - np.array([fabr_state]*t.shape[0])
# print(np.rad2deg(deflections[0,:]))

#phiB, phi6, phi7, phiC, phiP
phis = np.array([deflections[:,4] - deflections[:,2], #phiB
                 deflections[:,4], #phi6
                 deflections[:,5] - deflections[:,6], #phiD
                 deflections[:,7] - deflections[:,6], #phiC
                 deflections[:,2] - deflections[:,7]]).T #phiP


# b = 10 #[mm] #fixed for all metal flexure options

n = 2.00957
wcf  = 5*scale                   # in-plane width of the cross (= link width)
rcf  = n*wcf                      # flexure height along the axis (n*w = 10.0957)
lcf  = np.sqrt(wcf**2+rcf**2)     # pythagoras diagonal length
tl   = 0.8                        # in-plane leaf thickness
bl   = 1.25*scale                 # out-of-plane width of each leaf (2 leaves -> 20 total)

gamma = 0.811175 - 0.03329*n + 0.008143*n**2 - 0.00075*n**3
K_Theta = 2.241032 + 0.047655*n - 0.00491*n**2
# print(gamma, K_Theta)

thicknesses = tl*np.array([1]*5) #[mm], sprB, spr6, sprD, sprC, sprP. options: 0.1, 0.2, 0.3, 0.4
l = lcf * np.ones_like(thicknesses) #[mm], lengths of the metal flexure(s)
I = bl * thicknesses**3 / 12 #with b the depth of the flexure and t the thickness of the flexure

#torsional springs corresponding to: phiB, phi6, phiD, phiC, phiP; 
Ks_PRBM = gamma * K_Theta* E * np.array([I/l]*t.shape[0])
# Ks_PRBM[0] = 2.65*0.85*E*I[0]/(scale*L6) #distributed compliant for L6; second spring is overwritten COMMENT IF NOT NEEDED

# velocities and accelerations by finite differences
phis_d  = np.gradient(phis, t, axis=0)
omega_inp = np.gradient(theta2, t, axis=0)

#torque-deflection
torque = np.sum(Ks_PRBM * phis * phis_d, axis=1) / omega_inp
theta_torque_zero = CubicSpline(np.rad2deg(theta2)[::-1], torque[::-1], bc_type='not-a-knot').roots(extrapolate=False)
print(f'Zero-torque occurs at: {theta_torque_zero} [deg]')

ax1.lines[-1].set_label('PRBM')
# fig2, (ax, ax2, ax3, ax4) = plt.subplots(4, 1, sharex='col')
figa, ax = plt.subplots(figsize=(10,5))
figb, ax2 = plt.subplots(figsize=(10,5))
figc, ax3 = plt.subplots(figsize=(10,5))
figd, ax4 = plt.subplots(figsize=(10,5))

#run ansys
identifier = 'plastic-cross-PLA'
cols = ["TIME", "TORQUE", "ROTZ", "X_P7", "Y_P7", "S_MIN", "S_MAX"]
try:
    print('Running the ANSYS APDL Routine based on ansys-scripts files...')
    input_dir = r"C:\Users\denki\Documents\GitHub\hummingbird-compliant-mech-g19\ansys-scripts-cross" # has to be global (change to yours)
    # run_ansys(identifier, input_dir=input_dir, show=True) #run the ansys routine; comment if not needed
except Exception as e:
    print('Failed to run APDL :(')
    print(e)

#get ansys results TODO run ansys with the provided parameters from this script
try:
    df = (pd.read_csv(f"results_post26_{identifier}.txt", sep=r"\s+", header=None,
                  names=cols, engine="python", on_bad_lines="skip")
        .apply(pd.to_numeric, errors="coerce")
        .dropna(how="any"))
    imp = df.to_numpy()
    theta2_ansys_deg = imp[:,2]
    torque_ansys = imp[:,1]
    # print(imp)
    ax1.plot(imp[:,3], imp[:,4], c='green', label='ANSYS FEM results')
    ax.plot(imp[:,2], imp[:,5]%360, c='cadetblue', label='ANSYS FEM results')
    ax2.plot(theta2_ansys_deg, torque_ansys, c='cadetblue', label='ANSYS FEM results')
    ax4.plot(imp[:,2], imp[:,6], c='cadetblue')
except Exception as e:
    print('Could not import ANSYS APDL results :(')
    print(e)

ax.plot(theta2_deg, np.rad2deg(th9), c='maroon', label='PRBM')
ax.set_title("Wing-angle over rotation [deg]")
ax.set_xlim(max(theta2_deg), min(theta2_deg))
ax.set_ylim(min(np.rad2deg(th9)), max(np.rad2deg(th9)))
ax.set_xlabel(r'$\theta_{inp}$ [deg]'); ax2.set_ylabel(r'$\theta_9$ [deg]')
ax.grid(which = 'both')
ax.minorticks_on()
ax.legend(loc='upper left', bbox_to_anchor=(0,1))

ax2.plot(theta2_deg, torque, c='maroon', label='PRBM')
for thet in theta_torque_zero:
    ax2.axvline(thet, linestyle='--', c='red')
    ax3.axvline(thet, linestyle='--', c='red')
ax2.set_title("Torque-Deflection Relationship")
ax2.set_xlim(max(theta2_deg), min(theta2_deg))
ax2.set_xlabel(r'$\theta_{inp}$ [deg]'); ax2.set_ylabel(r'Torque [Nmm]')
ax2.grid(which = 'both')
ax2.minorticks_on()
ax1.legend(loc='lower right', bbox_to_anchor=(1,1))
ax2.legend(loc='upper left', bbox_to_anchor=(0,1))
print(f'Min:{np.min(torque):.3f}[Nmm], Max:{np.max(torque):.3f}[Nmm]')

ax3.plot(theta2_deg, np.rad2deg(phis), label=[r'$\phi_B$', r'$\phi_6$', r'$\phi_D$', r'$\phi_C$', r'$\phi_P$'])
ax3.set_title("PRBM Deflections")
ax3.set_xlim(max(theta2_deg), min(theta2_deg))
ax3.set_xlabel(r'$\theta_{inp}$ [deg]'); ax3.set_ylabel(r'Deflection [deg]')
ax3.grid(which = 'both')
ax3.minorticks_on()
ax3.legend(loc='upper left', bbox_to_anchor=(0,1))

ax4.set_title('Maximum Stresses over Rotation [MPa]')
ax4.axhline(endurance_lim, linestyle='--', c='orange', label='Endurance Limit')
ax4.axhline(yield_str, linestyle='--', c='red', label='Bending Strength')
ax4.set_xlabel(r'$\theta_{inp}$ [deg]'); ax4.set_ylabel(r'Max von Mises Stress [MPa]')
ax4.set_xlim(max(theta2_deg), min(theta2_deg))
ax4.grid(which = 'both')
ax4.minorticks_on()
ax4.legend(loc='upper left', bbox_to_anchor=(0,1))

figa.tight_layout()
figb.tight_layout()
figc.tight_layout()
figd.tight_layout()

# ani.save('plots/prbm_motion.gif', writer=PillowWriter(fps=30), dpi=300)
# figa.savefig('plots/wing-angle.svg')
# figb.savefig('plots/torque-deflection.svg')
# figc.savefig('plots/prbm-deflections.svg')
# figd.savefig('plots/max-von-mises-stress.svg')
# np.savetxt('final_design/PRBM_torque_deflection.csv', np.column_stack([theta2_deg, torque, np.rad2deg(phis)]), delimiter=',', header='theta2_deg, torque, phiB, phi6, phi7, phiC, phiP', comments='')

plt.show()