import matplotlib.pyplot as plt 
import pandas as pd
import numpy as np
from itertools import groupby

meas = pd.read_csv("measurement.txt", sep="\t", decimal=",")


#Removing rows before started moving and when it got stuck
meas = meas[(meas["Displacement - Plot 0"] > 55) & (meas["Displacement - Plot 0"] < 99.99)]

#Convert force to torque
r_reel = 10*10**-3 #reel radius (10 mm)
m_counter = 101*10**-3 #counterweight (101 g)
g = 9.81

Torque_meas = (meas["Force - Plot 0"] + m_counter*g) * r_reel * 1000 #Nmm
print(Torque_meas)

#Convert displacement to angle (fabrication th_2 = 89.5 is th_inp = 0)
# th_2 = 89.5 at approx 1:13.28
#pin is 45 deg from identifier
#100 mm is about 131 deg from th_inp = 0 at 0:50.00, 55 mm is about -125 deg from th_inp = 0 at 1:35.60

distance_rot = 2*np.pi*r_reel #distance travelled for full rotation (mm)
th_rot = ((100-55)*10**(-3))/distance_rot*360 #total degrees rotated for entire travelled distance
print(th_rot)
th_input = 131 - ((100 - meas["Displacement - Plot 0"])*10**(-3))/distance_rot*360 #Convertion of displacement to angle
th_dot = (th_rot/(95.6-50));#input velocity (deg/s)
print(th_dot)

plt.plot(th_input, Torque_meas)
plt.xlabel("Th_input (deg)")
plt.ylabel("Torque (Nmm)")
plt.grid(True)
plt.show()