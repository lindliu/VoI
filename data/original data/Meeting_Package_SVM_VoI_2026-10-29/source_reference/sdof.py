# %% [markdown]
# #### SDOF
# <small>CONTENT: SDOF system modeling </small>

# %% [markdown]
# #### Setup

# %%
# IMPORT
from math import *
import os
from statistics import *
import numpy as np
import pandas as pd
import pywt

import scipy.signal
from scipy.fft import fft, fftfreq, ifft, rfft, rfftfreq
from scipy.signal import butter, filtfilt, welch, csd
from scipy.integrate import odeint

import random

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from datetime import datetime, timedelta

# %%
# FOLDER
mainFolder = os.getcwd()
mainFolder = mainFolder.replace("\\", "/")
inputFolder = mainFolder + "/input"
outputFolder = mainFolder + "/output"

if not os.path.exists(inputFolder):
	os.makedirs(inputFolder)
if not os.path.exists(outputFolder):
	os.makedirs(outputFolder)

# %%
# METHODS
def perc(part, whole):
	return (part / whole) * 100

# %% [markdown]
# #### Define structural characteristics as input

# %%

# GEOMETRY
# units kg,m,s
# constants
g = 9.81 				# m/s²
# dimensions
L = 6 					# m - length from A to B
A_s = 30 				# m² - area of the slab supported by the beam
t_s = 0.18 				# m - thickness of the concrete slab
r_s = 0.015 			#m - rounding radius
h = 400e-3 				# m - section height
b = 180e-3 				# m - flange width
t_w = 8.6e-3 			# m - web thickness
t_f = 13.5e-3 			# m - flange thickness
A_b = 84.46e-4 			# m² - cross-section IPE300
I_x = 23130e-8 			# m⁴ - strong inertia
W_el = I_x / (h/2) 		# m³ - elastic section moment
W_pl = 1307e-6			# m³ - plastic section moment
plastW = perc((W_pl-W_el),W_el) # percentage of Wpl over Wel
pLim = 29262e-3 * g / L # from kg to [kN/m] bending loading limit according to table for simply supported beam
print(f"Elastic section modulus (W_el): {W_el:.6f} m³")
print(f"Plastic section modulus (W_pl): {W_pl:.6f} m³")
print(f"Maximum bending load for simply supported IPE 400: {pLim:.2f} [kN/m]")

# Area dependent from geometry (for later, corrosion)
A_bb = ((h * t_w) + (b * t_f * 2) + (2*r_s)**2 - pi * (r_s)**2) 
deltaA = perc((A_bb-A_b), A_b)
A_bb = A_bb * ((100-deltaA)/100) # regularize to go back to initial calculations

# %%
# MATERIALS
E0 = 210e+9					# 210 GPa expressed in Pa = 1kg/ms² - Young’s modulus Steel
sigmaY = 235e+6				# N/m² - Yield strength steel S235	
yS = 1.05 					# safety factor material properties
M_r = W_el * sigmaY / yS 	# Nm - resisting moment
dS = 7850					# kg/m³ - Density Steel
dC = 2500					# kg/m³ - Density Concrete
print(f"Resisting moment IPE 400: {M_r * 0.001:.2f} [kNm]")

# %%
# E VARIABILITY WITH TEMPERATURE
maxTemp = 50 # °C
minTemp = -5.2 # °C
# only values of temp above 0
minTemp = 1

def ENIST2016(E0,eN1,eN2,eN3,eN4,Tc, factorK):
	ENIST2016 = E0 * (1- factorK * Tc) * exp((-1/2)*((Tc/eN3)**(eN1))-(1/2)*((Tc/eN4)**(eN2)))
	return ENIST2016

#def ENIST2016(E0,eN1,eN2,eN3,eN4,Tc):
#	ENIST2016 = E0 * exp((-1/2)*((Tc/eN3)**(eN1))-(1/2)*((Tc/eN4)**(eN2)))
#	return ENIST2016

eN1 = 3.768
eN2 = 1.000
eN3 = 639.
eN4 = 1650.

eN1 = 5
eN2 = 1.5
eN3 = 500.
eN4 = 1000.
factorK = 0.0015

# %%
# CONSTRAINTS
# fixed beam
cA = [0,0,0] # [x,y,theta]
cB = [0,0,0]

# %%
# TIMESERIES FOR PLOTS
start_date = datetime(2020,1,1,0,0,0) 		# Start date of recording: 01/01/2020 00:00
end_date = datetime(2023,1,1,0,0,0) 		# End date of recording: 31/12/2023 23:00
intVal = 1 									# Interval of acquisition
offsetAlias = 'H'							# Unit of measument of acquisition interval [hours]
tHourly = pd.date_range(start = start_date, end = end_date, freq = ('{}{}'.format(intVal, offsetAlias)))
# erase feb 29 in 2020 and 2024
timeSimulation = tHourly[~((tHourly.month == 2) & (tHourly.day == 29))]
daysMonitored = len(pd.Series(timeSimulation.date).unique())
end_datePlot = datetime(2023,1,1,0,1,0)

# %%
# SIMULATION INPUT
days = 365
hours = 24
years = 3
hours1year = days * hours
daysTot = days * years
timeSteps = days * hours * years
timeSeries = np.linspace(0, timeSteps-1, timeSteps)
nSim = 5 # maximum number of simulations for data generation
timeSeriesMax = np.linspace(0, (timeSteps * nSim)-1, (timeSteps * nSim))
# units kg,m,s
time = np.arange(0, daysTot, 1/hours)

# %% [markdown]
# #### Import loads and temperature

# %%
# IMPORT LOAD PROFILES IN DF
# tot load, live LT, live ST, all in Newtons
# index is datetime of 5 years
txtFolder = outputFolder + "/txt"
loadFileName = "/1_totLoad.txt"
loadFilePath = txtFolder + loadFileName
with open(loadFilePath,'r') as f:
	loadDF = pd.read_csv(f, delimiter="\t", index_col = 0, header = 0)
loadDF.head()

# %%
# SEPARATE LOADS
totLoad = loadDF['TotLoad'] # N
liveLoadLt = loadDF['LiveLoadLT']
liveLoadSt = loadDF['LiveLoadST']
totLiveLoad = liveLoadLt + liveLoadSt
permLoad = totLoad - totLiveLoad

# %%
# IMPORT TEMPERATURE PROFILES IN DF
tempFileName = "/2_temperature.txt"
tempFilePath = txtFolder + tempFileName
with open(tempFilePath,'r') as f:
	tempDF = pd.read_csv(f, delimiter="\t", index_col = 0, header = 0)
tempDF.head()

# %%
# SUBSTITUTE TEMP BELOW 0
for i,j in enumerate(tempDF['Temperature']):
	if j <= 0:
		tempDF['Temperature'].iloc[i] = 0.000001
tempDF.iloc[26071] = 4.015
tempDF.iloc[26072] = 4.568

# %%
# CALCULATE E VARIABLITY
E_EVs = []
for i in tempDF['Temperature']: 
	T = i
	Etemp = ENIST2016(E0,eN1,eN2,eN3,eN4,T, factorK)
	E_EVs.append(Etemp)
E_EVsGPa = [(i * 10**(-9)) for i in E_EVs]

# %% [markdown]
# #### SDOF system

# %%
# EQUIVALENT MASS
m_b = A_b * dS * L # mass of the beam # kg
maxLoad = max(totLoad) # N
minLoad = min(totLoad) # N
avgLoad = mean(totLoad) # N
mTotMax = (maxLoad) / g # kg or [N s^2 /m]
mTotMin = (minLoad) / g # kg
mTotAvg = (avgLoad) / g # kg
mTotAvgNoBeam = mTotAvg - m_b
print(f"Maximum total mass: {mTotMax/1000:.2f} [kN s^2 /m] or [tons]")
print(f"Minimum total mass: {mTotMin/1000:.2f} [kN s^2 /m] or [tons]")
print(f"Average total mass: {mTotAvg/1000:.2f} [kN s^2 /m] or [tons]")

# %%
# EQUIVALENT STIFFNESS
# Calculating Stiffness
k_ff = (384 * E0 * I_x) / (L**3)	# Fixed fixed with uniform load
k_fp = (192 * E0 * I_x) / (L**3)	# Fixed pinned with uniform load
k_ss = (48 * E0 * I_x) / (L**3)		# Simply supported with uniform load

# Average natural frequency
omega_n = np.sqrt(k_ff / mTotAvg)  # Natural frequency in rad/s
f_n = omega_n / (2 * np.pi)  # Convert to Hz
print(f"Average angular frequency: {omega_n:.3f} [Hz]")
print(f"Average natural frequency: {f_n:.3f} [Hz]")
zeta = 0.05  # Damping ratio
omega_d = omega_n * np.sqrt(1 - zeta**2)
f_d = omega_d / (2 * np.pi)  # Convert to Hz
print(f"Average damped angular  frequency: {omega_d:.3f} [Hz]")
print(f"Average damped natural frequency: {f_d:.3f} [Hz]")

print(f"Bending stiffness: {k_ff * 0.001:.3f} [kN/m]")

cavg = 2 * zeta * mTotAvg * omega_n 
print(f"Avg damping coeffient: {cavg * 0.001:.3f} []")


# %% [markdown]
# #### EOVs

# %%
# PLOT F WITH LOAD AND TEMPERATURE
# GENERATE K and M (3 YEARS) - ONLY EOVs (no damage)
# k varies with T
# m varies with load
KM3years = np.empty((len(timeSimulation)-1,2))
fN3years = []
for i in range(len(timeSimulation)-1):
	p_i = totLoad.iloc[i]
	k = (384 * E_EVs[i] * I_x) / (L**3)
	m = p_i/g
	KM3years[i,0] = k
	KM3years[i,1] = m
	omega_i = np.sqrt(k / m)
	f_i = omega_i / (2 * np.pi)
	fN3years.append(f_i)

# PLOT F EVOLUTION OVER TIME
plt.rcParams['text.usetex'] = True
plt.rcParams['figure.dpi'] = 600
plt.rcParams['font.size'] = 16
plt.figure(figsize = (16, 3.5))
fig, ax = plt.subplots(1, 1, figsize = (16, 2.5))
timePlot = timeSimulation[:len(E_EVs)]
plt.subplot(1, 1, 1)
plt.scatter(timePlot, fN3years, label = 'Stiffness', color = 'black', s = 0.1)
inteval1 = datetime(2021,5,1,0,1,0)
inteval2 = datetime(2021,9,1,0,1,0)
plt.xlim(timePlot[0], end_datePlot)
#plt.xlim(inteval1, inteval2)
plt.xlabel('$Years$', fontsize = 18)
plt.ylabel('$F$ [$Hz$]', fontsize = 18)
#plt.title('Variation of natural frequency with time', fontsize = 20, pad = 10)
ax.xaxis.set_major_locator(mdates.YearLocator(base = 1))
ax.xaxis.set_minor_locator(mdates.MonthLocator(interval=1))  # Minor ticks for each month
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))


ax.grid(True, which='major', axis='x', linestyle='-', linewidth=0.8)
ax.grid(True, which='major', axis='y', linestyle='-', linewidth=0.8)
ax.grid(True, which='minor', axis='x', linestyle='--', linewidth=0.5)
ax.tick_params(which='major', direction='in', length = 10, labelsize = 18, pad = 10)  # Adjust major tick size
ax.tick_params(which='minor', direction='in', length = 5, pad = 10)  # Minor ticks are smaller
ax.set_axisbelow(True)
plt.show()


# %% [markdown]
# #### Damage conditions

# %%
# FAST DAMAGE
# boundary condition sudden decay
# percentage
percDamageDF1 = 0.10
percDamageDF2 = 0.18 # 90% of undamaged stiffness
percDamageDF3 = 0.36 # 90% of undamaged stiffness

# number of steps
nStepsDF1 = 1
nStepsDF2 = 18
nStepsDF3 = 6

# size of step
stepDF1 = 0.1
stepDF2 = percDamageDF2 / nStepsDF2
stepDF3 = [1,2,4,8,16,32]
stepDF3 = [i/100 for i in stepDF3]

# %%
# SLOW DAMAGE
""" Corrosivity category ISO9223 C3 Medium
Temperate zone with medium pollution
(5 < SO2 (ug/m3) < 30) and low chloride effect, 
e.g., urban areas and coastal areas with low 
concentration of chloride ions, subtropical and 
tropical zones with low pollution."""
# empirical coefficients [] from 
T0 = 20 #°C
A = 19.7 # 13.4 (flat)
B = 0.05 #0.98 (flat)
C = (3300+4300)/2 # 3,300–4,300 h/ year
D = 0.46
E = 25 # um/m3
F = 0.62
G = 50 # 50 mg/m2 used in the model very low anyway 
# for non-marine environments (Florence > 1200 meters from coast)
H = 0.34
J = 0.016
# exposure time [years] - 100
timeCoor = 100
# average air termperature [°C]
T = 15.73 #°C
# TOW time of wetness [h/year]
""" The fraction of time that the metal surface remains wet is the TOW. 
For simplicity, the TOW is approximated as the time in which the RH is 
greater than 80% and the temperature is greater than 0°C."""
TOW = 2904 # calculated for 2020
# sulfurdioxide concentration [ug/m3]
# average of values for 2018, 2019, 2020 
SO2 = (9+5+8)/3
# SO2 = 30
# cloride deposition rate [mg/m2/day] or salinity 
Cl = 5
# corrosion loss [um]
y = (A * (timeCoor**B)) * ((TOW/C)**(D)) * ((1 + SO2/E)**(F)) * ((1 + Cl/G)**(H)) * e**(J*(T+T0))
kaccCorr = 1
yTot = y * years * kaccCorr /1000 # mm
# Area decrease for updated thicknesses
hC = (400 - yTot) * 10**(-3) #m - section height corroded
bC = (180 - yTot) * 10**(-3) #m - flange width corroded
t_wC = (8.6 - yTot) * 10**(-3) #m - web thickness corroded
t_fC = (13.5 - yTot) * 10**(-3) #m - flange thickness v
A_bbC = ((hC * t_wC) + (bC * t_fC * 2) + (2*r_s)**2 - pi * (r_s)**2) # area dependent from geometry
deltaAC = A_bb - A_bbC
m_bC = A_bbC * L * dS				# mass dependent on area
mTotAvgC = m_bC + mTotAvgNoBeam		# total mass dependent on updated "corroded mass"
deltaMC = mTotAvg - mTotAvgC
deltaMC_perc = perc(deltaMC, mTotAvg)

# Stiffness decrease for updated thicknesses
I_xx =((b * h**3) / 12) - (((b - t_w) * (h - 2 * t_f)**3) / 12)
I_xxC =((b * h**3) / 12) - (((b - t_wC) * (h - 2 * t_fC)**3) / 12)
deltaIxC = I_xx - I_xxC
deltaIxC_perc = perc(deltaIxC, I_xx)

print(f"Corrosion rate: {y:.2f} [um/year]")
print(f"Corrosion rate in 3 years : {yTot:.2f} [mm]")
print(f"Corrosion rate in 100 years : {y*100/1000:.2f} [mm], {perc((y*100/1000),(t_f*1000)):.2f}% of the flange thickness")
print(f"Overall mass decrease due to corrosion: {-deltaMC_perc:.2f}%")
print(f"Overall stiffness decrease due to corrosion: {-deltaIxC_perc:.2f}%")

# %%
# SLOW DAMAGE LEVELS
k_ff = (384 * E0 * I_xx) / (L**3)

# level 0
kaccCorr = 1
yTot = y * years * kaccCorr /1000 # mm
hC = (400 - yTot) * 10**(-3) #m - section height corroded
bC = (180 - yTot) * 10**(-3) #m - flange width corroded
t_wC = (8.6 - yTot) * 10**(-3) #m - web thickness corroded
t_fC = (13.5 - yTot) * 10**(-3) #m - flange thickness v
A_bbC = ((hC * t_wC) + (bC * t_fC * 2) + (2*r_s)**2 - pi * (r_s)**2) # area dependent from geometry
deltaAC = A_bb - A_bbC
m_bC1 = A_bbC * L * dS				# mass dependent on area
mTotAvgC1 = m_bC1 + mTotAvgNoBeam		# total mass dependent on updated "corroded mass"
deltaMC1 = mTotAvg - mTotAvgC1
mPercCorrosion1 = perc(deltaMC1, mTotAvg)
I_xx =((b * h**3) / 12) - (((b - t_w) * (h - 2 * t_f)**3) / 12)
I_xxC1 =((b * h**3) / 12) - (((b - t_wC) * (h - 2 * t_fC)**3) / 12)
deltaIxC = I_xx - I_xxC1
k_ffC1 = (384 * E0 * I_xxC1) / (L**3)
deltakC1 = k_ff - k_ffC1
kPercCorrosion1 = perc(deltakC1, k_ff)

# level 1
kaccCorr = 10
yTot = y * years * kaccCorr /1000 # mm
hC = (400 - yTot) * 10**(-3) #m - section height corroded
bC = (180 - yTot) * 10**(-3) #m - flange width corroded
t_wC = (8.6 - yTot) * 10**(-3) #m - web thickness corroded
t_fC = (13.5 - yTot) * 10**(-3) #m - flange thickness v
A_bbC = ((hC * t_wC) + (bC * t_fC * 2) + (2*r_s)**2 - pi * (r_s)**2) # area dependent from geometry
deltaAC = A_bb - A_bbC
m_bC2 = A_bbC * L * dS				# mass dependent on area
mTotAvgC2 = m_bC2 + mTotAvgNoBeam		# total mass dependent on updated "corroded mass"
deltaMC2 = mTotAvg - mTotAvgC2
mPercCorrosion2 = perc(deltaMC2, mTotAvg)
I_xx =((b * h**3) / 12) - (((b - t_w) * (h - 2 * t_f)**3) / 12)
I_xxC2 =((b * h**3) / 12) - (((b - t_wC) * (h - 2 * t_fC)**3) / 12)
deltaIxC = I_xx - I_xxC2
k_ffC2 = (384 * E0 * I_xxC2) / (L**3)
deltakC2 = k_ff - k_ffC2
kPercCorrosion2 = perc(deltakC2, k_ff)

# level 2
kaccCorr = 20
yTot = y * years * kaccCorr /1000 # mm
hC = (400 - yTot) * 10**(-3) #m - section height corroded
bC = (180 - yTot) * 10**(-3) #m - flange width corroded
t_wC = (8.6 - yTot) * 10**(-3) #m - web thickness corroded
t_fC = (13.5 - yTot) * 10**(-3) #m - flange thickness v
A_bbC = ((hC * t_wC) + (bC * t_fC * 2) + (2*r_s)**2 - pi * (r_s)**2) # area dependent from geometry
deltaAC = A_bb - A_bbC
m_bC3 = A_bbC * L * dS				# mass dependent on area
mTotAvgC3 = m_bC3 + mTotAvgNoBeam		# total mass dependent on updated "corroded mass"
deltaMC3 = mTotAvg - mTotAvgC3
mPercCorrosion3 = perc(deltaMC3, mTotAvg)
I_xx =((b * h**3) / 12) - (((b - t_w) * (h - 2 * t_f)**3) / 12)
I_xxC3 =((b * h**3) / 12) - (((b - t_wC) * (h - 2 * t_fC)**3) / 12)
deltaIxC = I_xx - I_xxC3
k_ffC3 = (384 * E0 * I_xxC3) / (L**3)
deltakC3 = k_ff - k_ffC3
kPercCorrosion3 = perc(deltakC3, k_ff)

print(mPercCorrosion1)
print(mPercCorrosion2)
print(mPercCorrosion3)

print(kPercCorrosion1)
print(kPercCorrosion2)
print(kPercCorrosion3)

# %%
# CHECKS FOR CORROSION LEVELS
W_C1 = I_xx*(1-kPercCorrosion1/100) / (h/2) 		# m³ - elastic section moment
sigmaY = 235e+6				# N/m² - Yield strength steel S235	
yS = 1.05 					# safety factor material properties
M_rC1 = W_C1 * sigmaY / yS 	# Nm - resisting moment
print(f"Level 0 elastic Mr {M_rC1 * 0.001:.2f} [kNm]")
W_C2 = I_xx*(1-kPercCorrosion2/100) / (h/2) 		# m³ - elastic section moment
M_rC2 = W_C2 * sigmaY / yS 	# Nm - resisting moment
M_rC2pl = W_C2 * sigmaY / yS * (1 + plastW/100)	# Nm - resisting moment
print(f"Level 1 elastic Mr {M_rC2 * 0.001:.2f} [kNm]")
print(f"Level 1 plastic Mr {M_rC2pl * 0.001:.2f} [kNm]")
W_C3 = I_xx*(1-kPercCorrosion3/100) / (h/2) 		# m³ - elastic section moment
M_rC3 = W_C3 * sigmaY / yS 	# Nm - resisting moment
M_rC3pl = W_C3 * sigmaY / yS * (1 + plastW/100)	# Nm - resisting moment
print(f"Level 2 elastic Mr {M_rC3 * 0.001:.2f} [kNm]")
print(f"Level 2 plastic Mr {M_rC3pl * 0.001:.2f} [kNm]")

# %%
# CHECK IMPACT OF ACCELERATED CORROSION
# reference
omega_n0 = np.sqrt(k_ff / mTotAvg)  # Natural frequency in rad/s
f_n0 = omega_n0 / (2 * np.pi)  # Convert to Hz
print(f"Frequency no damage: {f_n0:.2f}")

k_ffC1 = (384 * E0 * I_xxC1) / (L**3)	# Fixed fixed with uniform load
omega_nC1 = np.sqrt(k_ffC1 / mTotAvgC1)  # Natural frequency in rad/s
f_nC1 = omega_nC1 / (2 * np.pi)  # Convert to Hz
deltaF_corr1 = f_n0 - f_nC1
deltaF_corr_perc1 = perc(deltaF_corr1, f_n0)
print(f"Frequency level 0: {f_nC1:.2f}")
print(f"Frequency percentage decrease due to corrosion level 0: {deltaF_corr_perc1:.2f}%")
k_ffC2 = (384 * E0 * I_xxC2) / (L**3)	# Fixed fixed with uniform load
omega_nC2 = np.sqrt(k_ffC2 / mTotAvgC2)  # Natural frequency in rad/s
f_nC2 = omega_nC2 / (2 * np.pi)  # Convert to Hz
deltaF_corr2 = f_n0 - f_nC2
deltaF_corr_perc2 = perc(deltaF_corr2, f_n0)
print(f"Frequency level 1: {f_nC2:.2f}")
print(f"Frequency percentage decrease due to corrosion level 1: {deltaF_corr_perc2:.2f}%")
k_ffC3 = (384 * E0 * I_xxC3) / (L**3)	# Fixed fixed with uniform load
omega_nC3 = np.sqrt(k_ffC3 / mTotAvgC3)  # Natural frequency in rad/s
f_nC3 = omega_nC3 / (2 * np.pi)  # Convert to Hz
deltaF_corr3 = f_n0 - f_nC3
deltaF_corr_perc3 = perc(deltaF_corr3, f_n0)
print(f"Frequency level 2: {f_nC3:.2f}")
print(f"Frequency percentage decrease due to corrosion level 2: {deltaF_corr_perc3:.2f}%")

# %% [markdown]
# #### Simulated monitoring - 4 years - KM

# %% [markdown]
# ##### Generate k-m pairs for all datasets

# %%
# DATASET 1 - K and M (4 YEARS) - ONLY EOVs (no damage)
# k varies with T
# m varies with load
KM4yearsD1 = np.empty((len(timeSimulation)-1,2))
fN4years = []
for i in range(len(timeSimulation)-1):
	p_i = totLoad.iloc[i]
	k = (384 * E_EVs[i] * I_x) / (L**3)
	m = p_i/g
	KM4yearsD1[i,0] = k
	KM4yearsD1[i,1] = m
	omega_i = np.sqrt(k / m)
	f_i = omega_i / (2 * np.pi)
	fN4years.append(f_i)

# %%
# TIMESERIES FOR ALL OTHER DATASETs (18 months)
start_date2 = datetime(2021,7,1,0,0,0)
end_date2 = datetime(2023,1,1,0,0,0)
tHourly2 = pd.date_range(start = start_date2, end = end_date2, freq = ('{}{}'.format(intVal, offsetAlias)))
# erase feb 29 in 2020 and 2024
timeSimulation2 = tHourly2[~((tHourly2.month == 2) & (tHourly2.day == 29))]
daysMonitored2 = len(pd.Series(timeSimulation2.date).unique())
print(daysMonitored2)
indexDataset2Start = timeSimulation.get_loc(start_date2)
indexDataset2End = timeSimulation.get_loc(end_date2)
print("Datasets start at index", indexDataset2Start)
print("Datasets ends at index", indexDataset2End)
print("Lenghts of datasets", indexDataset2End - indexDataset2Start)
print("Lenghts of datasets in days", (indexDataset2End - indexDataset2Start)/24)

# %%
# GENERATE FVD INDICES
DFindices1 = indexDataset2Start
datesList = [datetime(2021,8,1,0,0,0), datetime(2021,9,1,0,0,0), datetime(2021,10,1,0,0,0), datetime(2021,11,1,0,0,0),
			datetime(2022,1,1,0,0,0), datetime(2022,2,1,0,0,0), datetime(2022,3,1,0,0,0), datetime(2022,4,1,0,0,0),
			datetime(2022,5,1,0,0,0), datetime(2022,6,1,0,0,0), datetime(2022,7,1,0,0,0), datetime(2022,8,1,0,0,0), 
			datetime(2022,9,1,0,0,0), datetime(2022,1,1,0,0,0), datetime(2022,1,1,0,0,0), datetime(2022,1,1,0,0,0)]

isFirstDay = timeSimulation.is_month_start
isMidday = timeSimulation.time == pd.Timestamp('00:00:00').time()
mask = isFirstDay & isMidday
firstDayMask = timeSimulation[mask]
#DFindices2 = [i for i in firstDayIndices if i >= indexDataset2Start]
firstDayIndices = [timeSimulation.get_loc(firstDayMask[i]) for i in range(len(firstDayMask)) if firstDayMask[i]]
DFindices2 = [i for i in firstDayIndices if i >= indexDataset2Start and i <= indexDataset2End]
print(DFindices2)

DFindices3 = DFindices2[::3]
DFindices3 = DFindices3[:-1]
print(DFindices3)

# %%
# PLOT FN D1
plt.rcParams['text.usetex'] = True
plt.rcParams['figure.dpi'] = 600
plt.rcParams['font.size'] = 16
plt.figure(figsize = (16,3.5))
fig, ax = plt.subplots(1, 1, figsize = (16, 3.5))
plt.subplot(1, 1, 1)
plt.scatter(timeSimulation[:-1],fN4years, color = "black", s = 0.1)
#plt.axvline(x = timeSimulation[DFindices1], color = 'r', linewidth = 1)
plt.xlim(timePlot[0], end_datePlot)
plt.xlabel('Years', fontsize = 18)
plt.ylabel('f [Hz]', fontsize = 18)
plt.title('Analytic natural frequency D1', fontsize = 20, pad = 10)
ax.xaxis.set_major_locator(mdates.YearLocator(base = 1))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.autoscale_view()
ax.tick_params(which='major', direction='in', length = 10, labelsize = 18, pad = 10)  # Adjust major tick size
ax.tick_params(which='minor', direction='in', length = 5, pad = 10)  # Minor ticks are smaller
plt.grid(True)
plt.show()

# %%
# SAVE KM TO TXT D1
fileName = inputFolder + "/datasets/1_km_UD.txt"
np.savetxt(fileName, KM4yearsD1[:indexDataset2End,:], fmt='%.18e', delimiter = "\t")

# %%
# DATASET 2.1 - K and M (4 YEARS) - EOVs + FVD
# create labels for DF
labelDF1 = np.empty((timeSteps))
labelDF1[:DFindices1] = 0
labelDF1[DFindices1:] = 1
# decrease stiffness in dataframe
KM4yearsDF21 = KM4yearsD1.copy() # here k varies with T and m with load
KM4yearsDF21[DFindices1:,0] = KM4yearsDF21[DFindices1:,0] * (1 - (stepDF1))

fN4yearsD21 = []
for i in range(len(timeSimulation)-1):
	k = KM4yearsDF21[i,0]
	m = KM4yearsDF21[i,1]
	omega_i = np.sqrt(k / m)
	f_i = omega_i / (2 * np.pi)
	fN4yearsD21.append(f_i)

# %%
# PLOT FN D2.1
plt.rcParams['text.usetex'] = True
plt.rcParams['figure.dpi'] = 600
plt.rcParams['font.size'] = 16
plt.figure(figsize = (16,3.5))
fig, ax = plt.subplots(1, 1, figsize = (16, 3.5))
plt.subplot(1, 1, 1)
plt.scatter(timeSimulation[:-1],fN4years, color = "grey", s = 0.1, alpha = 0.6)
plt.scatter(timeSimulation[:DFindices1],fN4yearsD21[:DFindices1], color = "black", s = 0.1)
plt.scatter(timeSimulation[DFindices1:-1],fN4yearsD21[DFindices1:], color = "red", s = 0.1)
plt.axvline(x = timeSimulation[DFindices1], color = 'r', linewidth = 1)
plt.xlim(timePlot[0], end_datePlot)
plt.xlabel('Years', fontsize = 18)
plt.ylabel('f [Hz]', fontsize = 18)
plt.title('Analytic natural frequency D21', fontsize = 20, pad = 10)
ax.xaxis.set_major_locator(mdates.YearLocator(base = 1))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.autoscale_view()
ax.tick_params(which='major', direction='in', length = 10, labelsize = 18, pad = 10)  # Adjust major tick size
ax.tick_params(which='minor', direction='in', length = 5, pad = 10)  # Minor ticks are smaller
plt.grid(True)
plt.show()

# %%
# SAVE KM TO TXT D21
fileName = inputFolder + "/datasets/2_km_D21.txt"
np.savetxt(fileName, KM4yearsDF21[indexDataset2Start:indexDataset2End,:], fmt='%.18e', delimiter = "\t")

# %%
# DATASET 2.2 - K and M (4 YEARS) - EOVs + FVD
labelDF2i = np.empty((timeSteps))
labelDF2i[:DFindices2[0]] = 0
labelDF2i[DFindices2[0]:] = 1
# decrease stiffness in dataframe
KM4yearsDF22 = KM4yearsD1.copy() # here k varies with T and m with load
for i in range(len(DFindices2)):
	KM4yearsDF22[DFindices2[i]:,0] = KM4yearsDF22[DFindices2[i]:,0] * (1 - (stepDF2))

fN4yearsD22 = []
for i in range(len(timeSimulation)-1):
	k = KM4yearsDF22[i,0]
	m = KM4yearsDF22[i,1]
	omega_i = np.sqrt(k / m)
	f_i = omega_i / (2 * np.pi)
	fN4yearsD22.append(f_i)

# %%
# PLOT FN D2.2
plt.rcParams['text.usetex'] = True
plt.rcParams['figure.dpi'] = 600
plt.rcParams['font.size'] = 16
plt.figure(figsize = (16,3.5))
fig, ax = plt.subplots(1, 1, figsize = (16, 3.5))
plt.subplot(1, 1, 1)
plt.scatter(timeSimulation[:-1],fN4years, color = "grey", s = 0.1, alpha = 0.6)
plt.scatter(timeSimulation[:DFindices1],fN4yearsD22[:DFindices1], color = "black", s = 0.1)
plt.scatter(timeSimulation[DFindices1:-1],fN4yearsD22[DFindices1:], color = "red", s = 0.1)
for i in range(len(DFindices2)):
	plt.axvline(x = timeSimulation[DFindices2[i]], color = 'r', linewidth = 1)
plt.xlim(timePlot[0], end_datePlot)
plt.xlabel('Years', fontsize = 18)
plt.ylabel('f [Hz]', fontsize = 18)
plt.title('Analytic natural frequency D22', fontsize = 20, pad = 10)
ax.xaxis.set_major_locator(mdates.YearLocator(base = 1))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.autoscale_view()
ax.tick_params(which='major', direction='in', length = 10, labelsize = 18, pad = 10)  # Adjust major tick size
ax.tick_params(which='minor', direction='in', length = 5, pad = 10)  # Minor ticks are smaller
plt.grid(True)
plt.show()

# %%
# SAVE KM TO TXT D22
fileName = inputFolder + "/datasets/3_km_D22.txt"
np.savetxt(fileName, KM4yearsDF22[indexDataset2Start:indexDataset2End,:], fmt='%.18e', delimiter = "\t")

# %%
# DATASET 2.3 - K and M (4 YEARS) - EOVs + FVD
labelDF3 = np.empty((timeSteps))
labelDF3[:DFindices3[0]] = 0
labelDF3[DFindices3[0]:] = 1
stepDF3 = [0.01,0.02,0.04,0.08,0.16,0.32]
# decrease stiffness in dataframe
KM4yearsDF23 = KM4yearsD1.copy() # here k varies with T and m with load
for i in range(len(DFindices3)):
	KM4yearsDF23[DFindices3[i]:,0] = KM4yearsDF23[DFindices3[i]:,0] * (1 - (stepDF3[i]))

fN4yearsD23 = []
for i in range(len(timeSimulation)-1):
	k = KM4yearsDF23[i,0]
	m = KM4yearsDF23[i,1]
	omega_i = np.sqrt(k / m)
	f_i = omega_i / (2 * np.pi)
	fN4yearsD23.append(f_i)

# %%
# PLOT FN D2.3
plt.rcParams['text.usetex'] = True
plt.rcParams['figure.dpi'] = 600
plt.rcParams['font.size'] = 16
plt.figure(figsize = (16,3.5))
fig, ax = plt.subplots(1, 1, figsize = (16, 3.5))
plt.subplot(1, 1, 1)
plt.scatter(timeSimulation[:-1],fN4years, color = "grey", s = 0.1, alpha = 0.6)
plt.scatter(timeSimulation[:DFindices1],fN4yearsD23[:DFindices1], color = "black", s = 0.1)
plt.scatter(timeSimulation[DFindices1:-1],fN4yearsD23[DFindices1:], color = "red", s = 0.1)
for i in range(len(DFindices3)):
	plt.axvline(x = timeSimulation[DFindices3[i]], color = 'r', linewidth = 1)
plt.xlim(timePlot[0], end_datePlot)
plt.xlabel('Years', fontsize = 18)
plt.ylabel('f [Hz]', fontsize = 18)
plt.title('Analytic natural frequency D23', fontsize = 20, pad = 10)
ax.xaxis.set_major_locator(mdates.YearLocator(base = 1))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.autoscale_view()
ax.tick_params(which='major', direction='in', length = 10, labelsize = 18, pad = 10)  # Adjust major tick size
ax.tick_params(which='minor', direction='in', length = 5, pad = 10)  # Minor ticks are smaller
plt.grid(True)
plt.show()

# %%
# SAVE KM TO TXT D23
fileName = inputFolder + "/datasets/4_km_D23.txt"
np.savetxt(fileName, KM4yearsDF23[indexDataset2Start:indexDataset2End,:], fmt='%.18e', delimiter = "\t")

# %%
# DATASET 3.1 - K and M (4 YEARS) - EOVs + SVD
indexStartCorr = indexDataset2Start
labelDS = np.empty((timeSteps))
labelDS[:indexStartCorr] = 0
labelDS[indexStartCorr:] = 1
KM4yearsDS1 = KM4yearsD1.copy() # here k varies with T and m with load
corrodedTime = len(tHourly2)
for i in range(corrodedTime):
	KM4yearsDS1[indexStartCorr+i:,0] = KM4yearsDS1[indexStartCorr+i:,0] * (1 - ((kPercCorrosion1*1.5)/100/corrodedTime))
	KM4yearsDS1[indexStartCorr+i:,1] = KM4yearsDS1[indexStartCorr+i:,1] * (1 - ((mPercCorrosion1*1.5)/100/corrodedTime))

fN4yearsDS1 = []
for i in range(len(timeSimulation)-1):
	k = KM4yearsDS1[i,0]
	m = KM4yearsDS1[i,1]
	omega_i = np.sqrt(k / m)
	f_i = omega_i / (2 * np.pi)
	fN4yearsDS1.append(f_i)

# %%
# PLOT FN D3.1
plt.rcParams['text.usetex'] = True
plt.rcParams['figure.dpi'] = 600
plt.rcParams['font.size'] = 16
plt.figure(figsize = (16,3.5))
fig, ax = plt.subplots(1, 1, figsize = (16, 3.5))
plt.subplot(1, 1, 1)
plt.scatter(timeSimulation[:-1],fN4years, color = "grey", s = 0.1, alpha = 0.6)
plt.scatter(timeSimulation[:DFindices1],fN4yearsDS1[:DFindices1], color = "black", s = 0.1)
plt.scatter(timeSimulation[DFindices1:-1],fN4yearsDS1[DFindices1:], color = "red", s = 0.1)
plt.axvline(x = timeSimulation[DFindices1], color = 'r', linewidth = 1)
plt.xlim(timePlot[0], end_datePlot)
plt.xlabel('Years', fontsize = 18)
plt.ylabel('f [Hz]', fontsize = 18)
plt.title('Analytic natural frequency D31', fontsize = 20, pad = 10)
ax.xaxis.set_major_locator(mdates.YearLocator(base = 1))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.autoscale_view()
ax.tick_params(which='major', direction='in', length = 10, labelsize = 18, pad = 10)  # Adjust major tick size
ax.tick_params(which='minor', direction='in', length = 5, pad = 10)  # Minor ticks are smaller
plt.grid(True)
plt.show()

# %%
# SAVE KM TO TXT D31
fileName = inputFolder + "/datasets/5_km_D31.txt"
np.savetxt(fileName, KM4yearsDS1[indexDataset2Start:indexDataset2End,:], fmt='%.18e', delimiter = "\t")

# %%
# DATASET 3.2 - K and M (4 YEARS) - EOVs + SVD
KM4yearsDS2 = KM4yearsD1.copy() # here k varies with T and m with load
corrodedTime = len(tHourly2)
for i in range(len(tHourly2)):
	KM4yearsDS2[indexStartCorr+i:,0] = KM4yearsDS2[indexStartCorr+i:,0] * (1 - (((kPercCorrosion2*1.5)/100)/corrodedTime))
	KM4yearsDS2[indexStartCorr+i:,1] = KM4yearsDS2[indexStartCorr+i:,1] * (1 - (((mPercCorrosion2*1.5)/100)/corrodedTime))

fN4yearsDS2 = []
for i in range(len(timeSimulation)-1):
	k = KM4yearsDS2[i,0]
	m = KM4yearsDS2[i,1]
	omega_i = np.sqrt(k / m)
	f_i = omega_i / (2 * np.pi)
	fN4yearsDS2.append(f_i)

# %%
# PLOT FN D3.2
plt.rcParams['text.usetex'] = True
plt.rcParams['figure.dpi'] = 600
plt.rcParams['font.size'] = 16
plt.figure(figsize = (16,3.5))
fig, ax = plt.subplots(1, 1, figsize = (16, 3.5))
plt.subplot(1, 1, 1)
plt.scatter(timeSimulation[:-1],fN4years, color = "grey", s = 0.1, alpha = 0.6)
plt.scatter(timeSimulation[:DFindices1],fN4yearsDS2[:DFindices1], color = "black", s = 0.1)
plt.scatter(timeSimulation[DFindices1:-1],fN4yearsDS2[DFindices1:], color = "red", s = 0.1)
plt.axvline(x = timeSimulation[DFindices1], color = 'r', linewidth = 1)
plt.xlim(timePlot[0], end_datePlot)
plt.xlabel('Years', fontsize = 18)
plt.ylabel('f [Hz]', fontsize = 18)
plt.title('Analytic natural frequency D32', fontsize = 20, pad = 10)
ax.xaxis.set_major_locator(mdates.YearLocator(base = 1))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.autoscale_view()
ax.tick_params(which='major', direction='in', length = 10, labelsize = 18, pad = 10)  # Adjust major tick size
ax.tick_params(which='minor', direction='in', length = 5, pad = 10)  # Minor ticks are smaller
plt.grid(True)
plt.show()

# %%
# SAVE KM TO TXT D32
fileName = inputFolder + "/datasets/6_km_D32.txt"
np.savetxt(fileName, KM4yearsDS2[indexDataset2Start:indexDataset2End,:], fmt='%.18e', delimiter = "\t")

# %%
# DATASET 3.3 - K and M (4 YEARS) - EOVs + SVD
KM4yearsDS3 = KM4yearsD1.copy() # here k varies with T and m with load
corrodedTime = len(tHourly2)
for i in range(len(tHourly2)):
	KM4yearsDS3[indexStartCorr+i:,0] = KM4yearsDS3[indexStartCorr+i:,0] * (1 - (((kPercCorrosion3*1.5)/100)/corrodedTime))
	KM4yearsDS3[indexStartCorr+i:,1] = KM4yearsDS3[indexStartCorr+i:,1] * (1 - (((mPercCorrosion3*1.5)/100)/corrodedTime))

fN4yearsDS3 = []
for i in range(len(timeSimulation)-1):
	k = KM4yearsDS3[i,0]
	m = KM4yearsDS3[i,1]
	omega_i = np.sqrt(k / m)
	f_i = omega_i / (2 * np.pi)
	fN4yearsDS3.append(f_i)

# %%
# PLOT FN D3.3
plt.rcParams['text.usetex'] = True
plt.rcParams['figure.dpi'] = 600
plt.rcParams['font.size'] = 16
plt.figure(figsize = (16,3.5))
fig, ax = plt.subplots(1, 1, figsize = (16, 3.5))
plt.subplot(1, 1, 1)
plt.scatter(timeSimulation[:-1],fN4years, color = "grey", s = 0.1, alpha = 0.6)
plt.scatter(timeSimulation[:DFindices1],fN4yearsDS3[:DFindices1], color = "black", s = 0.1)
plt.scatter(timeSimulation[DFindices1:-1],fN4yearsDS3[DFindices1:], color = "red", s = 0.1)
plt.axvline(x = timeSimulation[DFindices1], color = 'r', linewidth = 1)
plt.xlim(timePlot[0], end_datePlot)
plt.xlabel('Years', fontsize = 18)
plt.ylabel('f [Hz]', fontsize = 18)
plt.title('Analytic natural frequency D33', fontsize = 20, pad = 10)
ax.xaxis.set_major_locator(mdates.YearLocator(base = 1))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.autoscale_view()
ax.tick_params(which='major', direction='in', length = 10, labelsize = 18, pad = 10)  # Adjust major tick size
ax.tick_params(which='minor', direction='in', length = 5, pad = 10)  # Minor ticks are smaller
plt.grid(True)
plt.show()

# %%
# SAVE KM TO TXT D33
fileName = inputFolder + "/datasets/7_km_D33.txt"
np.savetxt(fileName, KM4yearsDS3[indexDataset2Start:indexDataset2End,:], fmt='%.18e', delimiter = "\t")

# %%
# DATASET 5
KM4yearsDFS5 = KM4yearsDF21.copy() # here k varies with T and m with load
corrodedTime = len(tHourly2)
for i in range(len(tHourly2)):
	KM4yearsDFS5[indexStartCorr+i:,0] = KM4yearsDFS5[indexStartCorr+i:,0] * (1 - (((kPercCorrosion2*1.5)/100)/corrodedTime))
	KM4yearsDFS5[indexStartCorr+i:,1] = KM4yearsDFS5[indexStartCorr+i:,1] * (1 - (((mPercCorrosion2*1.5)/100)/corrodedTime))

fN4yearsDFS5 = []
for i in range(len(timeSimulation)-1):
	k = KM4yearsDFS5[i,0]
	m = KM4yearsDFS5[i,1]
	omega_i = np.sqrt(k / m)
	f_i = omega_i / (2 * np.pi)
	fN4yearsDFS5.append(f_i)


# %%
# PLOT FN D5
plt.rcParams['text.usetex'] = True
plt.rcParams['figure.dpi'] = 600
plt.rcParams['font.size'] = 16
plt.figure(figsize = (16,3.5))
fig, ax = plt.subplots(1, 1, figsize = (16, 3.5))
plt.subplot(1, 1, 1)
plt.scatter(timeSimulation[:-1],fN4years, color = "grey", s = 0.1, alpha = 0.6)
plt.scatter(timeSimulation[:DFindices1],fN4yearsDFS5[:DFindices1], color = "black", s = 0.1)
plt.scatter(timeSimulation[DFindices1:-1],fN4yearsDFS5[DFindices1:], color = "red", s = 0.1)
plt.axvline(x = timeSimulation[DFindices1], color = 'r', linewidth = 1)
plt.xlim(timePlot[0], end_datePlot)
plt.xlabel('Years', fontsize = 18)
plt.ylabel('f [Hz]', fontsize = 18)
plt.title('Analytic natural frequency D5', fontsize = 20, pad = 10)
ax.xaxis.set_major_locator(mdates.YearLocator(base = 1))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.autoscale_view()
ax.tick_params(which='major', direction='in', length = 10, labelsize = 18, pad = 10)  # Adjust major tick size
ax.tick_params(which='minor', direction='in', length = 5, pad = 10)  # Minor ticks are smaller
plt.grid(True)
plt.show()

# %%
# SAVE KM TO TXT D5
fileName = outputFolder + "/datasets/8_km_D5.txt"
np.savetxt(fileName, KM4yearsDFS5[indexDataset2Start:indexDataset2End,:], fmt='%.18e', delimiter = "\t")

# %% [markdown]
# ##### Calculate all deflection

# %%
# DEFLECTION 4 YEARS UNDAMAGED D1
def deltaFF_KM(k, m):
	# everything is in kg, m, s (N)
	# fixed beam with point load (Euler Bernoulli)
	P = m * g	# point load [N]
	delta = P / k * 1000 # [mm]
	return delta

resultsSt4years = pd.DataFrame()
# generate state space solutions for extreme conditions
for i in range(len(KM4yearsD1)):
	k, m = KM4yearsD1[i,0], KM4yearsD1[i,1]
	delta = deltaFF_KM(k, m)
	resultsSt4years.loc[i, 'D1'] = delta

# %%
# DEFLECTION FOR ALL OTHER DATASETS
for i in range(len(KM4yearsDF21)):
	k, m = KM4yearsDF21[i,0], KM4yearsDF21[i,1]
	delta = deltaFF_KM(k, m)
	resultsSt4years.loc[i, 'D21'] = delta
	k, m = KM4yearsDF22[i,0], KM4yearsDF22[i,1]
	delta = deltaFF_KM(k, m)
	resultsSt4years.loc[i, 'D22'] = delta
	k, m = KM4yearsDF23[i,0], KM4yearsDF23[i,1]
	delta = deltaFF_KM(k, m)
	resultsSt4years.loc[i, 'D23'] = delta
	k, m = KM4yearsDS1[i,0], KM4yearsDS1[i,1]
	delta = deltaFF_KM(k, m)
	resultsSt4years.loc[i, 'D31'] = delta
	k, m = KM4yearsDS2[i,0], KM4yearsDS2[i,1]
	delta = deltaFF_KM(k, m)
	resultsSt4years.loc[i, 'D32'] = delta
	k, m = KM4yearsDS3[i,0], KM4yearsDS3[i,1]
	delta = deltaFF_KM(k, m)
	resultsSt4years.loc[i, 'D33'] = delta
	k, m = KM4yearsDFS5[i,0], KM4yearsDFS5[i,1]
	delta = deltaFF_KM(k, m)
	resultsSt4years.loc[i, 'D5'] = delta

pd.set_option('display.precision', 3)

resultsSt4years.tail()

# %%
# SAVE ALL DEFLECTIONS TO FILE
fileName = outputFolder + "/deflection/1_deflection_D1-5.txt"
resultsSt3years = resultsSt4years.loc[:indexDataset2End-1,:].copy()
np.savetxt(fileName, resultsSt3years, fmt='%.18e', delimiter = "\t")


