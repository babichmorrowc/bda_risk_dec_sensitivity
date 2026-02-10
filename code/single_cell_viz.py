# Code to demonstrate BDA within a single cell
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm, LogNorm
import cartopy.crs as ccrs
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import safepython.plot_functions as pf 
from netCDF4 import Dataset
from matplotlib.ticker import FuncFormatter

# Function to convert to millions
def millions(x, pos):
    'The two args are the value and tick position'
    return '%1.1fM' % (x * 1e-6)
formatter = FuncFormatter(millions)

os.chdir("./code")
from bda_functions import *
from plotting_functions import *

# Index of the cell of interest
cell_idx = 43
# Exeter: 43
# Bristol: 227
# Plot for sanity check:
plot_index(cell_idx)
plt.show()

# Set default parameters
# Set values of climate parameters to be held constant
data_source = "UKCP_BC"
warming_level = "2deg"
ssp = "2"
vp1 = "54.5"
vp2 = "-4.1"

EAI_array = get_EAI('../data/', data_source, warming_level, ssp, vp1, vp2)
Exp_array = get_Exp('../data/', ssp, 2041)

ind, lat, lon = get_ind_lat_lon(Exp_array,
                       '../data/', data_source, warming_level, ssp, vp1, vp2)

# Plot risk in the location
EAI = EAI_array[ind[0][cell_idx], ind[1][cell_idx],:]
risk = 10**EAI - 1

# Plot histogram of bristol risk
plt.hist(risk, bins=50)
plt.xlabel('Days of physical work lost per year')
plt.ylabel('Frequency')
plt.title('Expected annual impact in Exeter')

plt.show(block=True)

# Set decision-related parameters to be held constant
# Cost per day and cost vs. meeting objectives weight
cost_per_day = 200
c_weight_cost = 0.8 
cweights = [c_weight_cost,1-c_weight_cost]

dec_attributes = np.array([[0, 0, 5],
                           [250, 0.4, 6],
                           [600, 0.8, 4]])

# Find decision in the cell of interest
opt_dec, exp_util, ut_scores, cost = decision_single_cell_jit(ind = ind,
                                        index = cell_idx,
                                        EAI = EAI_array,
                                        Exp = Exp_array,
                                        nd = 3,
                                        decision_inputs = dec_attributes,
                                        cost_per_day = cost_per_day,
                                        cweights = cweights)
print('Optimal decision in location: ', opt_dec)

# Histograms of financial cost for the 3 decisions
plt.hist(cost[0,:], bins=50, alpha=0.5, color='grey', label='Do nothing')
plt.hist(cost[1,:], bins=50, alpha=0.5, color='lawngreen', label='Modify working hours')
plt.hist(cost[2,:], bins=50, alpha=0.5, color='magenta', label='Buy cooling equipment')

plt.gca().xaxis.set_major_formatter(formatter)  # Apply the formatter

plt.xlabel('Cost (in millions of £)')
plt.ylabel('Frequency')
plt.title('Cost')
plt.legend()
# plt.savefig(
    #    plot_out_dir + 'bristol_loss.png', dpi=500)
plt.show()

# Histograms of nonfinancial loss for the 3 decisions
# Histogram of 10 - final entry in dec_attributes for 3 decisions (1000 reps)
s_vals = dec_attributes[:, -1]  # Extract final column: [5, 6, 4]
nonfin_loss = 10 - s_vals     # Calculate 10 - final entries: [5, 4, 6]

# Create histogram with each decision in a different color
plt.figure(figsize=(10, 6))
colors = ['grey', 'lawngreen', 'magenta']
labels = ['Do nothing', 'Modify working hours', 'Buy cooling equipment']

for i in range(3):
    y_vals = np.full(1000, nonfin_loss[i])
    plt.hist(y_vals, bins=1, color=colors[i], label=labels[i], alpha=0.7, edgecolor='black', width=0.1)
    plt.xlim(0,10)

plt.xlabel('Nonfinancial loss')
plt.ylabel('Frequency')
plt.title('Nonfinancial loss')
plt.legend()
plt.show()

# Histograms of utility for the 3 decisions
plt.hist(ut_scores[0,:], bins=50, color='grey', alpha=0.5, label='Do nothing')
plt.hist(ut_scores[1,:], bins=50, color='lawngreen', alpha=0.5, label='Modify working hours')
plt.hist(ut_scores[2,:], bins=50, color='magenta', alpha=0.5, label='Buy cooling equipment')
plt.xlabel('Utility')
plt.ylabel('Frequency')
plt.title('Utility')
plt.legend()
plt.show()

# Add vertical lines for expected utility
plt.hist(ut_scores[0,:], bins=50, color='grey', alpha=0.5, label='Do nothing')
plt.hist(ut_scores[1,:], bins=50, color='lawngreen', alpha=0.5, label='Modify working hours')
plt.hist(ut_scores[2,:], bins=50, color='magenta', alpha=0.5, label='Buy cooling equipment')
plt.axvline(x=exp_util[0], color='grey', linestyle='dashed', linewidth=1)
plt.axvline(x=exp_util[1], color='lawngreen', linestyle='dashed', linewidth=1)
plt.axvline(x=exp_util[2], color='magenta', linestyle='dashed', linewidth=1)
plt.xlabel('Utility')
plt.ylabel('Frequency')
plt.title('Expected utility of each decision')
plt.legend()
plt.show()