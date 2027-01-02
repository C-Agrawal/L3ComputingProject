# extension project
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import corner
import matplotlib.pyplot as plt
from data_loader import (
    load_data, SupernovaData
)
from fitting import run_mcmc
from constants import (
    SMALL_Z_THRESHOLD, KM_PER_MPC
)

IS_PANTHEON = True  # Set to True if using Pantheon dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / ("sn_data.txt" if not IS_PANTHEON else "Pantheon+SH0ES.dat")
FIGURE_DIR = BASE_DIR / ("figures" if not IS_PANTHEON else "figures_pantheon")

def main():
    FIGURE_DIR.mkdir(exist_ok=True)

    data = load_data(DATA_PATH, IS_PANTHEON)
    data = data.subset(data.redshifts < SMALL_Z_THRESHOLD)  # Use only small redshift data for fitting

    sampler = run_mcmc(data)
    samples = sampler.get_chain(discard=1000, flat=True)
    samples[:, 0] *= KM_PER_MPC  # Convert H0 from SI units to km/s/Mpc for plotting
    corner.corner(samples, labels=["H0_SI", "luminosity"])
    plt.savefig(FIGURE_DIR / "corner_plot.png")
    plt.show()

if __name__ == "__main__":
    main()
