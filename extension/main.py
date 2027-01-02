# extension project
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from data_loader import (
    load_data, SupernovaData
)
from fitting import run_mcmc
import corner
import matplotlib.pyplot as plt

IS_PANTHEON = True  # Set to True if using Pantheon dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / ("sn_data.txt" if not IS_PANTHEON else "Pantheon+SH0ES.dat")
FIGURE_DIR = BASE_DIR / ("figures" if not IS_PANTHEON else "figures_pantheon")

def main():
    data = load_data(DATA_PATH, IS_PANTHEON)
    sampler = run_mcmc(data)
    samples = sampler.get_chain(discard=1000, flat=True)
    corner.corner(samples, labels=["H0_SI", "luminosity"])
    plt.savefig(FIGURE_DIR / "corner_plot.png")
    plt.show()

if __name__ == "__main__":
    main()
