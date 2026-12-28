# main for milestone project
from pathlib import Path
import matplotlib.pyplot as plt
from data_loader import load_data
from constants import SMALL_Z_THRESHOLD
from fitting import (
    fit_peak_luminosity, 
    fit_omega_lambda,
    scan_omega_lambda_chi2,
    confidence_interval
)
from plotting import (
    plot_approximation,
    plot_combined,
    plot_chi2
)

IS_PANTHEON = False  # Set to True if using Pantheon dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / ("sn_data.txt" if not IS_PANTHEON else "Pantheon+SH0ES.dat")
FIGURE_DIR = BASE_DIR / ("figures" if not IS_PANTHEON else "figures_pantheon")

def main():
    FIGURE_DIR.mkdir(exist_ok=True)

    # Load the supernova data
    data = load_data(DATA_PATH, IS_PANTHEON)
    small_z_data = data.subset(
        data.redshifts < SMALL_Z_THRESHOLD
    )

    # Fit the peak luminosity using the small redshift data
    fitted_luminosity = fit_peak_luminosity(small_z_data)
    fitted_luminosity.display("Peak Luminosity")

    # Fit the dark energy density parameter (omega_Lambda) using the full dataset
    fitted_omega_lambda = fit_omega_lambda(
        data, fitted_luminosity.value
    )
    fitted_omega_lambda.display("Dark Energy Density")

    # Calculate and display the confidence interval for omega_Lambda
    omega_grid, chi2_values = scan_omega_lambda_chi2(
        data, fitted_luminosity.value
    )
    interval = confidence_interval(omega_grid, chi2_values)
    print(f"Confidence interval: {interval[0]:.4f} to {interval[1]:.4f}")

    # Plots
    plot_approximation(
        small_z_data, fitted_luminosity.value, FIGURE_DIR, "small_z_approximation.png"
    )  # small z approx.
    plot_combined(
        data, fitted_luminosity.value, fitted_omega_lambda.value, FIGURE_DIR, "combined_plot.png"
    )  # model comparison
    plot_chi2(
        omega_grid, chi2_values, interval, FIGURE_DIR, "chi_squared_plot.png"
    )  # chi-squared plot

    plt.show()

if __name__ == "__main__":
    main()