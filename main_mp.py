# main for milestone project
from pathlib import Path

from data_loader import load_data
from constants import SMALL_Z_THRESHOLD
from fitting import (
    fit_peak_luminosity, 
    fit_omega_lambda,
    scan_omega_lambda_chi2,
    confidence_interval
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sn_data.txt"
FIGURE_DIR = BASE_DIR / "figures"

def main():
    FIGURE_DIR.mkdir(exist_ok=True)

    data = load_data(DATA_PATH)

    small_z_data = data.subset(
        data.redshifts < SMALL_Z_THRESHOLD
    )

    fitted_luminosity = fit_peak_luminosity(small_z_data)
    fitted_omega_lambda = fit_omega_lambda(
        data, fitted_luminosity.value
    )

    omega_grid, chi2_values = scan_omega_lambda_chi2(
        data, fitted_luminosity.value
    )
    interval = confidence_interval(omega_grid, chi2_values)

    print("Peak luminosity:", fitted_luminosity.value)
    print("Dark energy density:", fitted_omega_lambda.value)
    print("Confidence interval:", interval)

if __name__ == "__main__":
    main()

