# fitting routines and statistical functions
import numpy as np
from scipy.optimize import curve_fit
from dataclasses import dataclass
from data_loader import SupernovaData
from cosmology import (
    approximate_magnitude, 
    cosmological_magnitude
)

@dataclass
class FitResult:
    value: float
    uncertainty: float
    chi2: float
    reduced_chi2: float
    unit: str

    def display(self, name: str = "Fit Result") -> None:
        """Display the fit result"""
        result = f"{self.value:.4f}"
        error = f"{self.uncertainty:.4f}"
        if(self.value>1e6 or self.value<1e-6):
            result = f"{self.value:.4e}"
            error = f"{self.uncertainty:.4e}"

        print(f"{name}: {result} ± {error} {self.unit}")
        print(f"Chi-squared: {self.chi2:.4f}")
        print(f"Reduced Chi-squared: {self.reduced_chi2:.4f}")

def chi_squared(observed: np.ndarray, expected: np.ndarray, errors: np.ndarray) -> float:
    """Calculate the chi-squared statistic.
    
    :param observed: observed values.
    :param expected: expected values from the model.
    :param errors: uncertainties in the observed values.
    :returns: chi-squared statistic.
    """
    return np.sum(((observed - expected) / errors) ** 2)

def reduced_chi_squared(chi2: float, num_data_points: int, num_parameters: int) -> float:
    """Calculate the reduced chi-squared statistic.
    
    :param chi2: chi-squared statistic.
    :param num_data_points: number of data points.
    :param num_parameters: number of fitted parameters.
    :returns: reduced chi-squared statistic.
    """
    dof = num_data_points - num_parameters
    if dof <= 0:
        raise ValueError("Degrees of freedom must be positive.")
    return chi2 / dof

def fit_peak_luminosity(data: SupernovaData) -> FitResult:
    """Fit the luminosity of supernova data using a cosmological model.
    
    :param data: SupernovaData object containing redshifts, magnitudes, and errors.
    :returns: FitResult object containing fitted luminosity and statistics.
    """
    def model(redshifts, luminosity):
        """Model function for curve fitting."""
        return approximate_magnitude(redshifts, luminosity)

    # Perform curve fitting
    bounds = (1e30, np.inf)  # ensure parameters are positive
    initial_guess = [3e40]
    popt, pcov = curve_fit(
        model, 
        data.redshifts, 
        data.magnitudes, 
        sigma=data.errors, 
        bounds=bounds, 
        p0=initial_guess
    )
    fitted_luminosity = popt[0]
    uncertainty = np.sqrt(np.diag(pcov))[0]

    # Calculate chi-squared and reduced chi-squared
    expected_magnitudes = model(data.redshifts, fitted_luminosity)
    chi2 = chi_squared(data.magnitudes, expected_magnitudes, data.errors)
    reduced_chi2 = reduced_chi_squared(chi2, len(data), 1)

    return FitResult(
        fitted_luminosity, 
        uncertainty, 
        chi2, 
        reduced_chi2, 
        "erg/s/Å"
    )

def fit_omega_lambda(data: SupernovaData, luminosity: float) -> FitResult:
    """Fit the dark energy density parameter (omega_Lambda) of supernova data using a cosmological model.
    
    :param data: SupernovaData object containing redshifts, magnitudes, and errors.
    :param luminosity: fixed luminosity in erg/s/Å.
    :returns: FitResult object containing fitted omega_Lambda and statistics.
    """
    def model(redshifts, omega_Lambda):
        """Model function for curve fitting."""
        return cosmological_magnitude(redshifts, omega_Lambda, luminosity)

    # Perform curve fitting
    bounds = (0, 1)  # omega_Lambda should be between 0 and 1
    initial_guess = [0.5]
    popt, pcov = curve_fit(
        model, 
        data.redshifts, 
        data.magnitudes, 
        sigma=data.errors, 
        bounds=bounds, 
        p0=initial_guess
    )
    fitted_omega_lambda = popt[0]
    uncertainty = np.sqrt(np.diag(pcov))[0]

    # Calculate chi-squared and reduced chi-squared
    expected_magnitudes = model(data.redshifts, fitted_omega_lambda)
    chi2 = chi_squared(data.magnitudes, expected_magnitudes, data.errors)
    reduced_chi2 = reduced_chi_squared(chi2, len(data), 1)

    return FitResult(
        fitted_omega_lambda, 
        uncertainty, 
        chi2, 
        reduced_chi2, 
        "(dimensionless)"
    )

def scan_omega_lambda_chi2(data: SupernovaData, luminosity: float, n_samples=501) -> tuple[np.ndarray, np.ndarray]:
    """Scan the chi-squared values for a range of omega_Lambda values.
    
    :param data: SupernovaData object containing redshifts, magnitudes, and errors.
    :param luminosity: fixed luminosity in erg/s/Å.
    :param n_samples: number of samples to scan.
    :returns: tuple of (omega_Lambda values, chi-squared values).
    """
    omega_lambdas = np.linspace(0, 1, n_samples)

    chi2_values = np.array([
        chi_squared(
            data.magnitudes,
            cosmological_magnitude(
                data.redshifts, omega, luminosity
            ),
            data.errors,
        )
        for omega in omega_lambdas
    ])

    return omega_lambdas, np.array(chi2_values)

def confidence_interval(omega_lambdas: np.ndarray, chi2_values: np.ndarray, confidence_level=0.68) -> tuple[float, float]:
    """Calculate the confidence interval for omega_Lambda based on chi-squared values.
    
    :param omega_lambdas: array of omega_Lambda values.
    :param chi2_values: array of chi-squared values corresponding to omega_Lambda values.
    :param confidence_level: desired confidence level (default is 68%).
    :returns: tuple of (lower_bound, upper_bound) for the confidence interval.
    """
    min_chi2 = np.min(chi2_values)
    delta_chi2 = 1.0  # for 1 parameter at 68% confidence level

    # Find indices where chi-squared is within the desired range
    within_confidence = np.where(chi2_values <= min_chi2 + delta_chi2)[0]

    if len(within_confidence) == 0:
        raise ValueError("No values found within the specified confidence level.")

    lower_bound = omega_lambdas[within_confidence[0]]
    upper_bound = omega_lambdas[within_confidence[-1]]

    return lower_bound, upper_bound