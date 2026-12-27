# cosmological models and calculations
import numpy as np
from scipy.integrate import simpson
from constants import (
    SPEED_OF_LIGHT,
    H0_SI,
    F_LAMBDA_0,
    INTEGRATION_STEPS
)


def distance_intergrand(scale_factors: np.ndarray, omega_Lambda: float) -> np.ndarray:
    """Calculate integrand for the comoving distance integral. see (8.13), (8.14)
    
    :param scale_factors: scale factors.
    :param omega_Lambda: The density parameter for dark energy.
    :returns: integrand values.
    """
    omega_m = 1 - omega_Lambda
    operand = omega_m * scale_factors + omega_Lambda * scale_factors ** 4 + (1 - omega_m - omega_Lambda) * scale_factors ** 2
    try:
        with np.errstate(divide='raise', invalid='raise'):
            values = 1 / (np.sqrt(operand))
    except FloatingPointError:
        raise ValueError("Invalid values encountered in distance integrand calculation.")
    return values

def approximate_comoving_distance(redshifts: np.ndarray) -> np.ndarray:
    """Calculate the approximate comoving distance for small redshifts (z < 0.1).
    
    :param redshifts: redshift.
    :returns: approximate comoving distance in cm.
    """
    return (SPEED_OF_LIGHT / H0_SI) * redshifts

def comoving_distance(redshifts: np.ndarray, omega_Lambda: float) -> np.ndarray:
    """Calculate the comoving distance for a given redshift and dark energy density parameter.
    
    :param redshifts: redshift.
    :param omega_Lambda: The density parameter for dark energy.
    :returns: comoving distance in cm.
    """
    
    coeff = SPEED_OF_LIGHT / H0_SI
    scale_factors = 1 / (1 + redshifts)
    sample_points = np.linspace(scale_factors, 
                                1, 
                                INTEGRATION_STEPS, 
                                axis=-1
                                )
    integrand_values = distance_intergrand(sample_points, omega_Lambda)
    integrals = simpson(integrand_values, 
                        sample_points, 
                        axis=-1
                        )
    return coeff * integrals

def magnitude_from_distance(redshifts: np.ndarray, distances: np.ndarray, luminosity: float) -> np.ndarray:
    """Calculate the apparent magnitude from the comoving distance and luminosity.
    
    :param redshifts: redshift.
    :param distances: comoving distance in cm.
    :param luminosity: luminosity in erg/s/Å.
    :returns: apparent magnitude.
    """
    try:
        with np.errstate(divide='raise', invalid='raise'):
            fluxes = luminosity / (
                4 * np.pi * distances ** 2 * (1+redshifts)**2
            )
    except FloatingPointError:
        raise ValueError("Encountered invalid values in magnitude calculation. Check distances and luminosity.")
    fluxes = luminosity / (
        4 * np.pi * distances ** 2 * (1+redshifts)**2
    )

    return -2.5 * np.log10(fluxes / F_LAMBDA_0)

def approximate_magnitude(redshifts: np.ndarray, luminosity: float) -> np.ndarray:
    """Calculate the approximate apparent magnitude for small redshifts (z < 0.1).
    
    :param redshifts: redshift.
    :param luminosity: luminosity in erg/s/Å.
    :returns: approximate apparent magnitude.
    """
    distances = approximate_comoving_distance(redshifts)
    return magnitude_from_distance(
        redshifts, distances, luminosity
        )

def cosmological_magnitude(redshifts: np.ndarray, omega_Lambda: float, luminosity: float) -> np.ndarray:
    """Calculate the apparent magnitude for a given redshift, dark energy density parameter, and luminosity.
    
    :param redshifts: redshift.
    :param omega_Lambda: The density parameter for dark energy.
    :param luminosity: luminosity in erg/s/Å.
    :returns: apparent magnitude.
    """
    distances = comoving_distance(redshifts, omega_Lambda)
    return magnitude_from_distance(
        redshifts, distances, luminosity
        )