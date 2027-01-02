# Cosmology Functions
import numpy as np
from scipy.integrate import simpson
from constants import (
    SPEED_OF_LIGHT,
    F_LAMBDA_0,
    INTEGRATION_STEPS
)

def approximate_comoving_distance(redshifts: np.ndarray, H0_SI: float) -> np.ndarray:
    """Calculate the approximate comoving distance for small redshifts (z < 0.1).
    
    :param redshifts: redshift.
    :param H0_SI: Hubble parameter in SI units.
    :returns: approximate comoving distance in cm.
    """
    return (SPEED_OF_LIGHT / H0_SI) * redshifts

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

def approximate_magnitude(redshifts: np.ndarray, luminosity: float, H0_SI: float) -> np.ndarray:
    """Calculate the approximate apparent magnitude for small redshifts (z < 0.1).
    
    :param redshifts: redshift.
    :param luminosity: luminosity in erg/s/Å.
    :param H0_SI: Hubble parameter in SI units.
    :returns: approximate apparent magnitude.
    """
    distances = approximate_comoving_distance(redshifts, H0_SI)
    return magnitude_from_distance(
        redshifts, distances, luminosity
    )