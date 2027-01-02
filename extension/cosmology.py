# Cosmology Functions
from dataclasses import dataclass

import numpy as np
from scipy.integrate import simpson
from constants import (
    SPEED_OF_LIGHT,
    F_LAMBDA_0,
    INTEGRATION_STEPS
)

@dataclass
class CosmologyParameters:
    """Class to hold cosmological parameters."""
    H0_SI: float  # Hubble parameter in SI units
    luminosity: float  # Luminosity in erg/s/Å
    omega_Lambda=0  # Density parameter for dark energy
    omega_m=0  # Density parameter for matter
    def return_tuple(self):
        """Return the parameters as a tuple (only H0_SI and luminosity)."""
        return (self.H0_SI, self.luminosity)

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
            fluxes = luminosity / (
                    4 * np.pi * distances ** 2 * (1+redshifts)**2
            )
            return -2.5 * np.log10(fluxes / F_LAMBDA_0)
    except FloatingPointError:
        raise ValueError("Encountered invalid values in magnitude calculation. Check distances and luminosity.")

def approximate_magnitude(redshifts: np.ndarray, params: CosmologyParameters) -> np.ndarray:
    """Calculate the approximate apparent magnitude for small redshifts (z < 0.1).
    
    :param redshifts: redshift.
    :param params: cosmological parameters.
    :returns: approximate apparent magnitude.
    """
    distances = approximate_comoving_distance(redshifts, params.H0_SI)
    return magnitude_from_distance(
        redshifts, distances, params.luminosity
    )