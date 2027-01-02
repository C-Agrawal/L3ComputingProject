# Fitting Functions (a demonstration at the moment)
import emcee
import numpy as np
from cosmology import (
    approximate_magnitude,
    CosmologyParameters
)

def log_likelihood(
        redshifts: np.ndarray, magnitudes: np.ndarray, m_errs: np.ndarray, params: CosmologyParameters
    ) -> float:
    """Calculate the log-likelihood for the given parameters.
    
    :param redshifts: array of redshifts.
    :param magnitudes: array of observed magnitudes.
    :param m_errs: array of magnitude errors.
    :param params: CosmologyParameters object containing H0_SI and luminosity.
    :returns: log-likelihood value.
    """
    model_magnitudes = approximate_magnitude(redshifts, params)

    weighted_residuals = (magnitudes - model_magnitudes) / m_errs

    return -0.5 * np.sum(
        weighted_residuals ** 2 + np.log(2 * np.pi * m_errs ** 2)
    )

