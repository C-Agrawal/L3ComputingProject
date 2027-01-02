# Fitting Functions (approximations at the moment)
import emcee
import numpy as np
from cosmology import (
    approximate_magnitude,
    CosmologyParameters
)
from constants import(
    H0_PRIOR,
    LUMINOSITY_PRIOR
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

def log_prior(params: CosmologyParameters) -> float:
    """Calculate the log-prior for the given parameters.
    
    :param params: CosmologyParameters object containing H0_SI and luminosity.
    :returns: log-prior value.
    """
    log_prior_H0 = -0.5 * ((params.H0_SI - H0_PRIOR.mean) / H0_PRIOR.std_dev) ** 2
    log_prior_luminosity = -0.5 * ((params.luminosity - LUMINOSITY_PRIOR.mean) / LUMINOSITY_PRIOR.std_dev) ** 2

    return log_prior_H0 + log_prior_luminosity

def log_posterior(params: CosmologyParameters, redshifts: np.ndarray, magnitudes: np.ndarray, m_errs: np.ndarray) -> float:
    """Calculate the log-posterior for the given parameters.
    
    :param params: CosmologyParameters object containing H0_SI and luminosity.
    :param redshifts: array of redshifts.
    :param magnitudes: array of observed magnitudes.
    :param m_errs: array of magnitude errors.
    :returns: log-posterior value.
    """

    lp = log_prior(params)
    if not np.isfinite(lp):
        return -np.inf

    ll = log_likelihood(redshifts, magnitudes, m_errs, params)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll