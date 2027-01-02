# constants for calculations in extension. cgs unless otherwise specified.
# physical constants
from dataclasses import dataclass


SPEED_OF_LIGHT = 2.99792458e10  # cm/s
KM_PER_MPC = 3.085677581e19  # km/Mpc

# photometric constants
F_LAMBDA_0 = 6.61e-9  # erg/s/cm^2/Å

# numerical settings
SMALL_Z_THRESHOLD = 0.1  # threshold for small redshift approximation
INTEGRATION_STEPS = 1000  # number of steps for numerical integration

@dataclass
class GaussianPrior:
    """Class to hold Gaussian prior parameters."""
    mean: float  # Mean of the Gaussian prior
    std_dev: float  # Standard deviation of the Gaussian prior

H0_PRIOR = GaussianPrior(mean=70.0 / KM_PER_MPC, std_dev=5.0 / KM_PER_MPC)  # Hubble parameter prior in km/s/Mpc
LUMINOSITY_PRIOR = GaussianPrior(mean=3.827e39, std_dev=2e37)  # Luminosity prior in erg/s/Å