# Constants used in the calculations. cgs unless otherwise specified.
# physical constants
SPEED_OF_LIGHT = 2.99792458e10  # cm/s
KM_PER_MPC = 3.085677581e19  # km/Mpc

# cosmological constants
H0 = 75  # km/s/Mpc
H0_SI = H0 / KM_PER_MPC  # Hz

# photometric constants
F_LAMBDA_0 = 6.61e-9  # erg/s/cm^2/Å

# numerical settings
SMALL_Z_THRESHOLD = 0.1  # threshold for small redshift approximation
INTEGRATION_STEPS = 1000  # number of steps for numerical integration
