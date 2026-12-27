# data loading routine and data structure for supernova data
from dataclasses import dataclass
import  numpy as np
import sys

@dataclass
class SupernovaData:
    redshifts: np.ndarray
    magnitudes: np.ndarray
    errors: np.ndarray

    def subset(self, mask):
        """Return a subset of the data based on a boolean mask."""
        return SupernovaData(
            redshifts=self.redshifts[mask],
            magnitudes=self.magnitudes[mask],
            errors=self.errors[mask]
        )
    def __len__(self):
        """Return the number of data points."""
        return len(self.redshifts)

def load_data(file_path: str) -> SupernovaData:
    """Load supernova data from a text file.
    
    :param file_path: Path to the data file.
    :returns: SupernovaData object containing redshifts, magnitudes, and errors.
    """
    try:
        z, m, e = np.loadtxt(file_path,
                              unpack=True,
                              usecols=(1, 2, 3),
                              ndmin=2
                              )
    except FileNotFoundError:
        sys.exit(f"Error: file \"{file_path}\" not found")
    
    if not np.all(np.isfinite([z, m, e])):
        raise ValueError("Observations must be finite.")

    if np.any(e <= 0):
        raise ValueError("Magnitude uncertainties must be positive.")

    if np.any(z <= 0):
        raise ValueError("Redshifts must be positive.")
    
    return SupernovaData(z, m, e)