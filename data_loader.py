# data loading routine and data structure for supernova data
from dataclasses import dataclass
import  numpy as np
import sys

@dataclass
class SupernovaData:
    redshifts: np.ndarray
    magnitudes: np.ndarray
    m_errors: np.ndarray

    def subset(self, mask):
        """Return a subset of the data based on a boolean mask."""
        return SupernovaData(
            redshifts=self.redshifts[mask],
            magnitudes=self.magnitudes[mask],
            m_errors=self.m_errors[mask]
        )
    def __len__(self):
        """Return the number of data points."""
        return len(self.redshifts)

@dataclass
class SupernovaDataPantheon(SupernovaData):
    """Subclass for Pantheon dataset"""
    z_errors: np.ndarray  # Additional attribute for Pantheon dataset
    def subset(self, mask):
        """Return a subset of the Pantheon data based on a boolean mask."""
        return SupernovaDataPantheon(
            redshifts=self.redshifts[mask],
            magnitudes=self.magnitudes[mask],
            m_errors=self.m_errors[mask],
            z_errors=self.z_errors[mask]
        )

def load_data(file_path: str, is_pantheon: bool) -> SupernovaData:
    """Load supernova data from a text file.
    
    :param file_path: Path to the data file.
    :param is_pantheon: Boolean indicating if the data is from the Pantheon dataset.
    :returns: SupernovaData object containing redshifts, magnitudes, and errors.
    """
    z, m, m_e, z_e = None, None, None, None  # Initialize variables

    try:
        if is_pantheon:
            data = np.genfromtxt(
                file_path,
                names=True,
                dtype=None,
                encoding='utf-8'
            )
            z = data['zHD']
            m = data['m_b_corr']
            m_e = data['m_b_corr_err_DIAG']
            z_e = data['zHDERR']
        else:
            z, m, m_e = np.loadtxt(
                        file_path,
                        unpack=True,
                        usecols=(1, 2, 3),
                        ndmin=2
                    )
    except FileNotFoundError:
        sys.exit(f"Error: file \"{file_path}\" not found")
    
    if not np.all(np.isfinite([z, m, m_e])):
        raise ValueError("Observations must be finite.")

    if np.any(m_e <= 0):
        raise ValueError("Magnitude uncertainties must be positive.")

    if np.any(z <= 0):
        raise ValueError("Redshifts must be positive.")
    
    return SupernovaDataPantheon(z, m, m_e, z_e) if is_pantheon else SupernovaData(z, m, m_e)