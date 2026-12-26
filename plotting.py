# figure plotting functions
import matplotlib.pyplot as plt
import numpy as np
from data_loader import SupernovaData
from cosmology import (approximate_magnitude, 
                       cosmological_magnitude
                       )
LABEL_FONT_SIZE = 20  # font size for labels
LEGEND_FONT_SIZE = 16  # font size for legends
FIGURE_SIZE = (10, 6)  # figure size for plots

def create_magnitude_plot(data: SupernovaData)-> tuple[plt.Figure, plt.Axes]:
    """Create a plot of apparent magnitude vs redshift for supernova data.
    
    :param data: SupernovaData object containing redshifts, magnitudes, and errors.
    :returns: tuple containing the figure and axes objects.
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.errorbar(data.redshifts, 
                 data.magnitudes, 
                 yerr=data.errors, 
                 fmt='x',        
                 color='black', 
                 capsize=2, 
                 markeredgewidth=1
                 )
    ax.set_xlabel(r"Redshift, $z$", fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel(r"Apparent Magnitude $m^{\mathrm{eff}}$", fontsize=LABEL_FONT_SIZE)

    return fig, ax

def save_plot(fig: plt.Figure, ax: plt.Axes, filename: str) -> None:
    """Save the plot to a file.
    
    :param fig: Figure object to be saved.
    :param ax: Axes object to be saved.
    :param filename: Name of the file to save the figure.
    """
    ax.legend(fontsize=LEGEND_FONT_SIZE, loc='best')
    fig.savefig(filename, bbox_inches='tight', dpi=300)

def plot_approximation(data: SupernovaData, luminosity: float) -> tuple[plt.Figure, plt.Axes]:
    """Plot the approximate magnitude for small redshifts (z < 0.1).
    
    :param data: SupernovaData object containing redshifts, magnitudes, and errors.
    :param luminosity: Luminosity value.
    :returns: tuple containing the figure and axes objects.
    """
    fig, ax = create_magnitude_plot(data)
    
    # Generate redshift values for plotting the approximation
    smooth_z = np.linspace(0, 0.1, 1000)
    approx_magnitudes = approximate_magnitude(smooth_z, luminosity)
    
    ax.plot(smooth_z, 
             approx_magnitudes, 
             label='Small z Approximation', 
             color='blue'
             )
    return fig, ax

def plot_cosmological_model(data: SupernovaData, luminosity: float, omega_Lambda: float) -> tuple[plt.Figure, plt.Axes]:
    """Plot the cosmological model for the given luminosity and dark energy density parameter.
    
    :param data: SupernovaData object containing redshifts, magnitudes, and errors.
    :param luminosity: Luminosity value.
    :param omega_Lambda: The density parameter for dark energy.
    :returns: tuple containing the figure and axes objects.
    """
    fig, ax = create_magnitude_plot(data)
    
    # Generate redshift values for plotting the cosmological model
    smooth_z = np.linspace(0, 1.5, 1000)
    cosmological_magnitudes = cosmological_magnitude(smooth_z, luminosity, omega_Lambda)
    
    ax.plot(smooth_z, 
             cosmological_magnitudes, 
             label=f'Cosmological Model (ΩΛ={omega_Lambda})', 
             color='red'
             )
    return fig, ax