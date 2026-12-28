# figure plotting functions
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from data_loader import SupernovaData
from cosmology import (
    approximate_magnitude, 
    cosmological_magnitude
)

LABEL_FONT_SIZE = 20  # font size for labels
LEGEND_FONT_SIZE = 16  # font size for legends
FIGURE_SIZE = (10, 6)  # figure size for plots

def create_magnitude_plot(data: SupernovaData)-> tuple[plt.Figure, plt.Axes, np.ndarray]:
    """Create a plot of apparent magnitude vs redshift for supernova data.
    
    :param data: SupernovaData object containing redshifts, magnitudes, and errors.
    :returns: tuple containing the figure, axes, and a smooth array of redshift values.
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.errorbar(
        data.redshifts, 
        data.magnitudes, 
        yerr=data.m_errors, 
        fmt='x',        
        color='black', 
        capsize=2, 
        markeredgewidth=1
    )
    ax.set_xlabel(r"Redshift, $z$", fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel(r"Apparent Magnitude $m^{\mathrm{eff}}$", fontsize=LABEL_FONT_SIZE)

    smooth_z = np.linspace(np.min(data.redshifts), np.max(data.redshifts), 1000)
    return fig, ax, smooth_z

def save_plot(fig: plt.Figure, ax: plt.Axes, filename: str) -> None:
    """Save the plot to a file.
    
    :param fig: Figure object to be saved.
    :param ax: Axes object to be saved.
    :param filename: Name of the file to save the figure.
    """
    ax.legend(fontsize=LEGEND_FONT_SIZE, loc='best')
    fig.savefig(filename, bbox_inches='tight', dpi=300)

def add_approximation(
        luminosity: float, fig: plt.Figure, ax: plt.Axes, smooth_z: np.ndarray
    ) -> tuple[plt.Figure, plt.Axes]:
    """add the approximate magnitude for small redshifts (z < 0.1) to a plot.
    
    :param luminosity: Luminosity value.
    :param fig: Figure object to be modified.
    :param ax: Axes object to be modified.
    :param smooth_z: Array of redshift values for plotting.
    :returns: tuple containing the figure and axes objects.
    """
    
    approx_magnitudes = approximate_magnitude(smooth_z, luminosity)
    
    ax.plot(
        smooth_z, 
        approx_magnitudes, 
        label='Small z Approximation', 
        color='blue'
    )
    return fig, ax

def add_cosmological_model(
        luminosity: float, omega_Lambda: float, fig: plt.Figure, ax: plt.Axes, smooth_z: np.ndarray, colour='red'
    ) -> tuple[plt.Figure, plt.Axes]:
    """Plot the cosmological model for the given luminosity and dark energy density parameter.
    
    :param luminosity: Luminosity value.
    :param omega_Lambda: The density parameter for dark energy.
    :param fig: Figure object to be modified.
    :param ax: Axes object to be modified.
    :param smooth_z: Array of redshift values for plotting.
    :returns: tuple containing the figure and axes objects.
    """    
    
    cosmological_magnitudes = cosmological_magnitude(smooth_z, omega_Lambda, luminosity)
    
    ax.plot(
        smooth_z, 
        cosmological_magnitudes, 
        label=f'Cosmological Model (ΩΛ={omega_Lambda:.2f})', 
        color=colour
    )
    return fig, ax

def plot_approximation(data: SupernovaData, luminosity: float, figure_dir: Path, file_name: str) -> None:
    """Create and save a plot of apparent magnitude vs redshift with the small z approximation.
    
    :param data: SupernovaData object containing redshifts, magnitudes, and errors.
    :param luminosity: Luminosity value for the approximation.
    :param figure_dir: Directory to save the figure.
    :param file_name: Name of the file to save the figure.
    """
    fig, ax, smooth_z = create_magnitude_plot(data)
    fig, ax = add_approximation(luminosity, fig, ax, smooth_z)
    
    filename = figure_dir / file_name
    save_plot(fig, ax, filename)

def plot_combined(
        data: SupernovaData, luminosity: float, omega_Lambda: float, figure_dir: Path, file_name: str
    ) -> None:
    """Create and save a plot of apparent magnitude vs redshift with both the small z approximation and the cosmological model.
    
    :param data: SupernovaData object containing redshifts, magnitudes, and errors.
    :param luminosity: Luminosity value for the models.
    :param omega_Lambda: The density parameter for dark energy.
    :param figure_dir: Directory to save the figure.
    :param file_name: Name of the file to save the figure.
    """
    fig, ax, smooth_z = create_magnitude_plot(data)
    fig, ax = add_approximation(luminosity, fig, ax, smooth_z)
    fig, ax = add_cosmological_model(luminosity, omega_Lambda, fig, ax, smooth_z)
    fig, ax = add_cosmological_model(luminosity, 0, fig, ax, smooth_z, colour='green')  # Omega_Lambda = 0 model
    
    filename = figure_dir / file_name
    save_plot(fig, ax, filename)

def plot_chi2(
        omega_grid: np.ndarray, chi2_values: np.ndarray, interval: tuple[float, float], figure_dir: Path, file_name: str
    ) -> None:
    """Create and save a plot of chi-squared values vs omega_Lambda.
    
    :param omega_grid: Array of omega_Lambda values.
    :param chi2_values: Corresponding chi-squared values.
    :param interval: Tuple containing the lower and upper bounds of the confidence interval.
    :param figure_dir: Directory to save the figure.
    :param file_name: Name of the file to save the figure.
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.plot(omega_grid, chi2_values, color='purple')
    ax.axvspan(
        xmin = interval[0], xmax = interval[1], alpha=0.3, color='gray', label=r"$\Delta\chi^2 \leq 1$"
    )
    ax.axvline(
        x=omega_grid[np.argmin(chi2_values)], color='r', linestyle='--', label=r"$\chi^2_\nu$ minimum", linewidth=2
    )

    ax.set_xlabel(r"Dark Energy Density Parameter, $\Omega_\Lambda$", fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel(r"Chi-Squared, $\chi^2$", fontsize=LABEL_FONT_SIZE)
    ax.legend(fontsize=LEGEND_FONT_SIZE, loc='best')
    save_plot(fig, ax, figure_dir / file_name)
