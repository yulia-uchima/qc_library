# # TIS1D

# import numpy as np
# from dynamics import TISchrodinger1D
# from potentials import TIPotentials_1D
# from quantum_wavefunction import QuantumWavefunction1D

# # Define the grid

# x_grid = np.linspace(-10, 10, 1000)

# # Define the potential

# V = TIPotentials_1D

# infinito = V.infinite_square_well(x_grid, well_min=-5, well_max=5)
# harmonico = V.harmonic_oscillator(x_grid, k=1, x0=0)


# ti_infinito = TISchrodinger1D(x_grid, infinito)
# ti_harmonico = TISchrodinger1D(x_grid, harmonico)


# ti_infinito.plot_potential()
# ti_infinito.plot_wavefunctions(3)

# ti_harmonico.plot_potential()
# ti_harmonico.plot_wavefunctions(3)


# TDS1D

# import numpy as np
# from dynamics import TDSchrodinger1D
# from potentials import TDPotentials_1D
# from quantum_wavefunction import QuantumWavefunction1D

# # Define the grid

# x_grid = np.linspace(-10, 10, 1000)
# t_grid = np.linspace(0, 10, 1000)
# # Define the potential

# V = TDPotentials_1D

# # define psi

# psi = QuantumWavefunction1D(x_grid, np.exp(-(x_grid**2)))

# infinito = V.infinite_square_well_td(well_min=-5, well_max=5)
# harmonico = V.harmonic_oscillator_td(k0=1, x0=0)

# td_infinito = TDSchrodinger1D(x_grid, infinito, t_grid, psi)
# td_harmonico = TDSchrodinger1D(x_grid, harmonico, t_grid, psi)

# td_infinito.plot_wavefunction()
# td_infinito.plot_probability_density()
# td_infinito.plot_energy()

# td_harmonico.plot_wavefunction()
# td_harmonico.plot_probability_density()
# td_harmonico.plot_energy()

# TIS2D

# import numpy as np
# from dynamics import TISchrodinger2D
# from potentials import TIPotentials2D

# # Define the grid

# x_grid = np.linspace(-10, 10, 100)
# y_grid = np.linspace(-10, 10, 100)

# # Define the potential

# V = TIPotentials2D

# infinito = V.infinite_square_well_2d(x_min=-5, x_max=5, y_min=-5, y_max=5)
# harmonico = V.harmonic_oscillator_2d(kx=1, x0=0, y0=0)

# ti_infinito = TISchrodinger2D(x_grid, y_grid, infinito)
# ti_harmonico = TISchrodinger2D(x_grid, y_grid, harmonico)

# ti_infinito.plot_potential()
# ti_infinito.plot_eigenstates()

# ti_harmonico.plot_potential()
# ti_harmonico.plot_eigenstates()


# TDS2D

import numpy as np
from dynamics import TDSchrodinger2D
from potentials import TDPotentials2D
from quantum_wavefunction import QuantumWavefunction2D

# Define the grid

x_grid = np.linspace(-10, 10, 100)
y_grid = np.linspace(-10, 10, 100)
t_grid = np.linspace(0, 10, 100)

# Define the potential

V = TDPotentials2D

# define psi

X, Y = np.meshgrid(x_grid, y_grid)

psi0_array = np.exp(-((X) ** 2 + (Y) ** 2) / 2) * np.exp(2j * (X[0] + Y[0]))

psi0 = QuantumWavefunction2D(x_grid, y_grid, psi0_array)

infinito = V.infinite_square_well_2d_td(x_min=-5, x_max=5, y_min=-5, y_max=5)
harmonico = V.harmonic_oscillator_2d_td(kx=1, ky=1, x0=0, y0=0)

td_infinito = TDSchrodinger2D(x_grid, y_grid, t_grid, psi0, infinito)
td_harmonico = TDSchrodinger2D(x_grid, y_grid, t_grid, psi0, harmonico)

wavefunctions = td_infinito.evolve()
td_infinito.plot_wavefunction(wavefunctions)
td_infinito.plot_probability_density(wavefunctions)

# wavefunctions = td_harmonico.evolve()
# td_harmonico.plot_wavefunction(wavefunctions)
# td_harmonico.plot_probability_density(wavefunctions)
