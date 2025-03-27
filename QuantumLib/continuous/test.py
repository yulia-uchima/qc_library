# import matplotlib.pyplot as plt
# import numpy as np
# from quantum_wavefunction import QuantumWavefunction

# from QuantumLib.continuous.continuous_quantum_operator import QuantumOperator

# x_grid = np.linspace(-10, 10, 1000)
# psi_x = np.exp(-(x_grid**2) / 2) / np.pi**0.25

# psi = QuantumWavefunction(x_grid, psi_x)


# def h(x):
#     return -0.5 * np.gradient(np.gradient(x, psi.dx), psi.dx)


# def op(x):
#     return np.exp(h(x))


# psi_op = QuantumOperator.apply_operator(psi, op)
# psi.inner_product(psi_op)

# import types

# import numpy as np
# from continuous_quantum_operator import QuantumOperator
# from dynamics1d import TISchrodinger1D

# x_grid = np.linspace(-3, 3, 1000)
# V = lambda x: 0.5 * x**2


# schrodinger = TISchrodinger1D(x_grid, V)

# # schrodinger.plot_potential()

# schrodinger.plot_wavefunctions(5)

# schrodinger.eigenfunctions[0].inner_product(schrodinger.eigenfunctions[0])

# test time independent hamiltonian
# import numpy as np
# from dynamics1d import TISchrodinger1D
# from dynamics1d_time_dependent import TDSchrodinger1D
# from quantum_wavefunction import QuantumWavefunction

# x_grid = np.linspace(-10, 10, 1000)
# time_grid = np.linspace(0, 10, 1000)
# V = lambda x: 0.5 * x**2

# schrodinger = TISchrodinger1D(x_grid, V)
# psi = QuantumWavefunction(
#     x_grid, np.exp(-((x_grid - 1) ** 2) / 2) * np.exp(8j * x_grid)
# )
# psi.inner_product(psi)
# schrodinger1 = TDSchrodinger1D(
#     x_grid,
#     V,
#     time_grid,
#     psi_0=psi,
#     time_dependent=False,
# )
# # schrodinger1.plot_wavefunction(1, 100)
# schrodinger1.plot_wavefunction()

# test time dependent hamiltonian

# import matplotlib.pyplot as plt
# import numpy as np
# from dynamics1d import TDSchrodinger1D, TISchrodinger1D
# from quantum_wavefunction import QuantumWavefunction

# x_grid = np.linspace(-10, 10, 1000)
# time_grid = np.linspace(0, 10, 1000)

# V = lambda x, t: 0.5 * x**2
# # initial state is a gaussian wave packet
# initial_state = QuantumWavefunction(
#     x_grid, np.exp(-((x_grid / 2) ** 2)) * np.exp(1j * x_grid), normalize=True
# )
# print(initial_state.inner_product(initial_state))
# # initial state is the ground state of the harmonic oscillator
# # TIS = TISchrodinger1D(x_grid, V(x_grid, 0))
# # initial_state = TIS.eigenfunctions[0]
# schrodinger = TDSchrodinger1D(x_grid, V, time_grid, psi_0=initial_state)

# schrodinger.plot_wavefunction()
# schrodinger.plot_probability_density()
# schrodinger.plot_energy()

# Test TIS2D
# import numpy as np
# from wf2d_test import TISchrodinger2D

# # 1. Define spatial grid
# x = np.linspace(-5, 5, 500)
# y = np.linspace(-5, 5, 500)


# # 2. Define potential: 2D harmonic oscillator
# def V(x, y):
#     return 0.5 * (4 * x**2 + 25 * y**2)


# # 3. Create solver
# solver = TISchrodinger2D(x, y, V, num_eigenstates=5)

# # 4. Plot potential
# solver.plot_potential()

# # 5. Plot eigenstates (real, imag, and prob density) with sliders
# solver.plot_eigenstates()


# Test TDS2D
# import numpy as np
# from dynamics2d import TDSchrodinger2D
# from quantum_wavefunction2d import QuantumWavefunction2D

# # 1. Grids
# x = np.linspace(-5, 5, 100)
# y = np.linspace(-5, 5, 100)
# t = np.linspace(0, 15, 100)

# X, Y = np.meshgrid(x, y, indexing="ij")


# # 2. Initial Gaussian wave packet
# def gaussian_wavepacket(x, y, x0=0.0, y0=0.0, px=0.0, py=0.0, sigma=0.5):
#     r2 = (x - x0) ** 2 + (y - y0) ** 2
#     norm = 1 / (np.pi * sigma**2) ** 0.5
#     envelope = np.exp(-r2 / (2 * sigma**2))
#     phase = np.exp(8j * (px * x0 + py * y0))
#     return norm * envelope * phase


# psi0_array = gaussian_wavepacket(X, Y, x0=0, y0=0, px=0.0, py=0.0, sigma=0.5)
# psi0 = QuantumWavefunction2D(x, y, psi0_array)


# # 3. Time-dependent harmonic potential (time-independent here)
# def V(x, y, t):
#     return 0.5 * (x**2 + y**2) + 0.1 * np.sin(2 * np.pi * t)


# # 4. Create solver
# solver = TDSchrodinger2D(x, y, t, psi0, V)

# # 5. Evolve
# wavefunctions = solver.evolve()

# # 6. Visualize
# solver.plot_components_over_time(wavefunctions)
# solver.plot_probability_density_over_time(wavefunctions)


# import matplotlib.pyplot as plt
# import numpy as np
# from dynamics1d import TDSchrodinger1D, TISchrodinger1D
# from potenciales_1d import TIPotentials_1d
# from quantum_wavefunction import QuantumWavefunction

# x_grid = np.linspace(-10, 10, 1000)

# V0 = TIPotentials_1d

# infinito = V0.infinite_square_well(x_grid, well_min=-5, well_max=5, V0=1e6)
# finto = V0.finite_square_well(x_grid, well_min=-5, well_max=5)
# harmonico = V0.harmonic_oscillator(x_grid, k=1, x0=0)
# double_wel = V0.double_well(x_grid, a=1, b=5)
# barrera = V0.barrier_potential(x_grid, center=0, width=0.1, height=20)
# escalon = V0.step_barrier_potential(x_grid, center=0, height=20)
# barrera_gaussiana = V0.gaussian_barrier(x_grid, center=0, sigma=0.1, height=20)
# potencial_periodico = V0.periodic_potential(x_grid, V0=10, k=0.1 * np.pi)

# schrodinger_infinito = TISchrodinger1D(x_grid, infinito)
# schrodinger_finto = TISchrodinger1D(x_grid, finto)
# schrodinger_harmonico = TISchrodinger1D(x_grid, harmonico)
# schrodinger_double_wel = TISchrodinger1D(x_grid, double_wel)
# schrodinger_barrera = TISchrodinger1D(x_grid, barrera)
# schrodinger_escalon = TISchrodinger1D(x_grid, escalon)
# schrodinger_barrera_gaussiana = TISchrodinger1D(x_grid, barrera_gaussiana)
# schrodinger_potencial_periodico = TISchrodinger1D(x_grid, potencial_periodico)

# schrodinger_infinito.plot_potential()
# schrodinger_infinito.plot_wavefunctions(3, y_min=-0.3, y_max=0.8)

# schrodinger_finto.plot_potential()
# schrodinger_finto.plot_wavefunctions(3, y_min=-0.3, y_max=0.8)

# schrodinger_harmonico.plot_potential()
# schrodinger_harmonico.plot_wavefunctions(3)

# schrodinger_double_wel.plot_potential()
# schrodinger_double_wel.plot_wavefunctions(3)

# schrodinger_barrera.plot_potential()
# schrodinger_barrera.plot_wavefunctions(3)

# schrodinger_escalon.plot_potential()
# schrodinger_escalon.plot_wavefunctions(3)

# schrodinger_barrera_gaussiana.plot_potential()
# schrodinger_barrera_gaussiana.plot_wavefunctions(3)

# schrodinger_potencial_periodico.plot_potential()
# schrodinger_potencial_periodico.plot_wavefunctions(3)


# import numpy as np
# from dynamics1d import TDSchrodinger1D
# from potenciales_1d import TDPotentials_1d
# from quantum_wavefunction import QuantumWavefunction

# x_grid = np.linspace(-10, 10, 1000)
# time_grid = np.linspace(0, 10, 1000)

# V0 = TDPotentials_1d

# psi0 = QuantumWavefunction(
#     x_grid, np.exp(-((x_grid + 5) ** 2) / 2) * np.exp(-2j * x_grid)
# )

# infinito = V0.infinite_square_well_td(well_min=-5, well_max=5, V0=1e6)
# finito = V0.finite_square_well_oscillating_walls()
# harmonico = V0.harmonic_oscillator_td(omega=10)
# double_wel = V0.double_well_td()
# barrera = V0.moving_barrier_td()
# step = V0.moving_barrier_td()
# barrera_gaussiana = V0.gaussian_barrier_td()
# potencial_periodico = V0.periodic_potential_td()

# schrodinger_infinito = TDSchrodinger1D(x_grid, infinito, time_grid, psi_0=psi0)
# schrodinger_finito = TDSchrodinger1D(x_grid, finito, time_grid, psi_0=psi0)
# schrodinger_harmonico = TDSchrodinger1D(x_grid, harmonico, time_grid, psi_0=psi0)
# schrodinger_double_wel = TDSchrodinger1D(x_grid, double_wel, time_grid, psi_0=psi0)
# schrodinger_barrera = TDSchrodinger1D(x_grid, barrera, time_grid, psi_0=psi0)
# schrodinger_step = TDSchrodinger1D(x_grid, step, time_grid, psi_0=psi0)
# schrodinger_barrera_gaussiana = TDSchrodinger1D(
#     x_grid, barrera_gaussiana, time_grid, psi_0=psi0
# )
# schrodinger_potencial_periodico = TDSchrodinger1D(
#     x_grid, potencial_periodico, time_grid, psi_0=psi0
# )

# schrodinger_infinito.plot_wavefunction()
# schrodinger_infinito.plot_probability_density()
# schrodinger_infinito.plot_energy()

# schrodinger_finito.plot_wavefunction()
# schrodinger_finito.plot_probability_density()
# schrodinger_finito.plot_energy()

# schrodinger_harmonico.plot_wavefunction()
# schrodinger_harmonico.plot_probability_density()
# schrodinger_harmonico.plot_energy()

# schrodinger_double_wel.plot_wavefunction()
# schrodinger_double_wel.plot_probability_density()
# schrodinger_double_wel.plot_energy()

# schrodinger_barrera.plot_wavefunction()
# schrodinger_barrera.plot_probability_density()
# schrodinger_barrera.plot_energy()

# schrodinger_step.plot_wavefunction()
# schrodinger_step.plot_probability_density()
# schrodinger_step.plot_energy()

# schrodinger_barrera_gaussiana.plot_wavefunction()
# schrodinger_barrera_gaussiana.plot_probability_density()
# schrodinger_barrera_gaussiana.plot_energy()

# schrodinger_potencial_periodico.plot_wavefunction()
# schrodinger_potencial_periodico.plot_probability_density()
# schrodinger_potencial_periodico.plot_energy()


# import numpy as np
# from dynamics2d import TISchrodinger2D
# from potenciales import TIPotentials2D
# from quantum_wavefunction import QuantumWavefunction

# x_grid = np.linspace(-10, 10, 100)
# y_grid = np.linspace(-10, 10, 100)

# V0 = TIPotentials2D

# infinito = V0.infinite_square_well_2d(x_min=-5, x_max=5, y_min=-5, y_max=5, V0=1e6)
# harmonico = V0.harmonic_oscillator_2d()
# gaussian_barrier = V0.gaussian_barrier_2d()
# double_well = V0.double_well_2d()
# square_barrier = V0.square_barrier_2d(x_min=-5, x_max=5, y_min=-5, y_max=5, height=20)


# schrodinger_infinito = TISchrodinger2D(x_grid, y_grid, infinito)
# schrodinger_harmonico = TISchrodinger2D(x_grid, y_grid, harmonico)
# schrodinger_gaussian_barrier = TISchrodinger2D(x_grid, y_grid, gaussian_barrier)
# schrodinger_double_well = TISchrodinger2D(x_grid, y_grid, double_well)
# schrodinger_square_barrier = TISchrodinger2D(x_grid, y_grid, square_barrier)

# schrodinger_infinito.plot_potential()
# schrodinger_infinito.plot_eigenstates()

# schrodinger_harmonico.plot_potential()
# schrodinger_harmonico.plot_eigenstates()

# schrodinger_gaussian_barrier.plot_potential()
# schrodinger_gaussian_barrier.plot_eigenstates()

# schrodinger_double_well.plot_potential()
# schrodinger_double_well.plot_eigenstates()

# schrodinger_square_barrier.plot_potential()
# schrodinger_square_barrier.plot_eigenstates()


import numpy as np
from dynamics import TDSchrodinger2D
from potentials import TDPotentials2D
from quantum_wavefunction import QuantumWavefunction2D,QuantumWavefunction1D

x_grid = np.linspace(-10, 10, 100)
y_grid = np.linspace(-10, 10, 100)
time_grid = np.linspace(0, 10, 100)

X, Y = np.meshgrid(x_grid, y_grid, indexing="ij")

psi0_array = np.exp(-((X) ** 2 + (Y) ** 2) / 2) * np.exp(2j * (X[0] + Y[0]))

#estado inicial como un paquete gaussiano

psi0 = QuantumWavefunction2D(x_grid, y_grid, psi0_array)


#Potenciales
V0 = TDPotentials2D

infinite_square_well = V0.infinite_square_well_2d_td(
    x_min=-5, x_max=5, y_min=-5, y_max=5, V0=1e6
)
harmonic_oscillator = V0.harmonic_oscillator_2d_td()
gaussian_barrier = V0.gaussian_barrier_2d_td()
moving_barrier = V0.moving_barrier_2d()
expanding_well = V0.expanding_well_2d(x0=0, y0=0, Lx=5, Ly=5)


#Solucion 

schrodinger_infinite_square_well = TDSchrodinger2D(
    x_grid, y_grid, time_grid, psi0, infinite_square_well
)
schrodinger_harmonic_oscillator = TDSchrodinger2D(
    x_grid, y_grid, time_grid, psi0, harmonic_oscillator
)
schrodinger_gaussian_barrier = TDSchrodinger2D(
    x_grid, y_grid, time_grid, psi0, gaussian_barrier
)
schrodinger_moving_barrier = TDSchrodinger2D(
    x_grid, y_grid, time_grid, psi0, moving_barrier
)
schrodinger_expanding_well = TDSchrodinger2D(
    x_grid, y_grid, time_grid, psi0, expanding_well
)

#wavefunctions = schrodinger_infinite_square_well.evolve()
#schrodinger_infinite_square_well.plot_wavefunction(wavefunctions, save_as="wavefunctions.gif")
#schrodinger_infinite_square_well.plot_probability_density(wavefunctions,save_as="probabilitydensity.gif" )

#wavefunctions = schrodinger_harmonic_oscillator.evolve()
#schrodinger_harmonic_oscillator.plot_wavefunction(wavefunctions, save_as="wavefunctions_harmonic_oscillator.gif")
#schrodinger_harmonic_oscillator.plot_probability_density(wavefunctions,save_as="probability_harmonic_oscillator.gif")

#wavefunction = schrodinger_gaussian_barrier.evolve()
#schrodinger_gaussian_barrier.plot_wavefunction(wavefunction,save_as="wavefunctions_gaussian_barrier.png")
#schrodinger_gaussian_barrier.plot_probability_density(wavefunction,save_as="probability_gaussian_barrier.png")

wavefunction = schrodinger_moving_barrier.evolve()
schrodinger_moving_barrier.plot_wavefunction(wavefunction,save_as="wave_function_moving_barrier.png")
schrodinger_moving_barrier.plot_probability_density(wavefunction,save_as="probability_moving_barrier.png")

wavefunction = schrodinger_expanding_well.evolve()
schrodinger_expanding_well.plot_wavefunction(wavefunction, save_as="wave_function_expanding_well.png")
schrodinger_expanding_well.plot_probability_density(wavefunction,save_as="probability_expanding_well.png")
