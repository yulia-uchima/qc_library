# Schrödinger Equation Solver

## Introduction
The Schrödinger equation is the fundamental equation of motion in quantum mechanics, describing the evolution of quantum states in a given physical system. In its most general form, the time-dependent Schrödinger equation (TDSE) is given by:

$$ i \hbar \frac{d}{dt} | \Psi (t) \rangle = \hat{H} | \Psi (t) \rangle $$

where:
- $|\Psi (t) \rangle$ is the state vector of the quantum system.
- $\hat{H}$ is the Hamiltonian operator, representing the total energy of the system.
- $\hbar$ is the reduced Planck's constant.

For a single non-relativistic particle in a potential $V(\mathbf{r}, t)$, the Hamiltonian is given by:

$$ \hat{H} = \frac{\hat{p}^2}{2m} + V(\mathbf{r}, t) $$

where $ \hat{p} $ is the momentum operator and $ m $ is the mass of the particle.

If the Hamiltonian does not explicitly depend on time, we can separate the temporal and spatial components, leading to the time-independent Schrödinger equation (TISE):

$$ \hat{H} | \Psi \rangle = E | \Psi \rangle $$

where $ E $ are the eigenvalues of the Hamiltonian, representing the allowed energy levels.

## Wavefunction Representation
The wavefunction is the projection of the quantum state onto a specific basis. In the position basis, the wavefunction is:

$$ \Psi(\mathbf{r}, t) = \langle \mathbf{r} | \Psi (t) \rangle $$

This function contains all the information about the system and satisfies the Schrödinger equation in its position representation:

$$ i \hbar \frac{\partial}{\partial t} \Psi (\mathbf{r}, t) = \left[ -\frac{\hbar^2}{2m} \nabla^2 + V(\mathbf{r}, t) \right] \Psi (\mathbf{r}, t) $$

where $ \nabla^2 $ is the Laplacian operator.

## Discrete vs. Continuous Case
Depending on the nature of the potential, the energy spectrum can be either discrete or continuous:

1. **Discrete Spectrum**: Occurs in systems with bound states, such as:
   - Infinite and finite potential wells.
   - Hydrogen atom.
   - Harmonic oscillator.

2. **Continuous Spectrum**: Occurs in systems where the particle is free or has an unconfined potential:
   - Free particle ($ V(x) = 0 $).
   - Finite barrier potential (for $ E > V $).
   - Repulsive Coulomb potential.

Some systems exhibit both discrete and continuous spectra, such as the finite well and the hydrogen atom (where bound states have discrete energies, while ionized states have a continuous spectrum).

## Numerical Solution Using the Crank-Nicolson Method
To solve the Schrödinger equation numerically, we discretize space and time using a finite-difference method. The Crank-Nicolson method provides a stable and accurate approach for solving the time-dependent Schrödinger equation.

In one dimension, the discretized form of the wavefunction evolution is given by:

$$ (I + \frac{i \Delta t}{2 \hbar} H) \Psi^{n+1} = (I - \frac{i \Delta t}{2 \hbar} H) \Psi^n $$

where:
- $ \Psi^n $ represents the wavefunction at time step $ n $.
- $ H $ is the discretized Hamiltonian matrix.
- $ \Delta t $ is the time step.
- $ I $ is the identity matrix.

This system of equations is solved at each time step using numerical linear algebra techniques (e.g., LU decomposition or iterative solvers).

### Extension to 2D
In two dimensions, the Schrödinger equation takes the form:

$$ i \hbar \frac{\partial}{\partial t} \Psi (x, y, t) = \left[ -\frac{\hbar^2}{2m} \left( \frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2} \right) + V(x, y, t) \right] \Psi (x, y, t) $$

Using finite differences, the Laplacian is approximated as:

$$ \frac{\partial^2 \Psi}{\partial x^2} \approx \frac{\Psi_{i+1,j}^n - 2\Psi_{i,j}^n + \Psi_{i-1,j}^n}{\Delta x^2} $$

$$ \frac{\partial^2 \Psi}{\partial y^2} \approx \frac{\Psi_{i,j+1}^n - 2\Psi_{i,j}^n + \Psi_{i,j-1}^n}{\Delta y^2} $$

Thus, the Crank-Nicolson scheme in 2D leads to a matrix equation similar to the 1D case, but now with a larger system of equations due to the additional spatial dimension.

## Implementation and Code Structure
This project provides a numerical solver for the Schrödinger equation in 1D and 2D, using the Crank-Nicolson method for time evolution. The implementation is structured as follows:

```
QuantumLib/
├── continuous/
│   ├── continuous_quantum_operator.py
│   ├── dynamics1d.py
│   ├── quantum_wavefunction.py
├── discrete/
│   ├── __init__.py
│   ├── quantum_operator.py
│   ├── quantum_state.py
│   ├── test.py
└── requirements.txt
```

### Running the Solver
To run the simulations, first install dependencies:

```bash
pip install -r requirements.txt
```

Then, execute the solver script:

```bash
python dynamics.py
```


# Quantum Schrödinger Equation Solver

## Usage of the Library

### Definition of a Quantum Operator
The library provides a class for defining quantum mechanical operators that act on wavefunctions. These operators include momentum, Hamiltonian, and expectation values.

#### **QuantumOperator Class**
```python
class QuantumOperator:
    """
    A class that provides quantum mechanical operators for wavefunctions,
    including momentum, Hamiltonian, and expectation values.
    """
```
##### **Example Usage:**
```python
def op(x):
    return np.exp(h(x))

psi_op = QuantumOperator.apply_operator(psi, op)
psi.inner_product(psi_op)
```

## Quantum Wavefunctions
The `QuantumWavefunction` class defines a wavefunction in a given basis. To define a wavefunction, a spatial (or momentum) grid is required. For one-dimensional cases, the `QuantumWavefunction1D` class is used, and for two-dimensional cases, `QuantumWavefunction2D` is applied.

### **QuantumWavefunction1D**
```python
x_grid = np.linspace(-10, 10, 1000)
psi_x = np.exp(-(x_grid**2) / 2) / np.pi**0.25
state = QuantumWavefunction1D(x_grid, psi_x)
```
This object inherits attributes that allow for:
- Normalization verification:
```python
state.normalize()
```
- Inner product calculation:
```python
state.inner_product(another_wavefunction)
```
- Switching between position and momentum representations:
```python
state.switch_to_momentum_space()
state.switch_to_position_space()
```
- Expectation value computation:
```python
state.expectation_value(operator)
```
- Applying an operator to the wavefunction:
```python
state.apply_operator(operator)
```

### **QuantumWavefunction2D**
```python
x_grid = np.linspace(-10, 10, 100)
y_grid = np.linspace(-10, 10, 100)
X, Y = np.meshgrid(x_grid, y_grid, indexing="ij")

function = np.exp(-((X) ** 2 + (Y) ** 2) / 2) * np.exp(2j * (X[0] + Y[0]))
state = QuantumWavefunction2D(x_grid, y_grid, function)
```
This inherits the same properties as the 1D wavefunction class.

## Solving the Schrödinger Equation

### **Time-Independent and Time-Dependent Cases**
The library includes the `dynamics` module, which provides implementations for solving both the Time-Independent and Time-Dependent Schrödinger Equation (TISE and TDSE).

#### **Importing Solvers:**
```python
from dynamics import TDSchrodinger2D, TISchrodinger2D, TDSchrodinger1D, TISchrodinger1D
```

Once a wavefunction is defined as the initial state, the equation is solved based on whether the potential is time-dependent or not.

- **For time-independent problems:**
  - Use `TISchrodinger1D` for 1D cases.
  - Use `TISchrodinger2D` for 2D cases.
- **For time-dependent problems:**
  - Use `TDSchrodinger1D` for 1D cases.
  - Use `TDSchrodinger2D` for 2D cases.

##### **Example Usage (1D Time-Independent Schrödinger Equation)**
```python
x_grid = np.linspace(-3, 3, 1000)
V = lambda x: 0.5 * x**2

schrodinger = TISchrodinger1D(x_grid, V)
```

##### **Example Usage (1D Time-Dependent Schrödinger Equation)**
```python
x_grid = np.linspace(-10, 10, 1000)
time_grid = np.linspace(0, 10, 1000)
V = lambda x: 0.5 * x**2

schrodinger = TDSchrodinger1D(x_grid, V, time_grid, psi_0=initial_state)
```

##### **Example Usage (2D Time-Independent Schrödinger Equation)**
```python
x = np.linspace(-5, 5, 500)
y = np.linspace(-5, 5, 500)

def V(x, y):
    return 0.5 * (4 * x**2 + 25 * y**2)

schrodinger = TISchrodinger2D(x, y, V, num_eigenstates=5)
```

##### **Example Usage (2D Time-Dependent Schrödinger Equation)**
```python
x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)
t = np.linspace(0, 15, 100)
X, Y = np.meshgrid(x, y, indexing="ij")

def V(x, y, t):
    return 0.5 * (x**2 + y**2) + 0.1 * np.sin(2 * np.pi * t)

schrodinger = TDSchrodinger2D(x, y, t, psi0, V)
```

##### **Visualization**
Once the solution is obtained, the wavefunction and probability density can be visualized.
```python
schrodinger.plot_wavefunction()
schrodinger.plot_probability_density()
schrodinger.plot_energy()
```

## Implemented Potentials
The library includes a module for predefined potential functions.
```python
from potentials import TIPotentials2D, TDPotentials2D, TIPotentials1D, TDPotentials1D
```
### **Examples of Available Potentials:**
```python
infinite = TIPotentials2D.infinite_square_well_2d(x_min=-5, x_max=5, y_min=-5, y_max=5, V0=1e6)
harmonic = TIPotentials2D.harmonic_oscillator_2d()
gaussian_barrier = TIPotentials2D.gaussian_barrier_2d()
double_well = TIPotentials2D.double_well_2d()
square_barrier = TIPotentials2D.square_barrier_2d(x_min=-5, x_max=5, y_min=-5, y_max=5, height=20)

```

### **Example: Infinite Square Well Potential**

Below, we show the evolution of a Gaussian wave packet inside an infinite square well potential.

#### **Wavefunction Evolution**
The wavefunction consists of its real and imaginary components evolving over time.

![Wavefunction Evolution](QuantumLib/continuous/images/wavefunctions.gif)

#### **Probability Density Evolution**
This GIF represents the probability density \(|\psi|^2\) changing over time.

![Probability Density Evolution](QuantumLib/continuous/images/probability_density.gif)

#### **Code Example**
The following code simulates a wave packet inside a 2D infinite square well potential:

```python
from potentials import TDPotentials2D

# Define the potential
infinite_square_well = TDPotentials2D.infinite_square_well_2d_td(
    x_min=-5, x_max=5, y_min=-5, y_max=5, V0=1e6
)

# Solve the time-dependent Schrödinger equation
schrodinger_infinite_square_well = TDSchrodinger2D(
    x_grid, y_grid, time_grid, psi0, infinite_square_well
)

# Evolve the system
wavefunctions = schrodinger_infinite_square_well.evolve()

# Generate visualizations
schrodinger_infinite_square_well.plot_wavefunction(wavefunctions, save_as="wavefunctions.gif")
schrodinger_infinite_square_well.plot_probability_density(wavefunctions, save_as="probability_density.gif")




