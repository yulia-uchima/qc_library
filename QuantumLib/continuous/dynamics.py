import types

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from quantum_wavefunction import QuantumWavefunction1D, QuantumWavefunction2D
from scipy.sparse import diags, identity
from scipy.sparse.linalg import eigsh, splu


import plotly.graph_objects as go

from plotly.subplots import make_subplots
from quantum_wavefunction import QuantumWavefunction2D
import imageio 
import plotly.io as pio
import os



class TISchrodinger1D:

    """
    Solver for the one-dimensional Time-Independent Schrödinger Equation.

    This class computes the eigenvalues and eigenfunctions for a given potential 
    using a discretized spatial grid and sparse matrix diagonalization.
    """
    def __init__(self, grid, V, num_eigenstates=10):
        """
        Initializes the Time-Independent Schrödinger Equation solver.

        Parameters:
        -----------
        grid : ndarray
            A 1D numpy array representing the spatial grid points.
        
        V : function or ndarray
            Either:
            - A function `V(x)` that returns the potential at given positions.
            - A fixed 1D numpy array representing the potential.
        
        num_eigenstates : int, optional (default=10)
            Number of lowest energy eigenstates to compute.
        """
        dx_values = np.diff(grid)
        if not np.allclose(dx_values, dx_values[0], atol=1e-8):
            raise ValueError("The grid must be evenly spaced.")

        self.grid = np.array(grid)

        if isinstance(V, types.FunctionType):
            self.V = V(self.grid)
        else:
            self.V = np.array(V)

        assert len(self.grid) == len(
            self.V
        ), "The grid and potential must have the same length."

        self.dx = dx_values[0]
        self.N = len(grid)
        self.num_eigenstates = min(num_eigenstates, self.N - 1)  # Ensure valid k

        self.H = self._construct_hamiltonian()
        self.eigenvalues, self.eigenfunctions = self._solve_schrodinger()

    def _construct_hamiltonian(self):
        """
        Constructs the Hamiltonian matrix for the discretized Schrödinger equation.
        
        Returns:
        --------
        scipy.sparse.csr_matrix
            The Hamiltonian matrix in sparse format.
        """
        dx2 = self.dx**2
        coef = -1 / (2 * dx2)

        main_diag = np.full(self.N, -2 * coef) + self.V
        off_diag = np.full(self.N - 1, coef)

        return diags([off_diag, main_diag, off_diag], offsets=[-1, 0, 1], format="csr")

    def _solve_schrodinger(self):
        """
        Solves the eigenvalue problem Hψ = Eψ using sparse iterative methods.

        Returns:
        --------
        tuple
            - eigenvalues (ndarray): The computed energy eigenvalues.
            - eigenfunctions (list of QuantumWavefunction1D): The corresponding eigenfunctions.
        """
        eigenvalues, eigenfunctions = eigsh(
            self.H, k=self.num_eigenstates, which="SM"
        )  # Compute the smallest eigenvalues

        return eigenvalues, np.array(
            [
                QuantumWavefunction1D(self.grid, eigenfunctions[:, i])
                for i in range(self.num_eigenstates)
            ]
        )

    def plot_potential(self):
        """
        Plots the potential V(x) as a function of position x.
        """
        plt.figure(figsize=(8, 5))
        plt.title("Potential")
        plt.plot(self.grid, self.V, label="Potential $V(x)$")
        plt.xlabel("x")
        plt.ylabel("V(x)")
        plt.legend()
        plt.show()

    def plot_wavefunctions(self, num_states=3, scale=0.5, y_min=None, y_max=None):
        """
        Plots the first few eigenfunctions along with the potential.

        Parameters:
        -----------
        num_states : int, optional (default=3)
            Number of eigenfunctions to plot.
        
        scale : float, optional (default=0.5)
            Scaling factor for the wavefunction amplitudes.
        
        y_min, y_max : float, optional
            Limits for the y-axis.
        """
        plt.figure(figsize=(8, 6))

        # Plot eigenvalues as horizontal lines
        for i in range(min(num_states, self.num_eigenstates)):
            plt.axhline(
                y=self.eigenvalues[i],
                color="gray",
                linestyle="--",
                label=f"E_{i} = {self.eigenvalues[i]:.2f}",
            )

        # Plot eigenfunctions scaled and shifted by their energy levels
        for i in range(min(num_states, self.num_eigenstates)):
            psi = self.eigenfunctions[i].psi
            energy = self.eigenvalues[i]

            plt.plot(
                self.grid,
                psi * scale + energy,
                label=f"$\\psi_{i}(x)$",
            )

        plt.xlabel("x")
        plt.ylabel("Energy / ψ(x)")
        plt.title("Eigenfunctions and Energies")
        plt.grid()
        plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
        plt.show()


#================================================================================== 


class TDSchrodinger1D:

    """
    Solver for the 1D Time-Dependent Schrödinger Equation using the Crank-Nicolson method.
    """


    def __init__(self, grid, V, time_grid, psi_0):

        """
        Initializes the Time-Dependent Schrödinger Equation solver.

        Parameters:
        -----------
        grid : ndarray
            A 1D numpy array representing the spatial grid points.
        V : function
            A function representing the potential V(x, t).
        time_grid : ndarray
            A 1D numpy array containing uniform time points for evolution.
        psi_0 : QuantumWavefunction1D
            The initial wavefunction at t = 0.
        """
        dx_values = np.diff(grid)
        dt_values = np.diff(time_grid)

        # Ensure both `grid` and `time_grid` are uniformly spaced
        if not np.allclose(dx_values, dx_values[0], atol=1e-8):
            raise ValueError("The spatial grid must be evenly spaced.")
        if not np.allclose(dt_values, dt_values[0], atol=1e-8):
            raise ValueError("The time grid must be evenly spaced.")

        self.dx = dx_values[0]
        self.dt = dt_values[0]  # store a single scalar value for dt

        self.grid = np.array(grid)
        self.time_grid = np.array(time_grid)

        self.N = len(grid)
        self.Nt = len(time_grid)

        if not isinstance(psi_0, QuantumWavefunction1D):
            raise TypeError("psi_0 must be a QuantumWavefunction1D object.")
        else:
            self.psi = psi_0

        # -- Key part: impose that time-dependent => must be function V(x, t) --
        if not callable(V):
            raise ValueError(
                "V must be a function V(x, t). " "You supplied a non-callable object."
            )
        else:
            # Store the potential function
            self.V_func = V  # store the function itself

        self.psis = []  # container for wavefunction snapshots

    def construct_matrices(self, V_array):
        """
        Constructs the Crank-Nicholson matrices A and B for time evolution.

        Parameters:
        -----------
        V_array : ndarray
            A 1D numpy array representing the potential at a given time step.

        Returns:
        --------
        A : scipy.sparse.csc_matrix
            The left-hand side matrix for Crank-Nicholson time stepping.
        B : scipy.sparse.csc_matrix
            The right-hand side matrix for Crank-Nicholson time stepping.
        D2 : scipy.sparse.dia_matrix
            The discretized second derivative matrix.
        """
        diagonals = [np.ones(self.N - 1), -2 * np.ones(self.N), np.ones(self.N - 1)]
        D2 = (
            sp.diags(diagonals, offsets=[-1, 0, 1], shape=(self.N, self.N)) / self.dx**2
        )

        A = (
            sp.identity(self.N, format="csr")
            + 1j * (self.dt / 4) * D2
            - 1j * (self.dt / 2) * sp.diags(V_array)
        )

        B = (
            sp.identity(self.N, format="csr")
            - 1j * (self.dt / 4) * D2
            + 1j * (self.dt / 2) * sp.diags(V_array)
        )

        return sp.csc_matrix(A), sp.csc_matrix(B), D2

    def evolve(self):

        """
        Evolves the wavefunction in time using the Crank-Nicholson method.

        Returns:
        --------
        wavefunctions : list of QuantumWavefunction1D
            The wavefunction at each time step.
        energies : list of float
            The expectation values of the Hamiltonian at each time step.
        """
        
        wavefunctions = []
        energies = []
        psi_current = self.psi.psi.copy()

        # Store initial wavefunction
        wavefunctions.append(QuantumWavefunction1D(self.grid, psi_current))

        for n in range(self.Nt - 1):
            t_n = self.time_grid[n]

            # 1) Evaluate potential at t_n
            current_V = np.array([self.V_func(x_i, t_n) for x_i in self.grid])

            # 2) Construct CN matrices for stepping
            A_n, B_n, D2_n = self.construct_matrices(current_V)

            # 3) Solve for psi_{n+1}
            psi_next = spla.spsolve(A_n, B_n @ psi_current)

            # ---- Compute energy at t_n (or at t_{n+1}, your choice) ----
            # Build Hamiltonian operator in discrete form:
            # Kinetic part ~ - D2_n, plus potential part diag(current_V).
            # (Make sure your sign conventions match your matrix definitions!)

            # Kinetic is typically: -D2. But in your code, 'D2_n' might already be +1/dx^2,
            # so check signs. If your Hamiltonian is "H = -D2 + diag(V)"
            # then do something like:
            H_kin = -0.5 * D2_n  # if your code's D2 is +1/dx^2
            H_pot = sp.diags(current_V, 0, shape=(self.N, self.N))
            H_n = H_kin + H_pot  # total discrete Hamiltonian

            # Convert psi_next into a 1D NumPy array
            psi_vec = psi_next  # shape (N,)

            # Energy = <psi|H|psi>
            # For a discrete grid, sometimes you multiply by dx, depending on how you set up your discrete inner product.
            # Often the discrete dot product is already treated as an approximation to the integral.
            # If you want to be strict, do something like:
            # E_tn = np.vdot(psi_vec, H_n @ psi_vec)*self.dx
            # or omit *self.dx if your code is set up that way.

            E_tn = np.vdot(psi_vec, H_n @ psi_vec) * self.dx

            energies.append(E_tn)

            # ---------------------------------------------------------

            # store wavefunction
            wavefunctions.append(
                QuantumWavefunction1D(self.grid, psi_next, normalize=False)
            )
            psi_current = psi_next

        return wavefunctions, energies

    def plot_wavefunction(self, real_time_duration=10, fps=60):
        """
        Animates the evolution of the wavefunction over time.

        Parameters:
        -----------
        real_time_duration : float, optional
            The total duration of the animation in seconds (default is 10).
        fps : int, optional
            Frames per second for the animation (default is 60).
        """
        wavefunctions, _ = self.evolve()

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.set_xlabel("x")
        ax.set_ylabel("$\psi(x,t)$")
        title = ax.set_title(f"Time Evolution: t = {self.time_grid[0]:.2f}")

        # Get global min/max to prevent clipping
        psi_max = max(np.max(np.abs(w.psi)) for w in wavefunctions)
        ax.set_ylim(-1.2 * psi_max, 1.2 * psi_max)  # Set limits with margin

        # Plot lines for real, imaginary, and norm components
        (real_line,) = ax.plot(
            self.grid,
            np.real(wavefunctions[0].psi),
            linestyle="-.",
            label="Real(ψ)",
            color="b",
        )
        (imag_line,) = ax.plot(
            self.grid,
            np.imag(wavefunctions[0].psi),
            linestyle="--",
            label="Imag(ψ)",
            color="r",
        )
        (norm_line,) = ax.plot(
            self.grid,
            np.abs(wavefunctions[0].psi),
            linestyle="-",
            label="|ψ(x,t)|",
            color="k",
        )

        ax.legend()
        ax.grid()

        # Compute frame skipping to match real-world time
        total_sim_time = self.time_grid[-1] - self.time_grid[0]  # Full simulation time
        total_frames = len(self.time_grid)
        frames_to_skip = max(1, int(total_frames / (fps * real_time_duration)))

        def update(frame):
            """Update function for animation."""
            real_line.set_ydata(np.real(wavefunctions[frame].psi))
            imag_line.set_ydata(np.imag(wavefunctions[frame].psi))
            norm_line.set_ydata(np.abs(wavefunctions[frame].psi))
            title.set_text(f"Time Evolution: t = {self.time_grid[frame]:.2f}")
            return (
                real_line,
                imag_line,
                norm_line,
                title,
            )  # Return title to update it dynamically

        ani = animation.FuncAnimation(
            fig,
            update,
            frames=range(0, total_frames, frames_to_skip),
            interval=1000 / fps,
            blit=False,
        )
        plt.show()

    def plot_probability_density(self, real_time_duration=10, fps=60):
        """
        Animates the probability density |ψ(x,t)|² over time.

        Parameters:
        -----------
        real_time_duration : float, optional
            The total duration of the animation in seconds (default is 10).
        fps : int, optional
            Frames per second for the animation (default is 60).
        """

        wavefunctions, _ = self.evolve()

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.set_xlabel("x")
        ax.set_ylabel("$|\psi(x,t)|^2$")
        title = ax.set_title(
            f"Probability Density Evolution: t = {self.time_grid[0]:.2f}"
        )

        # Compute probability density range
        prob_max = max(np.max(np.abs(w.psi) ** 2) for w in wavefunctions)
        ax.set_ylim(0, 1.2 * prob_max)  # Set limits with margin

        # Plot probability density
        (prob_line,) = ax.plot(
            self.grid,
            np.abs(wavefunctions[0].psi) ** 2,
            label="$|\psi(x,t)|^2$",
            color="b",
        )

        ax.legend()
        ax.grid()

        # Compute frame skipping to match real-world time
        total_sim_time = self.time_grid[-1] - self.time_grid[0]  # Full simulation time
        total_frames = len(self.time_grid)
        frames_to_skip = max(
            1, int(total_frames / (fps * real_time_duration))
        )  # Skip frames dynamically

        def update(frame):
            """Update function for animation."""
            prob_line.set_ydata(np.abs(wavefunctions[frame].psi) ** 2)
            title.set_text(
                f"Probability Density Evolution: t = {self.time_grid[frame]:.2f}"
            )
            return prob_line, title  # Return title to update it dynamically

        ani = animation.FuncAnimation(
            fig,
            update,
            frames=range(0, total_frames, frames_to_skip),
            interval=1000 / fps,
            blit=False,
        )
        plt.show()

    def plot_energy(self, real_time_duration=10, fps=60):
        """
        Animates the expectation value of energy ⟨H⟩(t) as a function of time.

        Parameters:
        -----------
        real_time_duration : float, optional
            The total duration of the animation in seconds (default is 10).
        fps : int, optional
            Frames per second for the animation (default is 60).
        """
        # Make sure your evolve() method returns (wavefunctions, energies)
        wavefunctions, energies = self.evolve()

        # 1) Set up the figure and axes
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.set_xlabel("Time")
        ax.set_ylabel("Energy")

        # Set the title initially
        title = ax.set_title(f"Energy at t = {self.time_grid[0]:.2f}")

        # 2) Determine min/max energy for y-limits
        ener_min = min(energies)
        ener_max = max(energies)
        ax.set_xlim(self.time_grid[0], self.time_grid[-1])  # from t0 to t_final
        ax.set_ylim(0.95 * ener_min, 1.05 * ener_max)  # some margin

        # 3) Create an (initially empty) line object that we'll update
        (energy_line,) = ax.plot([], [], label="Energy")

        ax.legend()
        ax.grid(True)

        # 4) Figure out how many frames and how many to skip
        total_frames = len(self.time_grid)
        total_sim_time = self.time_grid[-1] - self.time_grid[0]
        frames_to_skip = max(1, int(total_frames / (fps * real_time_duration)))

        # 5) Define the update function for FuncAnimation
        def update(frame_index):
            # frame_index goes from 0, 1, 2, ...
            # We’ll use it to set data up to that frame

            # If the time dimension is large, you might do `frame_index * frames_to_skip`,
            # but since we pass `range(0, total_frames, frames_to_skip)` below,
            # `frame_index` is already skipping steps.
            current_time_index = frame_index

            # Slice the energies/time arrays up to current_time_index
            time_slice = self.time_grid[: current_time_index + 1]
            energy_slice = energies[: current_time_index + 1]

            # Update the line data
            energy_line.set_xdata(time_slice)
            energy_line.set_ydata(energy_slice)

            # Update the title
            ax.set_title(f"Energy at t = {self.time_grid[current_time_index]:.2f}")

            # Return the updated artists
            return energy_line, title

        # 6) Build the animation
        ani = animation.FuncAnimation(
            fig,
            update,
            frames=range(0, total_frames, frames_to_skip),
            interval=1000 / fps,
            blit=False,
        )

        plt.show()


# Class for tow dimensions==============================================================



class TISchrodinger2D:

    """
    Solves the Time-Independent Schrödinger Equation in 2D using a finite difference approach.
    """
    def __init__(self, x_grid, y_grid, V, num_eigenstates=3):

        """
        Initializes the solver for the 2D time-independent Schrödinger equation.

        Parameters:
        -----------
        x_grid : ndarray
            1D numpy array representing the spatial grid points along the x-axis.
        
        y_grid : ndarray
            1D numpy array representing the spatial grid points along the y-axis.
        
        V : function or ndarray
            - If callable, it should be a function V(x, y) that returns the potential at each point.
            - If an ndarray, it should match the shape (Nx, Ny) where Nx and Ny are the lengths of x_grid and y_grid.
        
        num_eigenstates : int, optional
            Number of eigenstates to compute. Default is 3.
        """
         
        self.x_grid = np.array(x_grid)
        self.y_grid = np.array(y_grid)
        self.dx = x_grid[1] - x_grid[0]
        self.dy = y_grid[1] - y_grid[0]
        self.Nx = len(x_grid)
        self.Ny = len(y_grid)
        self.num_eigenstates = num_eigenstates

        X, Y = np.meshgrid(self.x_grid, self.y_grid, indexing="ij")

        if callable(V):
            self.V = V(X, Y)
        else:
            self.V = np.array(V)
            if self.V.shape != (self.Nx, self.Ny):
                raise ValueError("Potential must match grid shape.")

        self.H = self._construct_hamiltonian()
        self.eigenvalues, self.eigenfunctions = self._solve_eigenproblem()

    def _construct_1d_laplacian(self, N, d):

        """
        Constructs a 1D Laplacian matrix using central finite differences.

        Parameters:
        -----------
        N : int
            Number of grid points.
        
        d : float
            Grid spacing.

        Returns:
        --------
        scipy.sparse.csr_matrix
            The discretized 1D Laplacian operator scaled by -1/(2*d^2).
        """
        main_diag = -2.0 * np.ones(N)
        off_diag = np.ones(N - 1)
        lap = sp.diags([off_diag, main_diag, off_diag], [-1, 0, 1], format="csr")
        return -lap / (2.0 * d**2)

    def _construct_hamiltonian(self):
        
        """
        Constructs the 2D Hamiltonian matrix using Kronecker products of 1D Laplacians.

        Returns:
        --------
        scipy.sparse.csr_matrix
            The discretized Hamiltonian operator including kinetic and potential energy terms.
        """

        Hx = self._construct_1d_laplacian(self.Nx, self.dx)
        Hy = self._construct_1d_laplacian(self.Ny, self.dy)

        Ix = sp.identity(self.Nx, format="csr")
        Iy = sp.identity(self.Ny, format="csr")

        Lx = sp.kron(Iy, Hx, format="csr")
        Ly = sp.kron(Hy, Ix, format="csr")

        kinetic = Lx + Ly
        potential = sp.diags(self.V.ravel(), 0, format="csr")

        return kinetic + potential

    def _solve_eigenproblem(self):

        """
        Solves the eigenvalue problem for the Hamiltonian to obtain eigenstates and eigenvalues.

        Returns:
        --------
        tuple
            (eigenvalues, eigenfunctions) where:
            - eigenvalues: ndarray of computed energy eigenvalues.
            - eigenfunctions: list of QuantumWavefunction2D objects.
        """

        eigenvals, eigenvecs = spla.eigsh(
            self.H, k=self.num_eigenstates, which="SM", tol=1e-6
        )
        wavefunctions = [
            QuantumWavefunction2D(
                self.x_grid, self.y_grid, eigenvecs[:, i].reshape((self.Nx, self.Ny))
            )
            for i in range(self.num_eigenstates)
        ]
        return eigenvals, wavefunctions

    def plot_eigenstates(self):
        """
        Plots the computed eigenstates in 3D surface plots.
        The plots show both the real part of the wavefunction and the probability density.
        """
        x, y = self.x_grid, self.y_grid
        X, Y = np.meshgrid(x, y, indexing="ij")

        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=["Real Part", "Probability Density"],
            specs=[[{"type": "surface"}, {"type": "surface"}]],
        )

        def get_surface(psi):
            return np.real(psi), np.abs(psi) ** 2

        sliders = []
        for i, wf in enumerate(self.eigenfunctions):
            real, prob = get_surface(wf.psi)
            for j, data in enumerate([real, prob]):
                visible = i == 0
                fig.add_trace(
                    go.Surface(
                        z=data.T,
                        x=x,
                        y=y,
                        colorscale="Viridis",
                        showscale=False,
                        visible=visible,
                        name=f"State {i}",
                    ),
                    row=1,
                    col=j + 1,
                )
            sliders.append(
                {
                    "label": f"State {i}",
                    "method": "update",
                    "args": [
                        {
                            "visible": [
                                k // 2 == i for k in range(2 * self.num_eigenstates)
                            ]
                        },
                        {
                            "title": f"Eigenstate {i} (Energy = {self.eigenvalues[i]:.3f})"
                        },
                    ],
                }
            )

        fig.update_layout(
            title=f"Eigenstate 0 (Energy = {self.eigenvalues[0]:.3f})",
            sliders=[{"active": 0, "pad": {"t": 50}, "steps": sliders}],
            height=600,
        )

        fig.show()

    def plot_potential(self):
        """
        Plots the 2D potential function V(x, y) as a 3D surface plot.
        """
        fig = go.Figure(
            data=[
                go.Surface(
                    z=self.V.T, x=self.x_grid, y=self.y_grid, colorscale="Viridis"
                )
            ],
        )
        fig.update_layout(
            title="Potential V(x, y)",
            scene=dict(zaxis_title="V(x,y)", xaxis_title="x", yaxis_title="y"),
            height=600,
        )
        fig.show()



#=======================================================================================


class TDSchrodinger2D:

    """
    Solves the time-dependent Schrödinger equation in 2D using the Crank-Nicholson method.
    
    Attributes:
        x_grid (np.ndarray): Discretized x-axis grid points.
        y_grid (np.ndarray): Discretized y-axis grid points.
        time_grid (np.ndarray): Discretized time grid points.
        psi_0 (QuantumWavefunction2D): Initial wavefunction.
        V_func (callable): Function defining the time-dependent potential V(x, y, t).
        time_independent (bool): Whether the potential is time-independent.
        dtype (type): Data type for numerical computation (default: np.complex128).
        Nx, Ny, Nt (int): Number of grid points in x, y, and time dimensions.
        dx, dy, dt (float): Grid spacings in x, y, and time dimensions.
        N (int): Total number of spatial grid points (Nx * Ny).
        X, Y (np.ndarray): Meshgrid representations of x and y coordinates.
        L (scipy.sparse matrix): Discrete Laplacian operator.
        lu_solver (scipy.sparse.linalg factorized matrix): LU decomposition for efficient solving.
    """
    def __init__(
        self,
        x_grid,
        y_grid,
        time_grid,
        psi_0,
        V_func,
        dtype=np.complex128,
        time_independent=False,
    ):
        
        """
        Initializes the solver for the 2D time-dependent Schrödinger equation.
        
        Args:
            x_grid (array-like): Grid points along the x-axis.
            y_grid (array-like): Grid points along the y-axis.
            time_grid (array-like): Time steps for evolution.
            psi_0 (QuantumWavefunction2D): Initial wavefunction.
            V_func (callable): Function defining the potential V(x, y, t).
            dtype (type, optional): Data type for computation (default: np.complex128).
            time_independent (bool, optional): If True, assumes V(x,y,t) is time-independent.
        """
        self.x_grid = np.array(x_grid)
        self.y_grid = np.array(y_grid)
        self.time_grid = np.array(time_grid)
        self.psi_0 = psi_0
        self.V_func = V_func
        self.time_independent = time_independent

        self.Nx = len(x_grid)
        self.Ny = len(y_grid)
        self.Nt = len(time_grid)
        self.dx = x_grid[1] - x_grid[0]
        self.dy = y_grid[1] - y_grid[0]
        self.dt = time_grid[1] - time_grid[0]

        self.N = self.Nx * self.Ny
        self.dtype = dtype

        self.X, self.Y = np.meshgrid(self.x_grid, self.y_grid, indexing="ij")
        self.L = self._construct_laplacian()
        self.lu_solver = None  # Will be set if time_independent

    def _flatten(self, psi):

        """Flattens a 2D wavefunction array into a 1D vector."""
        return psi.ravel()

    def _unflatten(self, psi_flat):

        """Reshapes a 1D wavefunction vector into a 2D array."""

        return psi_flat.reshape((self.Nx, self.Ny))

    def _construct_laplacian(self):

        """
        Constructs the discrete Laplacian operator using finite difference approximations.
        
        Returns:
            scipy.sparse.csr_matrix: Sparse matrix representation of the Laplacian.
        """
        Ix = sp.eye(self.Nx, format="csr", dtype=self.dtype)
        Iy = sp.eye(self.Ny, format="csr", dtype=self.dtype)

        Dx = (
            sp.diags(
                [1, -2, 1],
                [-1, 0, 1],
                shape=(self.Nx, self.Nx),
                format="csr",
                dtype=self.dtype,
            )
            / self.dx**2
        )
        Dy = (
            sp.diags(
                [1, -2, 1],
                [-1, 0, 1],
                shape=(self.Ny, self.Ny),
                format="csr",
                dtype=self.dtype,
            )
            / self.dy**2
        )

        Lx = sp.kron(Iy, Dx, format="csr")
        Ly = sp.kron(Dy, Ix, format="csr")

        return Lx + Ly

    def _construct_cn_matrices(self, V_t):

        """
        Constructs the Crank-Nicholson matrices A and B for time evolution.
        
        Args:
            V_t (np.ndarray): Potential energy at time step t.
        
        Returns:
            tuple: (A, B) matrices as scipy.sparse.csc_matrix.
        """
         
        V_diag = sp.diags(V_t.ravel(), 0, format="csr")
        H = -0.5 * self.L + V_diag
        I = sp.eye(self.N, format="csr", dtype=self.dtype)

        A = I + 1j * self.dt / 2 * H
        B = I - 1j * self.dt / 2 * H
        return A.tocsc(), B.tocsc()

    def evolve(self):

        """
        Evolves the wavefunction over time using the Crank-Nicholson method.
        
        Returns:
            list of QuantumWavefunction2D: Wavefunctions at each time step.
        """
        
        psi_n = self._flatten(self.psi_0.psi.copy().astype(self.dtype))
        wavefunctions = [self.psi_0]

        A, B = None, None
        if self.time_independent:
            V0 = self.V_func(self.X, self.Y, self.time_grid[0])
            A, B = self._construct_cn_matrices(V0)
            self.lu_solver = spla.splu(A)

        for n in range(1, self.Nt):
            t_n = self.time_grid[n - 1]
            V_t = self.V_func(self.X, self.Y, t_n).astype(self.dtype)

            if not self.time_independent:
                A, B = self._construct_cn_matrices(V_t)
                lu_solver = spla.splu(A)
            else:
                lu_solver = self.lu_solver

            rhs = B @ psi_n
            psi_np1 = lu_solver.solve(rhs)

            psi_n = psi_np1
            wf = QuantumWavefunction2D(
                self.x_grid, self.y_grid, self._unflatten(psi_np1)
            )
            wavefunctions.append(wf)

        return wavefunctions

    
    def plot_wavefunction(self, wavefunctions, save_as=None):
        """
        Visualizes the real and imaginary parts of the wavefunction over time.

        Args:
            wavefunctions (list of QuantumWavefunction2D): List of wavefunctions at each time step.
            save_as (str, optional): Filename to save the output. If ends in .png, saves an image.
                                    If ends in .gif, saves an animated GIF.
        """
        x, y = self.x_grid, self.y_grid
        total_time = self.time_grid[-1] - self.time_grid[0]

        # Rango de valores para Re(ψ) e Im(ψ)
        zmin = min(np.min(np.real(w.psi)) for w in wavefunctions)
        zmax = max(np.max(np.real(w.psi)) for w in wavefunctions)
        izmin = min(np.min(np.imag(w.psi)) for w in wavefunctions)
        izmax = max(np.max(np.imag(w.psi)) for w in wavefunctions)

        # Inicializar la figura con subplots
        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=["Re(ψ)", "Im(ψ)"],
            specs=[[{"type": "surface"}, {"type": "surface"}]],
        )

        # Primer frame (t=0)
        initial_re = np.real(wavefunctions[0].psi).T
        initial_im = np.imag(wavefunctions[0].psi).T

        fig.add_trace(
            go.Surface(z=initial_re, x=x, y=y, colorscale="Viridis", showscale=False, cmin=zmin, cmax=zmax),
            row=1, col=1
        )
        fig.add_trace(
            go.Surface(z=initial_im, x=x, y=y, colorscale="Viridis", showscale=False, cmin=izmin, cmax=izmax),
            row=1, col=2
        )

        # Crear frames para animación
        frames = [
            go.Frame(
                data=[
                    go.Surface(z=np.real(w.psi).T, x=x, y=y, cmin=zmin, cmax=zmax, colorscale="Viridis", showscale=False),
                    go.Surface(z=np.imag(w.psi).T, x=x, y=y, cmin=izmin, cmax=izmax, colorscale="Viridis", showscale=False),
                ],
                name=f"t={self.time_grid[i]:.2f}",
            )
            for i, w in enumerate(wavefunctions)
        ]

        fig.frames = frames

        # Configuración de animación
        fig.update_layout(
            updatemenus=[
                {
                    "type": "buttons",
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [None, {"frame": {"duration": total_time / len(wavefunctions) * 1000}, "fromcurrent": True}],
                        },
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [[None], {"mode": "immediate", "frame": {"duration": 0}}],
                        },
                    ],
                }
            ],
            title="Wavefunction Components Over Time",
            height=600,
            scene=dict(zaxis=dict(range=[zmin, zmax]), xaxis=dict(range=[x.min(), x.max()]), yaxis=dict(range=[y.min(), y.max()])),
            scene2=dict(zaxis=dict(range=[izmin, izmax]), xaxis=dict(range=[x.min(), x.max()]), yaxis=dict(range=[y.min(), y.max()])),
        )

        fig.show()

        # Si no se especifica un archivo de salida, terminamos aquí
        if not save_as:
            return

        # Crear directorio de salida
        save_dir = os.path.join(os.path.dirname(__file__), "images")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, save_as)

        if save_as.endswith(".png"):
            pio.write_image(fig, save_path)
            print(f"✅ Imagen guardada en: {save_path}")

        elif save_as.endswith(".gif"):
            images = []
            temp_dir = os.path.join(save_dir, "temp_frames")
            os.makedirs(temp_dir, exist_ok=True)

            for i, w in enumerate(wavefunctions):
                temp_fig = make_subplots(rows=1, cols=2, subplot_titles=["Re(ψ)", "Im(ψ)"], specs=[[{"type": "surface"}, {"type": "surface"}]])

                temp_fig.add_trace(
                    go.Surface(z=np.real(w.psi).T, x=x, y=y, colorscale="Viridis", showscale=False, cmin=zmin, cmax=zmax),
                    row=1, col=1
                )
                temp_fig.add_trace(
                    go.Surface(z=np.imag(w.psi).T, x=x, y=y, colorscale="Viridis", showscale=False, cmin=izmin, cmax=izmax),
                    row=1, col=2
                )

                frame_path = os.path.join(temp_dir, f"frame_{i}.png")
                pio.write_image(temp_fig, frame_path)
                images.append(imageio.imread(frame_path))

            # Ajuste dinámico de duración del GIF
            duration_per_frame = total_time / len(wavefunctions)
            imageio.mimsave(save_path, images, duration=duration_per_frame)
            print(f"🎥 GIF guardado en: {save_path}")

            # Eliminar archivos temporales
            for frame_file in os.listdir(temp_dir):
                os.remove(os.path.join(temp_dir, frame_file))
            os.rmdir(temp_dir)

        return fig

    def plot_probability_density(self, wavefunctions, save_as=None):
        """
        Visualizes the probability density |ψ|² over time.
        
        Args:
            wavefunctions (list of QuantumWavefunction2D): List of wavefunctions at each time step.
            save_as (str, optional): Filename to save the output. If ends in .png, saves an image.
                                    If ends in .gif, saves an animated GIF.
        """

        x, y = self.x_grid, self.y_grid
        total_time = self.time_grid[-1] - self.time_grid[0]
        frame_duration = int((total_time / len(wavefunctions)) * 1000)

        zmin = min(np.min(np.abs(w.psi) ** 2) for w in wavefunctions)
        zmax = max(np.max(np.abs(w.psi) ** 2) for w in wavefunctions)

        initial_prob = np.abs(wavefunctions[0].psi) ** 2

        fig = go.Figure(
            data=[
                go.Surface(
                    z=initial_prob.T,
                    x=x,
                    y=y,
                    cmin=zmin,
                    cmax=zmax,
                    colorscale="Viridis",
                    showscale=False,
                )
            ]
        )

        frames = [
            go.Frame(
                data=[
                    go.Surface(
                        z=(np.abs(w.psi) ** 2).T,
                        x=x,
                        y=y,
                        cmin=zmin,
                        cmax=zmax,
                        colorscale="Viridis",
                        showscale=False,
                    )
                ],
                name=f"t={self.time_grid[i]:.2f}",
            )
            for i, w in enumerate(wavefunctions)
        ]

        fig.frames = frames

        fig.update_layout(
            updatemenus=[
                {
                    "type": "buttons",
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {
                                        "duration": frame_duration,
                                        "redraw": True,
                                    },
                                    "fromcurrent": True,
                                    "transition": {"duration": frame_duration // 2},
                                },
                            ],
                        },
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [
                                [None],
                                {
                                    "mode": "immediate",
                                    "frame": {"duration": 0},
                                    "transition": {"duration": 0},
                                },
                            ],
                        },
                    ],
                }
            ],
            title="Probability Density Over Time",
            height=600,
            scene=dict(
                zaxis=dict(range=[zmin, zmax]),
                xaxis=dict(range=[x.min(), x.max()]),
                yaxis=dict(range=[y.min(), y.max()]),
            ),
        )

        fig.show()

        

        # Si no se especifica un archivo, terminamos aquí
        if not save_as:
            return

        # Directorio de salida
        save_dir = os.path.join(os.path.dirname(__file__), "images")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, save_as)

        if save_as.endswith(".png"):
            pio.write_image(fig, save_path)
            print(f"Guardado como imagen: {save_path}")

        elif save_as.endswith(".gif"):
            images = []
            frame_files = []

            for i, w in enumerate(wavefunctions):
                frame_path = os.path.join(save_dir, f"frame_{i}.png")
                temp_fig = go.Figure(data=[
                    go.Surface(
                        z=(np.abs(w.psi) ** 2).T,
                        x=x,
                        y=y,
                        colorscale="Viridis",
                    )
                ])
                pio.write_image(temp_fig, frame_path)
                images.append(imageio.imread(frame_path))
                frame_files.append(frame_path)

            if images:
                print(f"Generando GIF con {len(images)} frames...")
                imageio.mimsave(save_path, images, duration=0.15)
                print(f"Guardado GIF: {save_path}")

                # Borrar imágenes temporales después de crear el GIF
                for file in frame_files:
                    os.remove(file)

            else:
                print("Error: No se generaron frames para el GIF.")