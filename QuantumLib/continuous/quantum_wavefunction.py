import numpy as np


class QuantumWavefunction1D:
    """
    Represents a quantum wavefunction in either position or momentum space.
    
    Attributes:
        grid (np.ndarray): The spatial or momentum grid.
        psi (np.ndarray): The wavefunction values on the grid.
        dx (float): The spacing between grid points.
        N (int): Number of grid points.
        momentum_space (bool): Indicates whether the wavefunction is in momentum space.
    """
    def __init__(self, grid, psi=None, momentum_space=False, normalize=True):

        """
        Initializes a quantum wavefunction.
        
        Args:
            grid (np.ndarray): The spatial or momentum grid.
            psi (np.ndarray, optional): The initial wavefunction values. Defaults to a zero wavefunction.
            momentum_space (bool, optional): Whether the wavefunction is in momentum space. Defaults to False.
            normalize (bool, optional): Whether to normalize the wavefunction upon initialization. Defaults to True.
        """
        self.grid = grid
        self.dx = self.grid[1] - self.grid[0]
        self.N = len(self.grid)
        self.momentum_space = momentum_space

        if psi is None:
            self.psi = np.zeros(self.N, dtype=np.complex128)
        else:
            if len(psi) != self.N:
                raise ValueError("psi must have the same length as grid.")
            self.psi = np.array(psi, dtype=np.complex128)

        if normalize:
            self.normalize()

    def normalize(self):
        """
        Normalizes the wavefunction to ensure its total probability is 1.
        
        Raises:
            ValueError: If the wavefunction is zero everywhere.
        
        Returns:
            QuantumWavefunction1D: The normalized wavefunction.
        """
        norm = np.sqrt(np.trapezoid(np.abs(self.psi) ** 2, self.grid))
        if norm == 0:
            raise ValueError("Cannot normalize a zero wavefunction.")
        self.psi /= norm
        return self

    def inner_product(self, other):
        """
        Computes the inner product ⟨self|other⟩.
        
        Args:
            other (QuantumWavefunction1D): Another wavefunction.
        
        Raises:
            TypeError: If other is not a QuantumWavefunction1D.
            ValueError: If wavefunctions are not in the same space.
        
        Returns:
            complex: The inner product result.
        """
        if not isinstance(other, QuantumWavefunction1D):
            raise TypeError("Inner product requires another QuantumWavefunction1D.")
        if self.momentum_space != other.momentum_space:
            raise ValueError(
                "Wavefunctions must be in the same space to compute the inner product."
            )
        return np.trapezoid(np.conj(self.psi) * other.psi, self.grid)

    def switch_to_momentum_space(self):
        """
        Converts the wavefunction to momentum space.
        
        Returns:
            QuantumWavefunction1D: The wavefunction in momentum space.
        """

        if self.momentum_space:
            return self  # Already in momentum space
        k_grid = np.fft.fftshift(np.fft.fftfreq(self.N, d=self.dx) * 2 * np.pi)
        psi_k = np.fft.fftshift(np.fft.fft(self.psi)) * self.dx / np.sqrt(2 * np.pi)
        return QuantumWavefunction1D(k_grid, psi_k, momentum_space=True)

    def switch_to_position_space(self):
        """
        Converts the wavefunction back to position space.
        
        Returns:
            QuantumWavefunction1D: The wavefunction in position space.
        """

        if not self.momentum_space:
            return self  # Already in position space
        x_grid = np.fft.fftshift(np.fft.fftfreq(self.N, d=1 / (self.N * self.dx)))
        psi_x = (
            np.fft.ifft(np.fft.ifftshift(self.psi))
            * (self.N / self.dx)
            / np.sqrt(2 * np.pi)
        )
        return QuantumWavefunction1D(x_grid, psi_x, momentum_space=False)

    def in_momentum(self):
        """
        Checks if the wavefunction is in momentum space.
        
        Returns:
            bool: True if in momentum space, False otherwise.
        """
        return self.momentum_space

    def expectation_value(self, operator):
        """
        Computes the expectation value ⟨ψ|O|ψ⟩ for a given operator.
        
        Args:
            operator (function): A function representing the operator in the grid.
        
        Returns:
            float: The expectation value.
        """
        return np.trapezoid(np.conj(self.psi) * operator(self.grid) * self.psi, self.grid)
        return np.trapezoid(
            np.conj(self.psi) * operator(self.grid) * self.psi, self.grid
        )

    def apply_operator(self, operator_func):
        """
        Applies a pointwise operator to the wavefunction.
        
        Args:
            operator_func (function): A function representing the operator.
        
        Returns:
            QuantumWavefunction1D: The transformed wavefunction.
        """
        return QuantumWavefunction1D(
            self.grid, operator_func(self.grid) * self.psi, self.momentum_space
        )

    def apply_momentum_operator(self):
        """
        Applies the momentum operator -iħ d/dx in momentum space.
        
        Raises:
            ValueError: If the wavefunction is not in momentum space.
        
        Returns:
            QuantumWavefunction1D: The transformed wavefunction.
        """
        if not self.momentum_space:
            raise ValueError("Momentum operator can only be applied in momentum space.")
        psi_k_new = 1j * self.grid * self.psi
        return QuantumWavefunction1D(self.grid, psi_k_new, momentum_space=True)

    def __add__(self, other):
        """
        Adds two wavefunctions.
        
        Args:
            other (QuantumWavefunction1D): Another wavefunction.
        
        Raises:
            ValueError: If wavefunctions have different grids or sizes.
        
        Returns:
            QuantumWavefunction1D: The resulting sum.
        """
        if isinstance(other, QuantumWavefunction1D):
            if self.N != other.N:
                raise ValueError("Wavefunctions must have the same length to be added.")
            if not np.array_equal(self.grid, other.grid):
                raise ValueError(
                    "Wavefunctions must be defined on the same grid to be added."
                )
            if self.N != other.N:
                raise ValueError("Wavefunctions must have the same length to be added.")
            return QuantumWavefunction1D(
                self.grid, self.psi + other.psi, self.momentum_space
            )
        else:
            return NotImplemented

    def __mul__(self, scalar):
        """
        Multiplies the wavefunction by a scalar.
        
        Args:
            scalar (int, float, complex): The scalar value.
        
        Returns:
            QuantumWavefunction1D: The scaled wavefunction.
        """
        if isinstance(scalar, (int, float, complex)):
            return QuantumWavefunction1D(
                self.grid, self.psi * scalar, self.momentum_space
            )
        else:
            return NotImplemented

    def __neg__(self):
        """
        Negates the wavefunction.
        
        Returns:
            QuantumWavefunction1D: The negated wavefunction.
        """
        return QuantumWavefunction1D(self.grid, -self.psi, self.momentum_space)
    

#===================================================================================


class QuantumWavefunction2D:

    """
    Represents a 2D quantum wavefunction in either position or momentum space.
    
    Attributes:
        x_grid (np.ndarray): Discretized grid along the x-axis.
        y_grid (np.ndarray): Discretized grid along the y-axis.
        dx (float): Grid spacing in the x-direction.
        dy (float): Grid spacing in the y-direction.
        Nx (int): Number of grid points in the x-direction.
        Ny (int): Number of grid points in the y-direction.
        psi (np.ndarray): Complex-valued wavefunction values on the grid.
        momentum_space (bool): Indicates whether the wavefunction is in momentum space.
    """

    def __init__(self, x_grid, y_grid, psi=None, momentum_space=False, normalize=True):

        """
        Initializes a 2D quantum wavefunction.
        
        Args:
            x_grid (array-like): Grid points along the x-axis.
            y_grid (array-like): Grid points along the y-axis.
            psi (np.ndarray, optional): Initial wavefunction values. Defaults to None (zero wavefunction).
            momentum_space (bool, optional): Whether the wavefunction is in momentum space. Defaults to False.
            normalize (bool, optional): If True, the wavefunction is normalized upon initialization. Defaults to True.
        """
        self.x_grid = x_grid
        self.y_grid = y_grid
        self.dx = self.x_grid[1] - self.x_grid[0]
        self.dy = self.y_grid[1] - self.y_grid[0]
        self.Nx = len(self.x_grid)
        self.Ny = len(self.y_grid)
        self.momentum_space = momentum_space

        if psi is None:
            self.psi = np.zeros((self.Nx, self.Ny), dtype=np.complex128)
        else:
            if psi.shape != (self.Nx, self.Ny):
                raise ValueError("psi must have the same shape as the grid.")
            self.psi = np.array(psi, dtype=np.complex128)

        if normalize:
            self.normalize()

    def normalize(self):
        
        """
        Normalizes the 2D wavefunction such that its total probability integrates to 1.
        
        Raises:
            ValueError: If the wavefunction is zero everywhere and cannot be normalized.
        """
        prob_density = np.abs(self.psi) ** 2
        norm = np.sqrt(
            np.trapezoid(np.trapezoid(prob_density, self.y_grid, axis=1), self.x_grid)
        )
        if norm == 0:
            raise ValueError("Cannot normalize a zero wavefunction.")
        self.psi /= norm
        return self

    def inner_product(self, other):
         
        """
        Computes the inner product ⟨self|other⟩ between two wavefunctions.
        
        Args:
            other (QuantumWavefunction2D): Another wavefunction to compute the inner product with.
        
        Returns:
            complex: The computed inner product value.
        
        Raises:
            TypeError: If other is not an instance of QuantumWavefunction2D.
            ValueError: If wavefunctions are not in the same representation (position/momentum space).
        """
        if not isinstance(other, QuantumWavefunction2D):
            raise TypeError("Inner product requires another QuantumWavefunction2D.")
        if self.momentum_space != other.momentum_space:
            raise ValueError(
                "Wavefunctions must be in the same space to compute the inner product."
            )
        integrand = np.conj(self.psi) * other.psi
        return np.trapezoid(np.trapezoid(integrand, self.y_grid, axis=1), self.x_grid)

    def switch_to_position_space(self):
        """
        Converts the wavefunction to position space.
        
        Returns:
            QuantumWavefunction2D: The wavefunction in position space.
        """
        if not self.momentum_space:
            return self
        x_grid = np.fft.fftshift(np.fft.fftfreq(self.Nx, d=1 / (self.Nx * self.dx)))
        y_grid = np.fft.fftshift(np.fft.fftfreq(self.Ny, d=1 / (self.Ny * self.dy)))

        psi_x = (
            np.fft.ifft2(np.fft.ifftshift(self.psi))
            * (self.Nx * self.Ny / (self.dx * self.dy))
            / (2 * np.pi)
        )

        wf_pos = QuantumWavefunction2D(x_grid, y_grid, psi_x, momentum_space=False)
        return wf_pos

    def switch_to_momentum_space(self):
        """
        Converts the wavefunction to momentum space.
        
        Returns:
            QuantumWavefunction2D: The wavefunction in momentum space.
        """
        if self.momentum_space:
            return self
        kx_grid = np.fft.fftshift(np.fft.fftfreq(self.Nx, d=self.dx) * 2 * np.pi)
        ky_grid = np.fft.fftshift(np.fft.fftfreq(self.Ny, d=self.dy) * 2 * np.pi)

        psi_k = np.fft.fftshift(np.fft.fft2(self.psi)) * self.dx * self.dy / (2 * np.pi)

        wf_mom = QuantumWavefunction2D(kx_grid, ky_grid, psi_k, momentum_space=True)
        return wf_mom

    def in_momentum(self):
        """
        Checks if the wavefunction is in momentum space.
        
        Returns:
            bool: True if in momentum space, False otherwise.
        """
        return self.momentum_space
