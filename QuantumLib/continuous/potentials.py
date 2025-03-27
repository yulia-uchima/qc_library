import numpy as np


class TIPotentials_1d:

    """
    A collection of time-independent potential functions in 1D.
    """
    @staticmethod
    def infinite_square_well(x_grid, well_min=0.0, well_max=1.0, V0=1e6):

        """
        Defines an infinite square well potential.
        
        Parameters:
        x_grid (array-like): The spatial grid.
        well_min (float): The left boundary of the well.
        well_max (float): The right boundary of the well.
        V0 (float): The potential outside the well (simulating infinity with a large value).
        
        Returns:
        np.ndarray: The potential values at each grid point.
        """
        V = np.full_like(x_grid, V0, dtype=np.float64)
        V[(x_grid > well_min) & (x_grid < well_max)] = 0.0
        return V

    @staticmethod
    def finite_square_well(x_grid, well_min=0.0, well_max=1.0, V0=10):
        """
        Defines a finite square well potential.
        
        Parameters:
        x_grid (array-like): The spatial grid.
        well_min (float): The left boundary of the well.
        well_max (float): The right boundary of the well.
        V0 (float): The potential outside the well.
        
        Returns:
        np.ndarray: The potential values at each grid point.
        """
        V = np.full_like(x_grid, V0, dtype=np.float64)
        V[(x_grid > well_min) & (x_grid < well_max)] = 0.0
        return V

    @staticmethod
    def harmonic_oscillator(x_grid, k=1.0, x0=0.0):
        """
        Defines a harmonic oscillator potential.
        
        V(x) = 0.5 * k * (x - x0)^2
        
        Parameters:
        x_grid (array-like): The spatial grid.
        k (float): The spring constant.
        x0 (float): The center of the potential.
        
        Returns:
        np.ndarray: The potential values at each grid point.
        """
        return 0.5 * k * (x_grid - x0) ** 2

    @staticmethod
    def double_well(x_grid, a=1.0, b=5.0):
        """
        Defines a double-well potential.
        
        V(x) = a * x^4 - b * x^2
        
        Parameters:
        x_grid (array-like): The spatial grid.
        a (float): The quartic coefficient.
        b (float): The quadratic coefficient.
        
        Returns:
        np.ndarray: The potential values at each grid point.
        """
        return a * x_grid**4 - b * x_grid**2

    @staticmethod
    def barrier_potential(x_grid, center=0.0, width=0.1, height=20.0):
        """
        Defines a step barrier potential.
        
        Parameters:
        x_grid (array-like): The spatial grid.
        center (float): The location of the step.
        height (float): The potential height beyond the step.
        
        Returns:
        np.ndarray: The potential values at each grid point.
        """
        V = np.zeros_like(x_grid, dtype=np.float64)
        V[np.abs(x_grid - center) < width / 2] = height
        return V

    @staticmethod
    def step_barrier_potential(x_grid, center=0.0, height=20.0):
        """
        Defines a step barrier potential.
        
        Parameters:
        x_grid (array-like): The spatial grid.
        center (float): The location of the step.
        height (float): The potential height beyond the step.
        
        Returns:
        np.ndarray: The potential values at each grid point.
        """
        V = np.zeros_like(x_grid, dtype=np.float64)
        V[x_grid >= center] = height
        return V

    @staticmethod
    def gaussian_barrier(x_grid, center=0.0, sigma=0.1, height=20.0):
        """
        Defines a Gaussian-shaped barrier potential.
        
        V(x) = height * exp(-(x - center)^2 / (2 * sigma^2))
        
        Parameters:
        x_grid (array-like): The spatial grid.
        center (float): The center of the barrier.
        sigma (float): The standard deviation controlling barrier width.
        height (float): The peak height of the barrier.
        
        Returns:
        np.ndarray: The potential values at each grid point.
        """
        return height * np.exp(-((x_grid - center) ** 2) / (2 * sigma**2))

    @staticmethod
    def periodic_potential(x_grid, V0=10.0, k=2 * np.pi):
        """
        Defines a periodic cosine potential.
        
        V(x) = V0 * cos(kx)
        
        Parameters:
        x_grid (array-like): The spatial grid.
        V0 (float): The amplitude of the potential.
        k (float): The wave number determining periodicity.
        
        Returns:
        np.ndarray: The potential values at each grid point.
        """
        return V0 * np.cos(k * x_grid)
    
#===============================================================================

class TDPotentials_1d:
    """
    A collection of time-dependent (TD) potential energy functions in one dimension.
    Each method returns a function V(x, t) representing the potential at position x and time t.
    """

    @staticmethod
    def infinite_square_well_td(well_min=0.0, well_max=1.0, V0=1e6):
        """
        Returns a time-independent infinite square well potential function V(x, t).
        
        Parameters:
        - well_min: Left boundary of the well.
        - well_max: Right boundary of the well.
        - V0: Potential value outside the well.
        
        Returns:
        - A function V(x, t) representing the potential.
        """
        def V(x, t):
            return np.where((x > well_min) & (x < well_max), 0.0, V0)
        return V

    @staticmethod
    def finite_square_well_oscillating_walls(x0=0.5, L=1.0, A=0.2, omega=2 * np.pi, V0=10.0):
        """
        Returns a finite square well with oscillating walls as a function of time.
        
        Parameters:
        - x0: Center of the well.
        - L: Initial width of the well.
        - A: Amplitude of oscillation.
        - omega: Frequency of oscillation.
        - V0: Potential value outside the well.
        
        Returns:
        - A function V(x, t) representing the potential.
        """
        def V(x, t):
            width_t = L + A * np.sin(omega * t)
            well_min = x0 - width_t / 2
            well_max = x0 + width_t / 2
            return np.where((x > well_min) & (x < well_max), 0.0, V0)
        return V

    @staticmethod
    def harmonic_oscillator_td(k0=1.0, omega=1.0, x0=0.0):
        """
        Returns a harmonic oscillator potential with a time-dependent stiffness coefficient.
        
        Parameters:
        - k0: Base stiffness coefficient.
        - omega: Frequency of oscillation of k(t).
        - x0: Equilibrium position.
        
        Returns:
        - A function V(x, t) representing the potential.
        """
        def V(x, t):
            k_t = k0 * (1 + 0.2 * np.sin(omega * t))
            return 0.5 * k_t * (x - x0) ** 2
        return V

    @staticmethod
    def double_well_td(a=1.0, b=5.0, omega=0.5):
        """
        Returns a double-well potential with a time-dependent well depth.
        
        Parameters:
        - a: Coefficient of x^4 term.
        - b: Base coefficient of x^2 term.
        - omega: Frequency of oscillation of b(t).
        
        Returns:
        - A function V(x, t) representing the potential.
        """
        def V(x, t):
            b_t = b * (1 + 0.1 * np.cos(omega * t))
            return a * x**4 - b_t * x**2
        return V

    @staticmethod
    def moving_barrier_td(center0=0.0, speed=0.1, width=0.1, height=20.0):
        """
        Returns a rectangular barrier potential that moves over time.
        
        Parameters:
        - center0: Initial center position of the barrier.
        - speed: Velocity of movement.
        - width: Width of the barrier.
        - height: Height of the barrier.
        
        Returns:
        - A function V(x, t) representing the potential.
        """
        def V(x, t):
            center = center0 + speed * t
            return np.where(np.abs(x - center) < width / 2, height, 0.0)
        return V

    @staticmethod
    def moving_step_barrier(x0=0.0, v=0.1, height=20.0):
        """
        Returns a step potential that moves to the right over time.
        
        Parameters:
        - x0: Initial position of the step.
        - v: Velocity of movement.
        - height: Potential value after the step.
        
        Returns:
        - A function V(x, t) representing the potential.
        """
        def V(x, t):
            position = x0 + v * t
            return np.where(x >= position, height, 0.0)
        return V

    @staticmethod
    def gaussian_barrier_td(center0=0.0, sigma=0.1, height=20.0, omega=1.0):
        """
        Returns a Gaussian barrier potential with an oscillating height.
        
        Parameters:
        - center0: Center position of the Gaussian barrier.
        - sigma: Width parameter of the Gaussian.
        - height: Base height of the barrier.
        - omega: Frequency of oscillation of the height.
        
        Returns:
        - A function V(x, t) representing the potential.
        """
        def V(x, t):
            h_t = height * (1 + 0.3 * np.sin(omega * t))
            return h_t * np.exp(-((x - center0) ** 2) / (2 * sigma**2))
        return V

    @staticmethod
    def periodic_potential_td(V0=10.0, k=2 * np.pi, omega=1.0):
        """
        Returns a periodic potential that oscillates in time.
        
        Parameters:
        - V0: Amplitude of the potential.
        - k: Wave number.
        - omega: Frequency of time oscillation.
        
        Returns:
        - A function V(x, t) representing the potential.
        """
        def V(x, t):
            return V0 * np.cos(k * x - omega * t)
        return V



#-------------------------------------------------------------------------------

class TIPotentials2D:
    """
    A collection of static methods defining various time-independent (TI) potentials in 2D.
    Each method returns a function V(x, y) representing the potential at given coordinates.
    """

    @staticmethod
    def infinite_square_well_2d(x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, V0=1e6):
        """
        Defines a 2D infinite square well potential.

        Parameters:
        - x_min, x_max: Boundaries along the x-axis.
        - y_min, y_max: Boundaries along the y-axis.
        - V0: Potential outside the well (default: very large value to approximate infinity).

        Returns:
        - A function V(x, y) that gives the potential at position (x, y).
        """
        def V(x, y):
            mask = (x > x_min) & (x < x_max) & (y > y_min) & (y < y_max)
            return np.where(mask, 0.0, V0)

        return V

    @staticmethod
    def harmonic_oscillator_2d(kx=1.0, ky=1.0, x0=0.0, y0=0.0):
        """
        Defines a 2D harmonic oscillator potential.

        Parameters:
        - kx, ky: Spring constants along x and y directions.
        - x0, y0: Center of the potential.

        Returns:
        - A function V(x, y) representing the harmonic oscillator potential.
        """
        def V(x, y):
            return 0.5 * (kx * (x - x0) ** 2 + ky * (y - y0) ** 2)

        return V

    @staticmethod
    def gaussian_barrier_2d(x0=0.0, y0=0.0, sigma=0.1, height=20.0):
        """
        Defines a 2D Gaussian barrier potential.

        Parameters:
        - x0, y0: Center of the barrier.
        - sigma: Width of the Gaussian distribution.
        - height: Maximum potential value.

        Returns:
        - A function V(x, y) that defines the Gaussian barrier potential.
        """
        def V(x, y):
            return height * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2))

        return V

    @staticmethod
    def double_well_2d(a=1.0, b=5.0):
        """
        Defines a 2D double well potential along x and a harmonic potential along y.

        Parameters:
        - a: Strength of the quartic term in x.
        - b: Strength of the quadratic term in x.

        Returns:
        - A function V(x, y) representing the double well potential.
        """
        def V(x, y):
            return a * x**4 - b * x**2 + 0.5 * y**2

        return V

    @staticmethod
    def square_barrier_2d(x_min=-0.2, x_max=0.2, y_min=-0.2, y_max=0.2, height=20.0):
        """
        Defines a 2D square barrier potential.

        Parameters:
        - x_min, x_max: Boundaries along the x-axis.
        - y_min, y_max: Boundaries along the y-axis.
        - height: Potential value inside the barrier.

        Returns:
        - A function V(x, y) representing the square barrier potential.
        """
        def V(x, y):
            mask = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
            return np.where(mask, height, 0.0)

        return V

    @staticmethod
    def periodic_potential_2d(V0=10.0, kx=2 * np.pi, ky=2 * np.pi):
        """
        Defines a 2D periodic potential using cosine functions.

        Parameters:
        - V0: Amplitude of the potential.
        - kx, ky: Wavenumbers along the x and y directions.

        Returns:
        - A function V(x, y) defining the periodic potential.
        """
        def V(x, y):
            return V0 * (np.cos(kx * x) + np.cos(ky * y))

        return V

    @staticmethod
    def hydrogen_atom_2d(x0=0.0, y0=0.0, charge=1.0, epsilon=1e-3):
        """
        Defines a 2D Coulomb potential for a hydrogen-like atom.

        Parameters:
        - x0, y0: Center of the potential (nucleus position).
        - charge: Nuclear charge (default: +1).
        - epsilon: Small parameter to prevent singularity at r = 0.

        Returns:
        - A function V(x, y) representing the Coulomb potential.
        """
        def V(x, y):
            r = np.sqrt((x - x0) ** 2 + (y - y0) ** 2 + epsilon**2)
            return -charge / r

        return V

#---------------------------------------------------------------------------------

class TDPotentials2D:
    """
    A collection of time-dependent (TD) 2D potential functions used in quantum mechanics simulations.
    Each method returns a function V(x, y, t) representing the potential at a given (x, y, t).
    """

    @staticmethod
    def infinite_square_well_2d_td(x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, V0=1e6):
        """
        Defines a time-independent 2D infinite square well potential.
        
        Parameters:
        - x_min, x_max: Boundaries in the x-direction.
        - y_min, y_max: Boundaries in the y-direction.
        - V0: Potential value outside the well (high to approximate infinity).
        
        Returns:
        - Function V(x, y, t) representing the potential.
        """
        def V(x, y, t):
            mask = (x > x_min) & (x < x_max) & (y > y_min) & (y < y_max)
            return np.where(mask, 0.0, V0)
        return V

    @staticmethod
    def harmonic_oscillator_2d_td(kx=1.0, ky=1.0, x0=0.0, y0=0.0, omega=1.0):
        """
        Defines a time-dependent 2D harmonic oscillator potential with oscillating stiffness.
        
        V(x, y, t) = 0.5 * [kx(t) * (x - x0)^2 + ky(t) * (y - y0)^2],
        where kx(t) = kx * (1 + 0.1 * sin(ωt)), and similarly for ky.
        
        Parameters:
        - kx, ky: Initial stiffness coefficients for x and y directions.
        - x0, y0: Center of the potential.
        - omega: Frequency of stiffness oscillation.
        
        Returns:
        - Function V(x, y, t) representing the potential.
        """
        def V(x, y, t):
            kx_t = kx * (1 + 0.1 * np.sin(omega * t))
            ky_t = ky * (1 + 0.1 * np.sin(omega * t))
            return 0.5 * (kx_t * (x - x0) ** 2 + ky_t * (y - y0) ** 2)
        return V

    @staticmethod
    def gaussian_barrier_2d_td(x0=0.0, y0=0.0, sigma=0.1, height=20.0, omega=2 * np.pi):
        """
        Defines a 2D Gaussian barrier with time-dependent height.
        
        V(x, y, t) = h(t) * exp(-((x - x0)^2 + (y - y0)^2) / (2 * sigma^2)),
        where h(t) = height * (1 + 0.2 * sin(ωt)).
        
        Parameters:
        - x0, y0: Center of the Gaussian barrier.
        - sigma: Width of the Gaussian function.
        - height: Maximum height of the barrier.
        - omega: Frequency of height oscillation.
        
        Returns:
        - Function V(x, y, t) representing the potential.
        """
        def V(x, y, t):
            h_t = height * (1 + 0.2 * np.sin(omega * t))
            return h_t * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2))
        return V

    @staticmethod
    def moving_barrier_2d(x0=0.0, y0=0.0, vx=0.1, vy=0.0, sigma=0.1, height=20.0):
        """
        Defines a Gaussian barrier moving in the xy-plane with velocity (vx, vy).
        
        Parameters:
        - x0, y0: Initial position of the barrier.
        - vx, vy: Velocities in the x and y directions.
        - sigma: Width of the Gaussian function.
        - height: Maximum height of the barrier.
        
        Returns:
        - Function V(x, y, t) representing the potential.
        """
        def V(x, y, t):
            xc = x0 + vx * t
            yc = y0 + vy * t
            return height * np.exp(-((x - xc) ** 2 + (y - yc) ** 2) / (2 * sigma**2))
        return V

    @staticmethod
    def periodic_potential_2d_td(V0=10.0, kx=2 * np.pi, ky=2 * np.pi, omega=2 * np.pi):
        """
        Defines a time-dependent periodic potential in 2D.
        
        V(x, y, t) = V0 * [cos(kx * x - ωt) + cos(ky * y - ωt)].
        
        Parameters:
        - V0: Amplitude of the potential.
        - kx, ky: Spatial frequency in x and y directions.
        - omega: Temporal frequency.
        
        Returns:
        - Function V(x, y, t) representing the potential.
        """
        def V(x, y, t):
            return V0 * (np.cos(kx * x - omega * t) + np.cos(ky * y - omega * t))
        return V

    @staticmethod
    def expanding_well_2d(x0=0.0, y0=0.0, Lx=1.0, Ly=1.0, Ax=0.2, Ay=0.2, omega=2 * np.pi, V0=1e6):
        """
        Defines a 2D square well with oscillating boundaries.
        
        The well expands and contracts in both x and y directions:
        - Lx(t) = Lx + Ax * sin(ωt)
        - Ly(t) = Ly + Ay * sin(ωt)
        
        Parameters:
        - x0, y0: Center of the well.
        - Lx, Ly: Initial widths of the well in x and y directions.
        - Ax, Ay: Amplitudes of oscillation in x and y directions.
        - omega: Frequency of boundary oscillation.
        - V0: Potential outside the well (high to approximate infinity).
        
        Returns:
        - Function V(x, y, t) representing the potential.
        """
        def V(x, y, t):
            wx = Lx + Ax * np.sin(omega * t)
            wy = Ly + Ay * np.sin(omega * t)
            xmin = x0 - wx / 2
            xmax = x0 + wx / 2
            ymin = y0 - wy / 2
            ymax = y0 + wy / 2
            inside = (x > xmin) & (x < xmax) & (y > ymin) & (y < ymax)
            return np.where(inside, 0.0, V0)
        return V

