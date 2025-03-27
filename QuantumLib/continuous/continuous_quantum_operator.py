import types

import numpy as np
from quantum_wavefunction import QuantumWavefunction


import types

import numpy as np
from quantum_wavefunction import QuantumWavefunction


class QuantumOperator:
    """
    A class that provides quantum mechanical operators for wavefunctions, 
    including momentum, Hamiltonian, and expectation values.
    """

    @staticmethod
    def momentum_in_space(psi, hbar=1):
        """
        Apply the momentum operator (-iħ d/dx) using finite differences.

        Parameters:
        psi (QuantumWavefunction): The wavefunction in position space.
        hbar (float, optional): Reduced Planck's constant, defaults to 1.

        Returns:
        QuantumWavefunction: The new wavefunction after applying the momentum operator.

        Raises:
        ValueError: If the wavefunction is in momentum space.
        """
        if psi.momentum_space:
            raise ValueError(
                "Wavefunction must be in position space to apply the momentum operator."
            )
        new_psi = -1j * np.gradient(psi.psi, psi.dx)
        return QuantumWavefunction(
            psi.grid, new_psi, psi.momentum_space, normalize=False
        )

    @staticmethod
    def hamiltonian(psi, V):
        """
        Apply the Hamiltonian operator H = -1/2 d²/dx² + V(x).

        Parameters:
        psi (QuantumWavefunction): The wavefunction in position space.
        V (function or array-like): The potential energy function or array.

        Returns:
        QuantumWavefunction: The new wavefunction after applying the Hamiltonian.

        Raises:
        ValueError: If the wavefunction is in momentum space.
        """
        if psi.momentum_space:
            raise ValueError(
                "Wavefunction must be in position space to apply the Hamiltonian."
            )
        if isinstance(V, types.FunctionType):
            V = V(psi.grid)
        else:
            V = np.array(V)
        new_psi = -0.5 * np.gradient(np.gradient(psi.psi, psi.dx), psi.dx) + V * psi.psi
        return QuantumWavefunction(
            psi.grid, new_psi, psi.momentum_space, normalize=False
        )

    @staticmethod
    def apply_operator(psi, operator_func):
        """
        Apply an operator O(grid) pointwise to the wavefunction.

        Parameters:
        psi (QuantumWavefunction): The wavefunction.
        operator_func (function or array-like): The operator function or array.

        Returns:
        QuantumWavefunction: The new wavefunction after applying the operator.
        """
        if isinstance(operator_func, types.FunctionType):
            operator_func = operator_func(psi.grid)
        else:
            operator_func = np.array(operator_func)
        return QuantumWavefunction(
            psi.grid,
            operator_func * psi.psi,
            psi.momentum_space,
            normalize=False,
        )

    @staticmethod
    def expectation_value(psi, operator_func):
        """
        Compute the expectation value ⟨ψ|O|ψ⟩ of an operator.

        Parameters:
        psi (QuantumWavefunction): The wavefunction.
        operator_func (function or array-like): The operator function or array.

        Returns:
        float: The expectation value of the operator.
        """
        if isinstance(operator_func, types.FunctionType):
            operator_func = operator_func(psi.grid)
        else:
            operator_func = np.array(operator_func)
        return np.trapezoid(np.conj(psi.psi) * operator_func * psi.psi, psi.grid)

    @staticmethod
    def potential(grid, V):
        """
        Return the potential energy operator V(x) evaluated on the grid.

        Parameters:
        grid (array-like): The spatial grid.
        V (function or array-like): The potential function or array.

        Returns:
        array: The potential energy values on the grid.
        """
        if isinstance(V, types.FunctionType):
            return np.array(V(grid))
        else:
            V = np.array(V)
            return np.array(V(grid))
