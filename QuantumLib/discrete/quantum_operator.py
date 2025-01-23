import numpy as np


class QuantumOperator:

    def __init__(self, matrix):
        self.matrix = np.array(matrix, dtype=np.complex128)
        self.dagger = self.matrix.conj().T
        if self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError("The input matrix must be square.")
        if not self.is_hermitian():
            raise ValueError("The input matrix must be Hermitian.")
        self.dim = self.matrix.shape[0]
        self._trace = None
        self._det = None
        self._eigenvalues = None
        self._eigenvectors = None

    @property
    def trace(self):
        if self._trace is None:
            self._trace = np.trace(self.matrix)
        return self._trace

    @property
    def det(self):
        if self._det is None:
            self._det = np.linalg.det(self.matrix)
        return self._det

    @property
    def eigenvalues(self):
        if self._eigenvalues is None:
            self._spectral_decomposition()
        return self._eigenvalues

    @property
    def eigenvectors(self):
        if self._eigenvectors is None:
            self._spectral_decomposition()
        return self._eigenvectors

    def _spectral_decomposition(self):
        self._eigenvalues, self._eigenvectors = np.linalg.eigh(self.matrix)

    def is_hermitian(self, tolerance=1e-8):
        return np.allclose(self.matrix, self.dagger, atol=tolerance)

    def is_unitary(self, tolerance=1e-8):
        identity = np.eye(self.dim)
        return np.allclose(identity, self.matrix @ self.dagger, atol=tolerance)

    @property
    def s(self):
        return self.eigenvectors

    @property
    def s_dagger(self):
        return self.eigenvectors.conj().T

    def diagonalize(self):
        return QuantumOperator(self.s_dagger @ self.matrix @ self.s)

    def transform(self, other):
        """
        Transform the operator to a new basis defined by the eigenvectors of another operator.
        """
        return other @ self @ other.dagger

    def commutator(self, other):
        if not isinstance(other, QuantumOperator):
            raise TypeError("Commutator is only defined between QuantumOperators.")
        if self.dim != other.dim:
            raise ValueError(
                "Quantum operators must have the same dimensions to compute the commutator."
            )
        return QuantumOperator(self.matrix @ other.matrix - other.matrix @ self.matrix)

    def anticommutator(self, other):
        if not isinstance(other, QuantumOperator):
            raise TypeError("Anticommutator is only defined between QuantumOperators.")
        if self.dim != other.dim:
            raise ValueError(
                "Quantum operators must have the same dimensions to compute the anticommutator."
            )
        return QuantumOperator(self.matrix @ other.matrix + other.matrix @ self.matrix)

    def acting_on(self, state):
        """
        Apply the quantum operator to a quantum state.

        Parameters:
            state (QuantumState): The state to which the operator is applied.

        Returns:
            QuantumState: The resulting state after the operator acts on the input state.

        Raises:
            TypeError: If the input is not a QuantumState object.
            ValueError: If the dimensions of the operator and state do not match.
        """
        from quantum_state import (
            QuantumState,  # Local import to avoid circular dependency
        )

        if not isinstance(state, QuantumState):
            raise TypeError("The input state must be a QuantumState object.")
        if state.dim != self.dim:
            raise ValueError("The state and operator must have the same dimensions.")

        # Apply the operator
        return QuantumState(self.matrix @ state.vector)

    def acting_on(self, state):
        """
        Apply the quantum operator to a quantum state.

        Parameters:
            state (QuantumState): The state to which the operator is applied.

        Returns:
            QuantumState: The resulting state after the operator acts on the input state.

        Raises:
            TypeError: If the input is not a QuantumState object.
            ValueError: If the dimensions of the operator and state do not match.
        """
        from quantum_state import (
            QuantumState,  # Local import to avoid circular dependency
        )

        if not isinstance(state, QuantumState):
            raise TypeError("The input state must be a QuantumState object.")
        if state.dim != self.dim:
            raise ValueError("The state and operator must have the same dimensions.")

        # Apply the operator
        return QuantumState(self.matrix @ state.vector)

    def common_eigenstates(self, other):
        if not isinstance(other, QuantumOperator):
            raise TypeError(
                "Common eigenstates are only defined between QuantumOperators."
            )
        if self.dim != other.dim:
            raise ValueError(
                "Quantum operators must have the same dimensions to find common eigenstates."
            )
        common_states = []
        for i in range(self.dim):
            for j in range(self.dim):
                if np.allclose(self.eigenvalues[i], other.eigenvalues[j]):
                    common_states.append(
                        (self.eigenvectors[:, i], other.eigenvectors[:, j])
                    )
        return common_states

    def __add__(self, other):
        if not isinstance(other, QuantumOperator) and not isinstance(
            other, (int, float, complex)
        ):
            raise TypeError("Addition is only defined between QuantumOperators.")
        elif isinstance(other, (int, float, complex)):
            new_matrix = self.matrix + other * np.eye(self.dim)
            return QuantumOperator(new_matrix)
        elif isinstance(other, QuantumOperator):
            if self.dim != other.dim:
                raise ValueError(
                    "Quantum operators must have the same dimensions to be added."
                )
            new_matrix = self.matrix + other.matrix
            return QuantumOperator(new_matrix)
        else:
            return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if not isinstance(other, QuantumOperator) and not isinstance(
            other, (int, float, complex)
        ):
            raise TypeError(
                "Subtraction is only defined between QuantumOperators or scalars."
            )
        elif isinstance(other, (int, float, complex)):
            # Subtract scalar from the diagonal elements
            new_matrix = self.matrix - other * np.eye(self.dim)
            return QuantumOperator(new_matrix)
        elif isinstance(other, QuantumOperator):
            # Ensure dimensions match
            if self.dim != other.dim:
                raise ValueError(
                    "Quantum operators must have the same dimensions to be subtracted."
                )
            # Perform matrix subtraction
            new_matrix = self.matrix - other.matrix
            return QuantumOperator(new_matrix)
        else:
            return NotImplemented

    def __rsub__(self, other):
        if isinstance(other, (int, float, complex)):
            # Reverse subtraction: scalar - QuantumOperator
            new_matrix = other * np.eye(self.dim) - self.matrix
            return QuantumOperator(new_matrix)
        else:
            raise TypeError(
                "Subtraction is only supported for scalars and QuantumOperators."
            )

    def __mul__(self, other):
        if isinstance(other, (int, float, complex)):
            # Scalar multiplication
            new_matrix = other * self.matrix
            return QuantumOperator(new_matrix)
        else:
            return NotImplemented

    def __rmul__(self, other):
        # Delegate to __mul__ for reverse multiplication
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, (int, float, complex)):
            if other == 0:
                raise ZeroDivisionError("Division by zero is not allowed.")
            # Scale the operator by the reciprocal of the scalar
            new_matrix = self.matrix / other
            return QuantumOperator(new_matrix)
        else:
            raise TypeError("Division is only defined for scalars.")

    def __matmul__(self, other):
        """
        Perform matrix multiplication (@) between the QuantumOperator and another object.

        Parameters:
            other (QuantumOperator or QuantumState): The object to multiply with.

        Returns:
            QuantumOperator or QuantumState:
                - QuantumOperator if another QuantumOperator is multiplied.
                - QuantumState if a QuantumState is multiplied.

        Raises:
            ValueError: If the dimensions do not match.
            TypeError: If the operand type is unsupported.
        """
        # Import QuantumState locally to avoid circular dependency
        from quantum_state import QuantumState

        # Case 1: Operator acting on Operator
        if isinstance(other, QuantumOperator):
            if self.dim != other.dim:
                raise ValueError(
                    f"Operators must have the same dimensions to be multiplied: {self.dim} vs {other.dim}."
                )
            new_matrix = self.matrix @ other.matrix
            return QuantumOperator(new_matrix)

        # Case 2: Operator acting on State
        elif isinstance(other, QuantumState):
            if self.dim != other.dim:
                raise ValueError(
                    f"Operator and state dimensions do not match: Operator ({self.dim}) vs State ({other.dim})."
                )

            new_vector = self.matrix @ other.vector
            return QuantumState(new_vector)

        # Case 3: Unsupported operand type
        else:
            raise TypeError(
                f"Unsupported operand type for matmul: {type(other).__name__}. Expected QuantumOperator or QuantumState."
            )

    def __rmatmul__(self, other):
        """
        Handle the reverse matrix multiplication for a QuantumOperator.

        Parameters:
            other (QuantumState or QuantumOperator): The object acting on the current operator.

        Returns:
            QuantumOperator or QuantumState:
                - Resulting QuantumOperator for operator actions.
                - Resulting QuantumState for bra acting on an operator.

        Raises:
            ValueError: If dimensions do not match.
            TypeError: If the operand type is unsupported.
        """
        # Import QuantumState locally to avoid circular dependency
        from quantum_state import QuantumState

        if isinstance(other, QuantumState):
            # Case 1: Bra state acting on the operator: ⟨ψ|O
            if not other.is_bra:
                raise ValueError(
                    "A ket state cannot act on an operator from the left. Use a bra state instead."
                )

            if self.dim != other.dim:
                raise ValueError(
                    f"Operator and state dimensions do not match: Operator ({self.dim}) vs State ({other.dim})."
                )

            new_vector = other.vector @ self.matrix
            return QuantumState(new_vector, state_type="bra")

        elif isinstance(other, QuantumOperator):
            # Case 2: Operator acting on the current operator (left multiplication)
            if self.dim != other.dim:
                raise ValueError(
                    f"Operators must have the same dimensions to be multiplied: {self.dim} vs {other.dim}."
                )

            # Left multiplication: B @ A
            new_matrix = other.matrix @ self.matrix
            return QuantumOperator(new_matrix)

        else:
            raise TypeError(
                f"Unsupported operand type for reverse matmul: {type(other).__name__}. Expected QuantumState or QuantumOperator."
            )
