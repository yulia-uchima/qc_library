import numpy as np


class QuantumState:
    def __init__(self, vector, state_type="ket"):
        """
        Initialize a QuantumState object.

        Parameters:
            vector (array-like): The state vector representing the quantum state.
            state_type (str): "ket" for column vector (default), "bra" for row vector.

        Raises:
            ValueError: If the vector is not a valid one-dimensional or single-row/column array.
            ValueError: If the state_type is not "ket" or "bra".
        """
        self.vector = np.array(vector, dtype=np.complex128)

        # Validate state_type
        if state_type not in {"ket", "bra"}:
            raise ValueError("state_type must be either 'ket' or 'bra'.")
        self.state_type = state_type

        # Standardize the shape
        if self.vector.ndim == 1:
            # Reshape 1D array to column for ket or row for bra
            self.vector = (
                self.vector.reshape((-1, 1))
                if self.state_type == "ket"
                else self.vector.reshape((1, -1))
            )
        elif self.vector.ndim == 2:
            # Ensure shape matches state_type
            if self.state_type == "ket" and self.vector.shape[1] != 1:
                raise ValueError(
                    "For state_type 'ket', the vector must be a single column."
                )
            if self.state_type == "bra" and self.vector.shape[0] != 1:
                raise ValueError(
                    "For state_type 'bra', the vector must be a single row."
                )
        else:
            raise ValueError(
                "The input vector must be one-dimensional or a single row/column array."
            )

        # Set dimension attribute
        self.dim = (
            self.vector.shape[0] if self.state_type == "ket" else self.vector.shape[1]
        )

        # Normalize the state
        self.normalize()

    def normalize(self):
        norm = np.linalg.norm(self.vector)
        if norm == 0:
            raise ValueError("Cannot normalize a zero vector.")
        self.vector /= norm

    @property
    def is_ket(self):
        return self.state_type == "ket"

    @property
    def is_bra(self):
        return self.state_type == "bra"

    @property
    def dagger(self):
        """
        Return the Hermitian adjoint (conjugate transpose) of the quantum state.

        Returns:
            QuantumState: A new QuantumState with the conjugate transpose of the current state
                        and the flipped state_type.
        """
        # Flip the state_type
        new_state_type = "bra" if self.is_ket else "ket"

        # Explicitly reshape the vector to the correct form
        if new_state_type == "bra":
            new_vector = self.vector.conj().T.reshape(1, -1)  # Ensure row vector
        else:
            new_vector = self.vector.conj().T.reshape(-1, 1)  # Ensure column vector

        # Return a new QuantumState with the conjugate transpose and flipped type
        return QuantumState(new_vector, state_type=new_state_type)

    def outer(self, other):
        """
        Calculate the outer product |ψ⟩⟨φ|, which is an operator.

        Parameters:
            other (QuantumState): The state ⟨φ| to form the outer product with.

        Returns:
            QuantumOperator: The resulting operator |ψ⟩⟨φ|.

        Raises:
            ValueError: If the left state is not a ket or the right state is not a bra.
            ValueError: If the dimensions of the two states do not match.
            TypeError: If other is not a QuantumState.
        """
        if not isinstance(other, QuantumState):
            raise TypeError(
                "Outer product is only defined for two QuantumState objects."
            )

        # Ensure the left state is a ket and the right state is a bra
        if not self.is_ket:
            raise ValueError("The left state must be a ket for an outer product.")
        if not other.is_bra:
            raise ValueError("The right state must be a bra for an outer product.")

        # Ensure dimensions match
        if self.dim != other.vector.shape[1]:
            raise ValueError(
                "Outer product requires states of the same dimension: {} vs {}.".format(
                    self.dim, other.vector.shape[1]
                )
            )

        # Compute the outer product |ψ⟩⟨φ|
        outer_matrix = self.vector @ other.vector

        # Import QuantumOperator locally
        from quantum_operator import QuantumOperator

        # Return as a QuantumOperator
        return QuantumOperator(outer_matrix)

    def inner(self, other):
        """
        Calculate the inner product ⟨φ|ψ⟩ between two quantum states.

        If the left state is a ket, it is automatically transformed into a bra.

        Parameters:
            other (QuantumState): The state |ψ⟩ to compute the inner product with.

        Returns:
            complex: The inner product ⟨φ|ψ⟩.

        Raises:
            ValueError: If the dimensions of the two states do not match.
            ValueError: If the right state is not a ket.
            TypeError: If other is not a QuantumState object.
        """
        if not isinstance(other, QuantumState):
            raise TypeError("Inner product is only defined for QuantumState objects.")

        # If the left state is a ket, transform it into a bra
        left_state = self.dagger if self.is_ket else self

        # Ensure the right state is a ket
        if not other.is_ket:
            raise ValueError("The right state must be a ket for an inner product.")

        # Ensure dimensions match
        if left_state.vector.shape[1] != other.dim:
            raise ValueError(
                "Inner product requires states of the same dimension: {} vs {}.".format(
                    left_state.vector.shape[1], other.dim
                )
            )

        # Compute the inner product
        inner_product = (left_state.vector @ other.vector).item()
        return inner_product

    def __add__(self, other):
        if not isinstance(other, QuantumState):
            raise TypeError("Addition is only defined between QuantumState objects.")
        if self.state_type != other.state_type:
            raise ValueError("Addition requires states of the same type.")
        if self.dim != other.dim:
            raise ValueError("Dimensions of the states must match.")

        # Add vectors
        new_vector = self.vector + other.vector

        # Return a new QuantumState with the correct state_type
        return QuantumState(new_vector, state_type=self.state_type)

    def __sub__(self, other):
        if not isinstance(other, QuantumState):
            raise TypeError("Subtraction is only defined between QuantumState objects.")
        if self.state_type != other.state_type:
            raise ValueError("Subtraction requires states of the same type.")
        if self.dim != other.dim:
            raise ValueError("Dimensions of the states must match.")

        # Subtract vectors
        new_vector = self.vector - other.vector

        # Return a new QuantumState with the correct state_type
        return QuantumState(new_vector, state_type=self.state_type)

    def __mul__(self, scalar):
        if not isinstance(scalar, (int, float, complex)):
            raise TypeError("QuantumState can only be multiplied by a scalar.")

        # Multiply vector by the scalar
        new_vector = scalar * self.vector

        # Return a new QuantumState with the same state_type
        return QuantumState(new_vector, state_type=self.state_type)

    def __rmul__(self, scalar):
        return self.__mul__(scalar)

    def __matmul__(self, other):
        """
        Perform the matrix multiplication (@) between the QuantumState and another object.

        Parameters:
            other (QuantumState or QuantumOperator): The object to operate on.

        Returns:
            QuantumState, QuantumOperator, or complex:
                - Inner product (complex) for bra @ ket.
                - QuantumState for bra @ operator.
                - QuantumOperator for ket @ bra.

        Raises:
            ValueError: If the operation is invalid (e.g., ket @ ket or bra @ bra).
            ValueError: If dimensions are mismatched.
            TypeError: If other is not a QuantumState or QuantumOperator.
        """
        if isinstance(other, QuantumState):
            # Case 1: State is a bra, other is a ket (inner product)
            if self.is_bra and other.is_ket:
                if self.dim != other.dim:
                    raise ValueError(
                        f"Inner product requires states of the same dimension: {self.dim} vs {other.dim}."
                    )
                # Inner product: ⟨φ|ψ⟩
                return (self.vector @ other.vector).item()

            # Case 2: State is a ket, other is a bra (outer product -> operator)
            if self.is_ket and other.is_bra:
                if self.dim != other.dim:
                    raise ValueError(
                        f"Outer product requires states of the same dimension: {self.dim} vs {other.dim}."
                    )
                # Outer product: |ψ⟩⟨φ|
                outer_matrix = self.vector @ other.vector

                # Import QuantumOperator locally
                from quantum_operator import QuantumOperator

                return QuantumOperator(outer_matrix)

            # Invalid cases
            if self.is_bra and other.is_bra:
                raise ValueError("Matrix multiplication is not defined for bra @ bra.")
            if self.is_ket and other.is_ket:
                raise ValueError("Matrix multiplication is not defined for ket @ ket.")

        elif isinstance(other, QuantumOperator):
            # Case 3: State is a bra, other is an operator (bra -> another bra)
            if self.is_bra:
                if self.dim != other.dim:
                    raise ValueError(
                        f"Operator action requires matching dimensions: {self.dim} vs {other.dim}."
                    )
                # Operator action on bra: ⟨φ|O
                new_vector = self.vector @ other.matrix
                return QuantumState(new_vector, state_type="bra")

            # Case 4: State is a ket, other is an operator (Invalid case)
            if self.is_ket:
                raise ValueError("An operator cannot act on a ket from the right.")

        else:
            return NotImplemented

    def __rmatmul__(self, other):
        """
        Perform the reverse matrix multiplication (@) with the QuantumState object.

        Parameters:
            other (QuantumState or QuantumOperator): The object acting on the current QuantumState.

        Returns:
            QuantumState, QuantumOperator, or complex:
                - Inner product (complex) for bra @ ket.
                - New QuantumState for operator @ ket.
                - QuantumOperator for ket @ bra.

        Raises:
            ValueError: If the operation is invalid (e.g., bra acting on a bra).
            TypeError: If the left operand is neither a QuantumOperator nor a QuantumState.
        """
        # Case 1: If the current state is a ket
        if self.is_ket:
            if isinstance(other, QuantumState):
                # Left state must be a bra for inner product
                if not other.is_bra:
                    raise ValueError("Left state must be a bra for an inner product.")
                # Compute the inner product: ⟨φ|ψ⟩
                if self.dim != other.dim:
                    raise ValueError(
                        "Inner product requires states of the same dimension: {} vs {}.".format(
                            other.dim, self.dim
                        )
                    )
                return (other.vector @ self.vector).item()

            elif isinstance(other, QuantumOperator):
                # Operator action: O @ |ψ⟩
                new_vector = other.matrix @ self.vector
                return QuantumState(new_vector, state_type="ket")

            else:
                return NotImplemented

        # Case 2: If the current state is a bra
        elif self.is_bra:
            if isinstance(other, QuantumState):
                # Left state must be a ket for outer product
                if not other.is_ket:
                    raise ValueError("Left state must be a ket for an outer product.")
                # Compute the outer product: |ψ⟩⟨φ|
                if self.dim != other.dim:
                    raise ValueError(
                        "Outer product requires states of the same dimension: {} vs {}.".format(
                            other.dim, self.dim
                        )
                    )
                outer_matrix = other.vector @ self.vector

                # Import QuantumOperator locally
                from quantum_operator import QuantumOperator

                return QuantumOperator(outer_matrix)

            else:
                return NotImplemented

        # If state_type is somehow invalid
        else:
            raise ValueError("Invalid state type: Must be either 'ket' or 'bra'.")
