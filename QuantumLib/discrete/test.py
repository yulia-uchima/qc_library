import numpy as np
from quantum_operator import QuantumOperator
from quantum_state import QuantumState

# Test bra acting on ket
bra = QuantumState([[1 / np.sqrt(2), 1 / np.sqrt(2)]], state_type="bra")  # ⟨+|
ket = QuantumState([1 / np.sqrt(2), -1 / np.sqrt(2)], state_type="ket")  # |−⟩

result = bra @ ket

# Expected result
expected_value = 0.0  # ⟨+|−⟩ = 0
assert np.isclose(result, expected_value), "Inner product is incorrect for bra @ ket"


# Test ket acting on bra
ket = QuantumState([1 / np.sqrt(2), 1 / np.sqrt(2)], state_type="ket")  # |+⟩
bra = ket.dagger  # ⟨+|

result = ket @ bra

# Expected result
expected_matrix = np.array([[0.5, 0.5], [0.5, 0.5]])
assert isinstance(
    result, QuantumOperator
), "Outer product should return a QuantumOperator"
assert np.allclose(result.matrix, expected_matrix), "Outer product matrix is incorrect"

# Test operator acting on ket
operator = QuantumOperator([[1, 0], [0, -1]])  # Pauli-Z
ket = QuantumState([1 / np.sqrt(2), 1 / np.sqrt(2)], state_type="ket")  # |+⟩

result = operator @ ket

# Expected result
expected_vector = np.array([[1 / np.sqrt(2)], [-1 / np.sqrt(2)]])
assert isinstance(result, QuantumState), "Result should be a QuantumState"
assert result.is_ket, "Resulting state should be a ket"
assert np.allclose(
    result.vector, expected_vector
), "Operator action on ket is incorrect"
