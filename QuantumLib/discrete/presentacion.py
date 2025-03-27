import numpy as np
from quantum_operator import QuantumOperator
from quantum_state import QuantumState

# Test bra acting on ket
bra = QuantumState([[1 / np.sqrt(2), 1 / np.sqrt(2)]], state_type="bra")
ket = QuantumState([1 / np.sqrt(2), -1 / np.sqrt(2)], state_type="ket")

# Inner product
bra @ ket
bra.inner(ket)

# Prohibited operations
bra.inner(bra)

bra.inner(bra.dagger)

# Outer product
ket.outer(ket.dagger)

bra.outer(ket)

# Test operator acting on ket

operator = QuantumOperator([[1, 1], [1, -1]])

operator @ ket

operator.acting_on(ket)

# Expectation value

expectation = bra @ (operator @ ket)

# Eigenvalues and eigenvectors

operator.eigenvalues
operator.eigenvectors
