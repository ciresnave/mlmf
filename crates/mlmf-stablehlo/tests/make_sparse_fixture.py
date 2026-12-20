# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write fixtures/sparse_elements.mlirbc with MLIR itself (via jaxlib).

    pip install jax==0.12.1 jaxlib==0.12.1
    python make_sparse_fixture.py fixtures/sparse_elements.mlirbc

The module holds two `SparseElementsAttr` values (a float 2-D one and an integer
1-D one). Prints the module as MLIR parses it back: that text is the ground
truth the Rust tests state.
"""
import sys

from jax._src.interpreters import mlir
from jax._src.lib.mlir import ir

TEXT = """
module {
  func.func @main() attributes {
    a = sparse<[[0, 1], [2, 3]], [1.5, 2.5]> : tensor<4x4xf32>,
    b = sparse<[[1], [3]], [7, 9]> : tensor<5xi32>
  } {
    return
  }
}
"""

with mlir.make_ir_context():
    m = ir.Module.parse(TEXT)
    print(m)
    with open(sys.argv[1], "wb") as f:
        m.operation.write_bytecode(f)
