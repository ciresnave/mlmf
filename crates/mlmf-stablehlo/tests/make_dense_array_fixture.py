# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write fixtures/dense_arrays.mlirbc with MLIR itself (via jaxlib).

    pip install jax==0.12.1 jaxlib==0.12.1
    python make_dense_array_fixture.py fixtures/dense_arrays.mlirbc

The module holds `DenseArrayAttr` values (`array<T: ...>`) of several element
types, one of them empty. Prints the module as MLIR parses it back: that text is
the ground truth the Rust tests state.
"""
import sys

from jax._src.interpreters import mlir
from jax._src.lib.mlir import ir

TEXT = """
module {
  func.func @main() attributes {
    a = array<i32: 1, -2, 3>,
    b = array<f32: 1.5, 2.5>,
    c = array<i64: 10, 20, 30, 40>,
    d = array<i8: 7>,
    e = array<f64: 0.25>,
    f = array<i16>,
    g = array<i1: true, false, true>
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
