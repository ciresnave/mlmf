# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write fixtures/dense_strings.mlirbc with MLIR itself (via jaxlib).

    pip install jax==0.12.1 jaxlib==0.12.1
    python make_dense_string_fixture.py fixtures/dense_strings.mlirbc

The module holds `DenseStringElementsAttr` values: a list, a splat, a 2-D list
and an empty-string splat. `!tf.string` is an unregistered dialect type, which
is how MLIR spells a string element type without TensorFlow. Prints the module
as MLIR parses it back: that text is the ground truth the Rust tests state.
"""
import sys

from jax._src.interpreters import mlir
from jax._src.lib.mlir import ir

TEXT = """
module {
  func.func @main() attributes {
    a = dense<["ab", "cde"]> : tensor<2x!tf.string>,
    s = dense<"zz"> : tensor<3x!tf.string>,
    m = dense<[["p", "q"], ["r", "s"]]> : tensor<2x2x!tf.string>,
    e = dense<""> : tensor<2x!tf.string>
  } {
    return
  }
}
"""

with mlir.make_ir_context() as ctx:
    ctx.allow_unregistered_dialects = True
    m = ir.Module.parse(TEXT)
    print(m)
    with open(sys.argv[1], "wb") as f:
        m.operation.write_bytecode(f)
