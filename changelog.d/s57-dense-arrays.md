kind: stablehlo dense arrays
---
### Added

- `mlmf-stablehlo`: `read_builtin_dense_arrays` and `BuiltinDenseArray` (ROADMAP S-57 slice 4). Reads MLIR's builtin `DenseArrayAttr` (`array<i32: 1, 2>`): the element type, the declared count and the byte range of the data, as stored. Checked against a file MLIR itself wrote (`crates/mlmf-stablehlo/tests/fixtures/dense_arrays.mlirbc`, made by `crates/mlmf-stablehlo/tests/make_dense_array_fixture.py` with jaxlib 0.12.1, MLIR 24.0.0git), with a sabotage. One producer only. An `i1` array is one byte per element there, unlike a packed dense `i1` constant.
