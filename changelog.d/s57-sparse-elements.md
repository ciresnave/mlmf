kind: stablehlo sparse elements
---
### Added

- `mlmf-stablehlo`: `read_builtin_sparse_elements` and `BuiltinSparse` (ROADMAP S-57 slice 6). Reads MLIR's builtin `SparseElementsAttr` (`sparse<[[0, 1]], [1.5]> : tensor<4x4xf32>`): the declared shape, the indices and the values as two dense constants with their byte ranges, as stored; nothing is scattered into a dense tensor. Checked against a file MLIR itself wrote (`crates/mlmf-stablehlo/tests/fixtures/sparse_elements.mlirbc`, made by `crates/mlmf-stablehlo/tests/make_sparse_fixture.py` with jaxlib 0.12.1, MLIR 24.0.0git), with a sabotage. One producer only.
