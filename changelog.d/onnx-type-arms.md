kind: **BREAKING**: onnx type arms
---
### Added

- `mlmf_onnx::TypeKind` and three `ParsedValue` fields, `type_kind`, `type_body` and `type_denotation`. A value whose `TypeProto` is a sequence, map, optional, sparse tensor or opaque type is now named as such and its message is kept as a byte range, never interpreted; `TypeProto.denotation` is kept as text. Before, such a value looked like a value with no type.

### Changed

- `mlmf-conformance` (test-only, feature `fuel-differential`): `fuel-formats` 0.24.0 to 0.101.1, and the GGUF differential in `tests/fuel_differential.rs` now compares `mlmf-gguf` against the independent `ggus` 0.5.1 reader, because `fuel-formats` no longer has a GGUF parser. 26 of the 30 corpus files agree on metadata keys, tensor set, type code, declared-order shape, byte range and payload; 4 are refused by `ggus` (its `IQ4NL` and `IQ4XS` block sizes disagree with ggml's and its tensor table overruns the file). The safetensors differential is unchanged.
- Lock-only: `smallvec` 1.16.7 and `thiserror` 2.0.24, with the transitive-deps snapshot refreshed.

### Breaking

- `ParsedValue` gains public fields, so code that builds one with a struct literal must name them.

Checked against `onnx.proto3` on `main` (read 2026-12-20). `TensorShapeProto.Dimension.denotation` is still not read.
