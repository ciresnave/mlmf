kind: onnx type arms
---
### Added

- `mlmf_onnx::TypeKind` and three `ParsedValue` fields, `type_kind`, `type_body` and `type_denotation`. A value whose `TypeProto` is a sequence, map, optional, sparse tensor or opaque type is now named as such and its message is kept as a byte range, never interpreted; `TypeProto.denotation` is kept as text. Before, such a value looked like a value with no type.

### Breaking

- `ParsedValue` gains public fields, so code that builds one with a struct literal must name them.

Checked against `onnx.proto3` on `main` (read 2026-12-20). `TensorShapeProto.Dimension.denotation` is still not read. The reader's tests cover each arm and a denotation that is not UTF-8, which is an error.
