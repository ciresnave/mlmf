kind: **BREAKING**: onnx dimension denotation
---
### Added

- `mlmf_onnx::ParsedValue::dim_denotations`: `TensorShapeProto.Dimension.denotation` for each dimension of `shape`, in the same order and of the same length, `None` for a dimension that carries none, and `None` as a whole when the value has no shape. A denotation that is not UTF-8 is a read error, as for the other text fields. Checked against `onnx.proto3` on `main`; this was the last field of the compared protos that the reader skipped.

### Breaking

- `ParsedValue` gains a public field, so code that builds one with a struct literal must name it.
