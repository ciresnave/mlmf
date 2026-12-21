kind: onnx model fields
---
### Added

- `mlmf-onnx`: `OnnxFile::domain` (`ModelProto.domain`) and `OnnxFile::configuration` (each `ModelProto.configuration` message, as a byte range). Found by comparing `ModelProto` field by field with `onnx.proto3` on `main` (read 2026-12-20): `ModelProto` is now fully read. Also added: `OnnxFile::graph_metadata` (`GraphProto.metadata_props`) and, on `ParsedFunction`, `overload`, `attributes`, `attribute_protos` (byte ranges), `value_info` and `metadata`; `GraphProto` and `FunctionProto` are now fully read. The comparison of `OperatorSetIdProto`, `TensorProto`, `TypeProto` and `ValueInfoProto` found fields still unread; they are listed in the ROADMAP S-71 row. A non-UTF-8 domain is an error, with a sabotage test that asserts its anchor first. Adding public fields to `OnnxFile` and `ParsedFunction` is Breaking for code that builds one by struct literal.
