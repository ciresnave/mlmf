kind: **BREAKING**: `ParsedValue` says what a non-tensor type declares
---
### Breaking

- `mlmf-onnx`: `ParsedValue` has a new field, `type_contents`: what a
  `sequence_type`, `map_type`, `optional_type`, `sparse_tensor_type` or
  `opaque_type` arm declares, nested types included (`ParsedType`,
  `TypeContents`). A field the file does not write is `None`. A malformed arm
  is now an error, and so are types nested more than `MAX_TYPE_DEPTH` (32)
  deep (`ParseError::TypeTooDeep`). Checked against hand-built protobuf
  following `onnx.proto3` (ROADMAP S-71).

### Added

- Tests only: a second real GGUF LoRA adapter (F32) is measured, paired and
  written back byte for byte (ROADMAP S-65).
