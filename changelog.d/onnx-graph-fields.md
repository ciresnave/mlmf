kind: **BREAKING**: `OnnxFile` gains fields for the graph and model parts the reader skipped
---
### Added

- `mlmf-onnx` reader: `OnnxFile::graph_doc_string`, `value_info`, `quantization_annotations` (`ParsedAnnotation`), `sparse_initializers` (`ParsedSparse`, never densified), `functions` (`ParsedFunction`) and `training_info` (byte ranges), reported as the file has them (absent is `None` or empty). `OnnxFile` is not `#[non_exhaustive]`, so code that builds one with a struct literal needs the new fields. Checked with hand-built protobuf and a sabotage; not compared against the reference `onnx` package, which is not installed here.
- ROADMAP: S-69, S-70 and S-71 (the previously skipped `GraphProto` and `ModelProto` fields), all done.
