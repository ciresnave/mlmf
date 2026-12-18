kind: **BREAKING**: `OnnxFile` gains `graph_doc_string` and `value_info`
---
### Added

- `mlmf-onnx` reader: `OnnxFile::graph_doc_string` (`GraphProto.doc_string`) and `OnnxFile::value_info` (`GraphProto.value_info`), reported as the file has them (absent is `None` or empty). `OnnxFile` is not `#[non_exhaustive]`, so code that builds one with a struct literal needs the two new fields. Checked with hand-built protobuf and a sabotage; not compared against the reference `onnx` package, which is not installed here.
- ROADMAP: S-69 (this slice, done), S-70 and S-71 (the remaining skipped `GraphProto` and `ModelProto` fields) named as rows.
