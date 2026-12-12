kind: GGUF metadata is indexed by key
---
### Changed

- `mlmf-gguf`: metadata keys are now held in a hash index, so opening a file and
  looking up its keys take time in proportion to the number of keys. Parsed
  results, key order, reports and the public API are unchanged.
