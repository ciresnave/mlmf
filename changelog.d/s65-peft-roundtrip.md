kind: PEFT adapter write-then-re-read test
---
### Added

- `mlmf-conformance` `lora_readback`: each of the 7 real PEFT adapters (1423 tensors) and a synthetic one is rewritten with `encode_safetensors` and re-read by `mlmf-safetensors` and by the upstream `safetensors` crate, which shares no code with the writer; tensors compare name by name, bytes included. A corrupted written byte is a sabotage that must fail. Corpus-gated runs announce `SKIPPED` or `PARTIAL`. ROADMAP S-65 updated. No library code changed.
