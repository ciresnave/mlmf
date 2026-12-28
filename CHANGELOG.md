# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.17.0] - 2026-12-28

### Breaking

- `mlmf-onnx`: `TensorData::Typed` holds a `Vec<TypedValues>` instead of one
  field number: each occurrence of `float_data`, `int32_data`, `string_data`,
  `int64_data`, `double_data` or `uint64_data`, with its field number and the
  byte range of the stored values, in file order. Nothing is decoded.
  A typed field written with another protobuf wire type is now
  `ParseError::WrongType`. Checked against the typed tensors in the reference
  package's `variants.onnx` and hand-built protobuf (ROADMAP S-71).

## [0.16.0] - 2026-12-26

### Added

- `mlmf_onnx::ParsedValue::dim_denotations`: `TensorShapeProto.Dimension.denotation` for each dimension of `shape`, in the same order and of the same length, `None` for a dimension that carries none, and `None` as a whole when the value has no shape. A denotation that is not UTF-8 is a read error, as for the other text fields. Checked against `onnx.proto3` on `main`. This covers tensor values only: a non-tensor type arm (`type_body`) is still kept as bytes, shapes and denotations inside it included. Reading only: `ValueInfo`, which the writer takes, has no denotation field, so writing a model back does not carry them.

### Breaking

- `ParsedValue` gains a public field, so code that builds one with a struct literal must name it.

### Fixed

- A `TypeProto` holding two different `value` arms now reads as the last one only, as protobuf `oneof` requires. Before, the first arm's element type and shape, or its `type_body`, stayed beside the second arm's kind.

## [0.15.0] - 2026-12-25

### Added

- `mlmf_onnx::TypeKind` and three `ParsedValue` fields, `type_kind`, `type_body` and `type_denotation`. A value whose `TypeProto` is a sequence, map, optional, sparse tensor or opaque type is now named as such and its message is kept as a byte range, never interpreted; `TypeProto.denotation` is kept as text. Before, such a value looked like a value with no type.

### Changed

- `mlmf-conformance` (test-only, feature `fuel-differential`): `fuel-formats` 0.24.0 to 0.101.1, and the GGUF differential in `crates/mlmf-conformance/tests/fuel_differential.rs` now compares `mlmf-gguf` against the independent `ggus` 0.5.1 reader, because `fuel-formats` no longer has a GGUF parser. 26 of the 30 corpus files agree on metadata keys, tensor set, type code, declared-order shape, byte range and payload; 4 are refused by `ggus` (its `IQ4NL` and `IQ4XS` block sizes disagree with ggml's and its tensor table overruns the file). The safetensors differential is unchanged.
- Lock-only: `smallvec` 1.16.7 and `thiserror` 2.0.24, with the transitive-deps snapshot refreshed.

### Breaking

- `ParsedValue` gains public fields, so code that builds one with a struct literal must name them.

Checked against `onnx.proto3` on `main` (read 2026-12-20). `TensorShapeProto.Dimension.denotation` is still not read.

## [0.14.0] - 2026-12-23

### Added

- `mlmf-onnx`: `OnnxFile::domain` (`ModelProto.domain`) and `OnnxFile::configuration` (each `ModelProto.configuration` message, as a byte range). Found by comparing `ModelProto` field by field with `onnx.proto3` on `main` (read 2026-12-20): `ModelProto` is now fully read. Also added: `OnnxFile::graph_metadata` (`GraphProto.metadata_props`) and, on `ParsedFunction`, `overload`, `attributes`, `attribute_protos` (byte ranges), `value_info` and `metadata`; `GraphProto` and `FunctionProto` are now fully read. `OnnxTensor` gains `segment` (a byte range), `doc_string` and `metadata`, and `ParsedValue` gains `doc_string` and `metadata`. `TypeProto` types other than `tensor_type`, `TypeProto.denotation` and `Dimension.denotation` are still unread; they are listed in the ROADMAP S-71 row. A non-UTF-8 domain is an error, with a sabotage test that asserts its anchor first. Adding public fields to `OnnxFile`, `ParsedFunction`, `OnnxTensor` and `ParsedValue` is Breaking for code that builds one by struct literal.

## [0.13.2] - 2026-12-20

### Added

- `mlmf-stablehlo`: `read_builtin_sparse_elements` and `BuiltinSparse` (ROADMAP S-57 slice 6). Reads MLIR's builtin `SparseElementsAttr` (`sparse<[[0, 1]], [1.5]> : tensor<4x4xf32>`): the declared shape, the indices and the values as two dense constants with their byte ranges, as stored; nothing is scattered into a dense tensor. Checked against a file MLIR itself wrote (`crates/mlmf-stablehlo/tests/fixtures/sparse_elements.mlirbc`, made by `crates/mlmf-stablehlo/tests/make_sparse_fixture.py` with jaxlib 0.12.1, MLIR 24.0.0git), with a sabotage. One producer only.

## [0.13.1] - 2026-12-19

### Added

- `mlmf-stablehlo`: `read_builtin_dense_arrays` and `BuiltinDenseArray` (ROADMAP S-57 slice 4). Reads MLIR's builtin `DenseArrayAttr` (`array<i32: 1, 2>`): the element type, the declared count and the byte range of the data, as stored. Checked against a file MLIR itself wrote (`crates/mlmf-stablehlo/tests/fixtures/dense_arrays.mlirbc`, made by `crates/mlmf-stablehlo/tests/make_dense_array_fixture.py` with jaxlib 0.12.1, MLIR 24.0.0git), with a sabotage. One producer only. An `i1` array is one byte per element there, unlike a packed dense `i1` constant.
- `mlmf-stablehlo`: `read_builtin_dense_strings` and `BuiltinDenseStrings` (ROADMAP S-57 slice 5). Reads MLIR's builtin `DenseStringElementsAttr` (`dense<["ab", "cde"]> : tensor<2x!tf.string>`): the shape, whether the file stores a splat, and the strings as stored. Checked against a file MLIR itself wrote (`crates/mlmf-stablehlo/tests/fixtures/dense_strings.mlirbc`, made by `crates/mlmf-stablehlo/tests/make_dense_string_fixture.py`), with a sabotage. One producer only.

## [0.13.0] - 2026-12-19

### Added

- `mlmf-onnx` reader: `OnnxFile::graph_doc_string`, `value_info`, `quantization_annotations` (`ParsedAnnotation`), `sparse_initializers` (`ParsedSparse`, never densified), `functions` (`ParsedFunction`) and `training_info` (byte ranges), reported as the file has them (absent is `None` or empty). `OnnxFile` is not `#[non_exhaustive]`, so code that builds one with a struct literal needs the new fields. Checked with hand-built protobuf and a sabotage; not compared against the reference `onnx` package, which is not installed here.
- ROADMAP: S-69, S-70 and S-71 (the previously skipped `GraphProto` and `ModelProto` fields), all done.

## [0.12.9] - 2026-12-18

### Added

- `mlmf-safetensors`: `StreamPlan`, `StreamError`, `TensorSpec` and `encode_header_for_specs` (ROADMAP S-05, streaming write). The header is built from declarations alone (name, dtype, shape), then the caller writes the tensors one at a time in the order the plan reports, and the plan refuses a tensor out of order, of the wrong length, or a second time, and refuses `finish` while any is missing. The plan holds the header and one `(name, length)` pair per tensor and never sees tensor bytes; the crate still does no I/O. `encode_header` now checks each tensor's data length first and then shares the same code, so its output is unchanged.
- `mlmf-conformance` `safetensors_stream`: a streamed file equals the one-shot `encode_safetensors` image byte for byte and reads in the upstream `safetensors` crate; 256 MiB streams through one reused 1 MiB buffer into a counting sink whose checksum matches the independently generated bytes; sabotage cases for a wrong, short or missing tensor.

- `mlmf-conformance` `lora_readback`: each of the 7 real PEFT adapters (1423 tensors) and a synthetic one is rewritten with `encode_safetensors` and re-read by `mlmf-safetensors` and by the upstream `safetensors` crate, which shares no code with the writer; tensors compare name by name, bytes included. A corrupted written byte is a sabotage that must fail. Corpus-gated runs announce `SKIPPED` or `PARTIAL`. ROADMAP S-65 updated. No library code changed.

### Changed

- `ROADMAP.md` S-15: the status cell said "IN PROGRESS, 3 PRs" although all three merged (#200, #201, #202; `git log origin/main --grep S-15`). Checked at `origin/main`: `HfLayout::from_files`, `parse_chat_template_jinja` and `SpecialToken::text_source` exist.
- `ROADMAP.md` S-64: the status cell began "open" while its own text ends "S-64 complete"; it now says done. Checked: `list_files`, `fetch_to`, `fetch_to_with_progress` and `RemoteHash::verify` exist in `crates/mlmf-source-hub` at `origin/main`.

ROADMAP rows only for S-05 (streaming write done; batch and compression export declined), S-31 (declined by CireSnave 688 B) and the two status fixes; no other code changed.

- Contract notes: `StreamPlan::check` (before a tensor's write, records nothing) and `StreamPlan::accept` (after the write succeeded) are separate, so a failed write is never counted and `finish` cannot report a file complete that is missing part of a tensor. The PEFT round trip compares tensors (name, dtype, shape, bytes) and does not carry the header's `__metadata__`. `encode_header` now length-checks tensors before it checks names, so an input that is invalid in both ways reports the length error first; output for valid input is unchanged.

## [0.12.8] - 2026-12-17

### Changed

- A private file under `docs/` was removed; the CHANGELOG, ROADMAP and oracle design page were reworded to match. The `mlmf-oracle` rules (S-60: names compare byte-exactly, no ask-and-store loop) are unchanged. No code changed.
- `Cargo.lock` refreshed with `cargo update -p smallvec -p sha2 -p ureq`: smallvec 1.16.4 to 1.16.6, sha2 0.11.1 to 0.11.3, ureq 3.5.0 to 3.6.0 (with ureq-proto 0.7.2 and rustls 0.23.49). Consumer note for `mlmf-source-hub`: ureq 3.6's default `rustls` feature now selects the `aws-lc-rs` provider, so a build compiles `aws-lc-sys` (C, with cmake). `cargo check` of `mlmf-source-hub`, `mlmf-core` and `mlmf-conformance` (all targets) and `cargo deny check` pass.
- ROADMAP S-31 cites board 688. S-63 and S-45 record a source-only consumer check of Fuel at `origin/main` 7c9d7d75: `Content::from_shards` uses `ShardedGguf::parse`; Fuel has no use of `ShardIndex` or `HubSource::open_ranged`.
- ROADMAP S-61 records the `fuel-formats` 0.99.1 bump attempt: it resolves (zip 9.9.0), but the fuel differential test in `crates/mlmf-conformance/tests/fuel_differential.rs` no longer compiles against it (3 errors), so the 0.24.0 pin stays. Reverted; no code or lock change from it.

## [0.12.7] - 2026-12-17

The `deny` job's cargo-deny action is repinned to the fix that restores the Docker action's `--all-features` default (coderipper 0.52.7); the job name, the checks and `deny.toml` are unchanged.

## [0.12.6] - 2026-12-16

The `deny` job runs cargo-deny from the checksummed release binary of CodeRipper's composite action (cargo-deny 0.20.2, SHA-256 checked, no Docker Hub pull, which throttles) instead of the EmbarkStudios Docker image. The job name, the checks and `deny.toml` are unchanged.

— lane: coderipper

## [0.12.5] - 2026-12-12

### Changed

- `mlmf-gguf`: metadata keys are now held in a hash index, so opening a file and
  looking up its keys take time in proportion to the number of keys. Parsed
  results, key order, reports and the public API are unchanged.
- The minimum `serde_json` is now 1.0.157, which fixes RUSTSEC-2026-0649,
  RUSTSEC-2026-0650 and RUSTSEC-2026-0659.

## [0.12.4] - 2026-11-26

### Changed

- `ROADMAP.md` S-57: the row said slices 1, 1b/2 and 3 were "on branch" `s57-stablehlo-attrs` and `s57-resource-dense`; both merged (#252, #253) and neither branch exists on origin (`git ls-remote --heads origin "s57-*"` is empty; the same query for `s68-*` finds one branch). The row now cites the PRs. Docs only; no code changed.
- `ROADMAP.md` S-58, S-61, S-62, S-68: "this PR" and "proposed" replaced by the merged PR numbers #161, #174, #187, #255 (found by `git log origin/main --grep` on each row's subject). Other rows' "N proposed" version tags are left as written.

## [0.12.3] - 2026-11-25

### Changed

- `ROADMAP.md` updated; CI pin moved to coderipper `467fd259` (installs CodeRipper 0.48.1). No code changed.

## [0.12.2] - 2026-11-24

### Changed

- Published-crate check: crates.io lists only `mlmf` 0.1.0 and 0.2.0 (tags `v0.2.1` and `v0.3.0` were never published). Both archives were downloaded and every `src/` file hashed against git: 0.1.0 equals commit `70a233e`, 0.2.0 equals `d4f55d5`.
- `ROADMAP.md` rows updated to match. No code changed.

## [0.12.1] - 2026-11-23

### Changed

- Documentation only; no code changed.

## [0.12.0] - 2026-11-23

### Added
- `mlmf_stablehlo::read_builtin_dense_constants` (`crates/mlmf-stablehlo/src/builtin.rs`): reads the builtin dialect's inline `DenseTypedElementsAttr` and `dense_resource` constants (the resource section) and returns each as a `BuiltinDenseConstant`: attribute index, shape, builtin element-type code and name, bytes per element, where the bytes live (`DenseSource::Elements` or `DenseSource::Resource { key }`) and their absolute byte range. A splat is returned as the one element stored; an `i1` blob as stored (packed); a type whose code is not named is reported as the code, never guessed.
- Limit, stated plainly: this reads the constants one producer wrote (`MLIR24.0.0git`, bytecode version 6, via jaxlib 0.12.1), not StableHLO files in general. Not read: dense arrays, string and sparse elements, dynamic or unranked types (an error, never skipped), and external resource groups (their entries are stepped over and not counted toward a handle; handle numbering across several dialect groups is tested on hand-built sections laid out per the MLIR spec, not on a second producer's output).
- Codes and layouts are MLIR's own (`BuiltinDialectBytecode.td`, `BytecodeReader.cpp`, `BytecodeWriter.cpp`, read 2026-11-21).

### Breaking
- Removed `TensorError::VersionedDialect` (see Changed): a caller that names the variant no longer compiles.

### Changed
- `read_vhlo_dense_constants` now reads past a versioned dialect's version blob (`size: varint, bytes`, as the bytecode specification lays it out) instead of refusing the file with `TensorError::VersionedDialect`. **Removed: `TensorError::VersionedDialect`** (the enum is `#[non_exhaustive]`, so a caller with a wildcard arm is unaffected; one that names the variant no longer compiles).

### Verified
- `crates/mlmf-stablehlo/tests/builtin_dense.rs` states MLIR's own printed values for `crates/mlmf-stablehlo/tests/fixtures/builtin_dense.mlirbc` (written by `crates/mlmf-stablehlo/tests/make_builtin_fixture.py` through jaxlib 0.12.1, re-parsed in a fresh process: same text): 12 constants over f32, f64, bf16, i8, si16, ui16, i32 (splat), i1 (packed), i12, i4 and two `dense_resource` blobs (4- and 8-aligned) resolved by handle. Sixteen mutations (the last two: counting external entries, restarting the handle index per group) (attribute, type and element codes, byte widths, signedness, padding byte, entry running offset, blob-kind guard, padding advance, version skip) each turn the tests red; four survived the first test set and led to the si16/i12/i4/f64 assertions and a unit test on the dialect section.

## [0.11.50] - 2026-11-21

### Added
- `mlmf_stablehlo::parse_attr_type_offsets` (`crates/mlmf-stablehlo/src/offsets.rs`): reads the MLIR bytecode attribute/type offset section and returns each attribute and type as an `AttrTypeEntry` (kind, owning dialect index, custom-encoding flag, absolute byte range). Nothing inside an entry is read; the sizes must exactly fill the attribute-and-type section or the read is an error.
- Limit, stated plainly: measured on 3 fixtures from 2 producers (`StableHLO_v1.18.0` via JAX, and `MLIR24.0.0git`), not on StableHLO files in general. This is slice 1 of ROADMAP S-57; no constant is extracted yet.
- Verified against MLIR's own reader (jax 0.12.1): the two weights it prints for the JAX fixture are exactly the tail bytes of two attribute entries (`crates/mlmf-stablehlo/tests/attr_type_offsets.rs`). Four mutations of the reader each turn the tests red (one survived until the group-overrun test was added).

### Changed
- `README.md`: the published-version line now reads what crates.io shows (23 of 23 publishable crates at 0.11.49, measured 2026-11-20).

### Added (S-57 slice 1b/2, VHLO dense constants)
- `mlmf_stablehlo::read_vhlo_dense_constants` (`crates/mlmf-stablehlo/src/tensors.rs`): reads the string and dialect sections, finds the `vhlo` dialect, and returns each `TensorV1Attr` as a `DenseConstant` (attribute index, shape, VHLO element-type code and name, bytes per element, absolute byte range of the data). An element-type code it does not name is reported as the code; an `i1` blob is returned as stored (VHLO may pack it); a `TensorV1Attr` it cannot describe, or a versioned dialect, is an error, never a skip.
- Limit, stated plainly: measured on one file with weights from one producer (`StableHLO_v1.18.0` via JAX 0.12.1). Builtin `DenseElementsAttr` and `dense_resource` constants (the resource section) are NOT read yet. Codes are VHLO's own (`VhloBytecode.cpp`, openxla/stablehlo `main` 973c34a, 2026-11-21).
- Verified: the two printed JAX weights (`tensor<3x4xf32>`, `tensor<3xf32>`) come back with exactly MLIR's values as bytes (`crates/mlmf-stablehlo/tests/dense_constants.rs`). Six mutations of the new reader (zigzag, string-length order, element name, blob start, type-index space, dialect filter) each turn the tests red.

## [0.11.49] - 2026-11-19

### Changed
- Audit ordered by pm-kernels 2026-11-19, run at `origin/main` f42150b: one command per headline claim. Wrong or stale claims were replaced, not caveated.
- `ROADMAP.md` `licence` row: "every tracked file carries SPDX" was false (7 of 212 lacked it: `crates/mlmf-gguf/src/metadata/tests.rs`, `crates/mlmf-gguf/src/sharded/tests.rs`, `crates/mlmf-gguf/src/tensors/tests.rs`, `crates/mlmf-gguf/src/tensors/tests/container.rs`, `crates/mlmf-gguf/src/tensors/tests/records.rs`, `crates/mlmf-gguf/src/value/tests.rs`, `crates/mlmf-test-support/tests/corpus_currency.rs`). The header is added; the row records the re-measurement.
- `README.md`: "the `mlmf-*` crates published at that version are the supported ones" replaced by what crates.io shows (newest published 0.11.29, `main` 0.11.48, `mlmf-lora` absent).
- `ROADMAP.md` S-57: "open, when a consumer asks" replaced by CireSnave's 2026-11-19 ruling (unblocked, ranked by consumer demand).

### Verified (command, result, control)
- README crate table: all 25 `crates/*` present, links resolve, `cargo test --workspace` 125 result lines, 921 passed, 0 failed; `cargo deny check` and `cargo audit` pass.
- "A skip is not a pass": with `MLMF_GGUF_CORPUS=C:/nonexistent`, `crates/mlmf-gguf/tests/corpus.rs` prints `SKIPPED` and passes; with `MLMF_CORPUS_REQUIRED=1` it fails (control).
- `mlmf` on crates.io stops at 0.2.0; `mlmf-conformance`, `mlmf-test-support` are not on crates.io (as README says). UNVERIFIED as a headline: no crate is published at the workspace version (crates.io max 0.11.29, workspace 0.11.48) and `mlmf-lora` is not on crates.io at all: reported to the PM, publishing is theirs.

## [0.11.48] - 2026-11-19

### Changed
- `README.md`: the crate table now lists `mlmf-pt2`, `mlmf-stablehlo` and `mlmf-lora` (present under `crates/`, absent from the table), `mlmf-onnx` is described as reading and writing (ROADMAP S-58), and the stale "0.7.12 at the time of writing" is replaced by a pointer to the workspace `Cargo.toml`.
- Verified at `origin/main` 4a2242c: every `crates/*` directory now appears in the README (`for d in crates/*; do n=${d##*/}; grep -q "`$n`" README.md || echo "$n"; done` finds 0 missing; it found 3 before) and every table crate exists.

## [0.11.47] - 2026-11-17

### Added
- `deny.toml` (template: fishstringer's) and a `dependency-security` CI job running `cargo deny check`: advisories, licences, bans, sources. Additions to the template, ruled by the PM: `CDLA-Permissive-2.0` (webpki-roots 1.0.11 via ureq 3.5.0 <- `crates/mlmf-source-hub`) and `allow-wildcard-paths = true` for the workspace's `mlmf-test-support` dev-dependency paths.
- Verified on `origin/main` 0a60a90: `cargo audit` 0 vulnerabilities (1527 advisories, 142 crates); `cargo deny check` with this file passes, duplicates warn only.

## [0.11.46] - 2026-11-16

### Fixed

- `mlmf_source_hub::HubRangedFile` derived `Debug`, which printed its `token` (a Hugging Face bearer token) in any `{:?}` or log line. `Debug` is now written by hand and shows `Some("<redacted>")` or `None`. Found by CodeRipper 0.47.5 SEC-012 on mlmf#247. Test `debug_output_never_contains_the_bearer_token` in `crates/mlmf-source-hub/tests/ranged.rs`.

## [0.11.45] - 2026-11-16

### Changed

- `.github/workflows/ci.yml` calls the shared portfolio workflow at coderipper `c72a6e03479d914de8ea8a73609ba73e93a0de92` (0.47.5, was `33cc3b7e` 0.43.49).
- Rule-id migration: `tools/migrate-rule-ids.py` (from coderipper `c72a6e0`) reports nothing to migrate in this repo; no `.coderipper.toml` names a renamed check.

## [0.11.44] - 2026-11-15

### Changed

- `.github/workflows/corpus-tests.yml` sets `MLMF_IMATRIX_RAW_FILE` to the staged
  `C:/Models/imatrix/Llama-3.2-1B-Instruct.imatrix` (bartowski/Llama-3.2-1B-Instruct-GGUF at
  commit `067b946cf014b7c697f3654f621d577a3e3afd1c`, 1,314,426 bytes), so
  `crates/mlmf-gguf/tests/imatrix_raw.rs` runs on the self-hosted runner instead of announcing
  `SKIPPED` and failing the skip gate. CI workflow only; no crate changes.
- Verified by dispatching the workflow on this branch (run recorded in the PR).

## [0.11.43] - 2026-11-14

### Changed

- `ROADMAP.md`: S-66 records that the three Codacy-flagged test functions were split (#244). Docs only.

## [0.11.42] - 2026-11-14

### Changed

- Tests only, no behaviour change: `synthetic_image` (`lora_readback`), `compare` (`lora_gguf_roundtrip`) and `real_adapter_configs_are_written_back_as_read` (`lora_config_roundtrip`) are split into small helpers, the three functions Codacy flagged on #239, #240 and #241. Same assertions and error messages; the three test files give the same results as before (9, 6 and 1 tests pass; 7 of 7 adapter files with 1423 tensors, 7 of 7 configs with 175 top-level keys).

## [0.11.41] - 2026-11-13

### Changed

- `.github/workflows/corpus-tests.yml`: dropped `dtolnay/rust-toolchain` (a composite action that calls bash and may install into the shared `RUSTUP_HOME`); the self-hosted corpus runner gets Rust from the machine install, so `cargo` is called directly. CI-only; the workflow is inert until `CORPUS_RUNNER_ENABLED` is set and was not run here.
- Same workflow: `RUSTC_WRAPPER` is cleared (the machine value names another account's sccache), a toolchain probe step prints PATH and versions, and the final "no skips" step now fails on a log with no `test result:` line or with a cargo build error (a green step over four failed builds proved nothing, run 43457440425). Checked locally against five synthetic log sets (good passes; compile error, no result line, error code, skip all fail).

## [0.11.40] - 2026-11-13

### Changed

- `ROADMAP.md`: S-14 records that `crates/mlmf-hf-config` landed (#231); S-65 records CireSnave's rulings on board 421 and what steps 4 and 5 consist of, with their limits (one GGUF adapter, F16 only; the PEFT tensor comparison is between two readers, not yet a write and re-read of an adapter file). Docs only.

## [0.11.39] - 2026-11-13

### Added

- `mlmf_hf_layout::config::ConfigJson::to_json`: CireSnave's ruling 421, option A (via the PM): the writer carries every key as read, so read, write, read of an adapter config is faithful. `ConfigJson` keeps the parsed document and writes it back: nested objects stay nested, and `null`, `{}`, an array with an object or a null in it, and an integer too large for `u64` are written as declared (the shapes `MetaValue` cannot hold and `parse` reports as unreadable). Nothing is added, renamed or completed, so an undeclared key stays undeclared. Keys come out sorted and two-space indented; the original key order and whitespace are not kept. No `serde_json` type is in the public signature.
- Tests: `crates/mlmf-hf-layout/tests/config_write.rs` (every unrepresentable shape, number spellings, undeclared stays undeclared, sabotage red) and `crates/mlmf-conformance/tests/lora_config_roundtrip.rs` over the real PEFT `adapter_config.json` files in the LoRA corpus, comparing against a `serde_json` read of the original bytes that does not use `ConfigJson`. `reachability.rs` now expects sixteen public fns.

## [0.11.38] - 2026-11-13

### Added

- `crates/mlmf-conformance/tests/lora_gguf_roundtrip.rs`: CireSnave's ruling 421 (same form, tensors already encoded, no `scale` accessor) needs no adapter-specific GGUF writer, because an adapter is a GGUF file and `mlmf_gguf::encode_gguf` already carries every key and tensor. This measures it on the one real GGUF adapter in the LoRA corpus: read, write back as read, read again, and every metadata key and value, every tensor's type, dims and payload bytes, `GgufAdapterInfo` and the A/B pairing are equal; no key is added and `adapter.lora.alpha` stays the declared 16.0. Each comparison is sabotaged (flipped byte, added key, changed alpha, dropped tensor, changed dim) and goes red with the mutation asserted applied. Limit: one adapter file, F16 tensors only. Announces `SKIPPED` without the corpus and fails under `MLMF_CORPUS_REQUIRED`.

## [0.11.37] - 2026-11-12

### Added

- `crates/mlmf-conformance/tests/lora_readback.rs`: the comparison a LoRA adapter writer must later satisfy (S-65 step 4, not started), stated on the read side first. `compare` holds tensors as name, dtype, shape and payload bytes and compares them as sets; here `mlmf-safetensors` is read against the upstream `safetensors` crate over a synthetic adapter (always runs) and over the real adapter files in the LoRA corpus (7 of 7 files, 1423 tensors, equal to the S-65 step 1 measurement; announces `SKIPPED` or `PARTIAL` and fails under `MLMF_CORPUS_REQUIRED`). Each comparison is sabotaged (flipped byte, dropped tensor, reshape, same-width dtype swap, rename), each goes red with the mutation asserted applied, and a reordered copy stays equal.

## [0.11.36] - 2026-11-12

### Added

- `crates/mlmf-lora/src/lib.rs`: `pair_gguf_tensors` pairs `<base>.lora_a` / `<base>.lora_b` (same `pairs` / `orphans` / `others` contract as `pair_tensors`, `module` = the base tensor name); `gguf_rank` reads the rank from the shapes (ggml order, `lora_a` `[in, r]`, `lora_b` `[r, out]`) and returns `None` unless the two halves agree, since a GGUF adapter has no rank key and a disagreement is not guessed at; `GgufAdapterInfo::from_source` reads `general.type`, `general.architecture`, `adapter.type` and `adapter.lora.alpha` from any `MetadataSource`, every field `Option` (an absent alpha is `None`, an absent `general.type` is not an adapter).
- Verified: unit tests in `crates/mlmf-lora/tests/adapter.rs`, and `crates/mlmf-conformance/tests/lora_adapter.rs` over the 308 measured tensors of the real `makaveli10` GGUF adapter (154 pairs, no orphans, rank 32 on every pair). Four sabotages (rank from the wrong dimension, rank ignoring agreement, swapped suffixes, `is_adapter` always true) each turned a test red. Limit: the metadata test builds its source from the values `lora-measurements.tsv` records rather than reading the GGUF file, and the one real GGUF adapter has no embedding adapter, so the converter's transposed embedding case is covered only by the `None` rule, not by a measurement.

## [0.11.35] - 2026-11-12

### Added

- New crate `mlmf-lora` (depends on `mlmf-core` alone, no I/O). `AdapterConfig::from_source` reads the declared `adapter_config.json` fields from any `MetadataSource`, every field `Option`: an absent `r` is `None`, never PEFT's class default of 8, and no scale is computed. `use_rslora` / `fan_in_fan_out` keep how they were declared (`Flag::Bool` or `Flag::Text`, measured as both), `target_modules` is a list or a single string, `rank_pattern` / `alpha_pattern` entries are read per module, and a key that is declared but unreadable (`null`, `{}`, wrong type) is listed in `unreadable`, never reported absent. `pair_tensors` pairs `lora_A` / `lora_B` (and `lora_embedding_A` / `_B`) by name; every input tensor lands in `pairs`, `orphans` or `others`, so `lm_head.base_layer.weight` is kept, not dropped.
- Verified: unit tests over a fake source, and `crates/mlmf-conformance/tests/lora_adapter.rs` over `ConfigJson` and the tensor rows of seven real adapters in `lora-measurements.tsv` (population, pair, orphan and other counts asserted per file). Three sabotages (default `r` to 8, drop non-LoRA tensors, skip key unescaping) each turned a test red. The unescaping one is a real finding: `ConfigJson` escapes dots in nested keys, so a module-name pattern key arrived as `layers\.0\.v`. A non-empty `rank_pattern` and a string `target_modules` were not found on the Hub; those cases are synthetic.
- GGUF reading, writers and the round trip are later steps. `Cargo.lock` carries the new crate's entry, which a new member requires; no version line is edited.

## [0.11.34] - 2026-11-12

### Added

- `crates/mlmf-test-support/data/lora-measurements.tsv` now also measures five more real adapters (two `use_rslora`, two embedding adapters, one Gemma2) and the `adapter_config.json` of each, with revisions in `crates/mlmf-test-support/data/corpus-provenance.tsv`. `tools/lora_measure.py` prints a config's keys with Python repr.
- Measured: `use_rslora` is the string `'True'` in one real file and the boolean `True` in another; an embedding adapter stores `lora_embedding_A` `[r, vocab]` and `lora_embedding_B` `[dim, r]` with no `.weight` suffix, beside a full `embed_tokens.base_layer.weight`, in BF16 while the adapter halves are F32 in one file.
- NOT FOUND after searching the Hub: a non-empty `rank_pattern`, a string `target_modules`. No row claims them.

## [0.11.33] - 2026-11-11

### Added

- `crates/mlmf-test-support/data/lora-measurements.tsv`, produced by `tools/lora_measure.py` (an independent reader sharing no code with any crate), and `crates/mlmf-test-support/tests/lora_measurements.rs` replaying it. Three real public adapters are recorded in `corpus-provenance.tsv`: two PEFT (rank 16 and 32) and one llama.cpp-converted GGUF (rank 32, llama).
- Measured, in those files only: PEFT tensors sit under `base_model.model.`, `lora_A` is `[r, in]` and `lora_B` is `[out, r]`, all F32; a PEFT adapter targeting `lm_head` also stores `lm_head.base_layer.weight` (a third tensor class, neither A nor B, not an orphan); B's `out` follows the projection (grouped-query `k_proj` is 16, not the hidden size). GGUF names are `<base>.lora_a` / `.lora_b` with ggml's reversed order (`lora_a` `[in, r]`, `lora_b` `[r, out]`), carry `adapter.lora.alpha` and no rank key.
- Not covered, so step 2 must fetch before fixing a type: `rank_pattern`, `use_rslora`, string `target_modules`, an embedding adapter, a GGUF embedding `lora_a` transpose.
- Verified by sabotage: a wrong rank, a dropped `lora_b` row and a changed alpha each turn a test red; the restored table is green.

## [0.11.32] - 2026-11-11

### Changed
- Version and CHANGELOG edits move out of pull requests (CireSnave 2026-11-12, relayed by the PM: every PR stops editing version lines, so stacked and parallel PRs stop conflicting). A PR now adds one `changelog.d/<topic>.md` fragment and edits no `Cargo.toml` version, `Cargo.lock` or `CHANGELOG.md`; the PM stamps the allocated number at merge with `tools/stamp-version.py`. New: `tools/stamp-version.py`, `tools/check-fragment.py`, `.github/workflows/changelog-fragment.yml` (fails a PR with no fragment, two fragments, or both a fragment and a version edit) and `changelog.d/README.md`. This PR bumps its own version once, as the PM allowed.
- `tools/stamp-version.py` and `tools/check-fragment.py` are the PM's kit scripts, unchanged (third copy; byte-compared with the kit after the line endings are normalised). The kit writes this repo's dated heading (`## [x.y.z] - date`) itself. The kit's first copy had left `Cargo.lock` unstamped for a workspace where every crate inherits `version.workspace = true` (this repo); the kit has since been fixed upstream and this copy is the fixed one. Measured by stamping 99.99.99 onto the branch with the fixed script: `Cargo.lock` (24 entries) and the manifests change, `cargo metadata --locked` succeeds, and no `0.11.32` remains in any `Cargo.toml` or `Cargo.lock`.

## [0.11.31] - 2026-11-11

### Added
- Design note for reading and writing LoRA adapter files (ROADMAP S-65, CireSnave 2026-11-11, via the PM: "Have MLMF add reading and writing of LoRA adapters to its roadmap."): `docs/superpowers/specs/2026-11-11-lora-adapter-files-design.md`. It covers the PEFT form (`adapter_config.json` plus `adapter_model.safetensors`) and the GGUF adapter form (`general.type = "adapter"`), both read from public PEFT and llama.cpp sources; every declared field is an `Option` and a PEFT class default is never filled in; adapters stay separate from base weights (no merge, which is conversion); and the acceptance test is a measured round trip. The tensor-name prefix, shapes and GGUF dimension order are named as unmeasured and left to step 1. Documentation only; no code.

## [0.11.30] - 2026-11-11

### Changed
- `.github/workflows/ci.yml`: the coderipper `portfolio.yml` caller is repinned to `33cc3b7e4ab9305b5244092842fc7f6f6b686983` (`# 0.43.49`), the commit whose reusable workflow installs coderipper 0.43.49 (PM `[TASK]` 2026-11-12 after coderipper#307, replacing the 0.43.41 pin of coderipper#303). The scan stays advisory and non-blocking. No library change.

## [0.11.29] - 2026-11-10

### Added
- New crate `mlmf-hf-config` (ROADMAP S-14, CireSnave 2026-11-10, via the PM: "S-14: A.  Filling in verified defaults we can be sure are always correct is not outside what MLMF should do... Rebuild the parser."; design in `docs/superpowers/specs/2026-11-10-mlmf-hf-config-design.md`). `num_key_value_heads(&dyn MetadataSource)` and `head_dim(&dyn MetadataSource)` return the declared value, or, when the field is absent from a complete source and the declared `model_type` is in `TABLE`, a cited class default, each as a `Resolved { value, source }` whose `Source` says `Declared` or `ClassDefault { class, transformers }`. `TABLE` holds ten entries (llama and phi3 `num_key_value_heads` = the declared `num_attention_heads`; mistral and mixtral 8; qwen2 32; qwen3 32 and `head_dim` 128; gemma 16 and 256; gemma2 `head_dim` 256), each constant across every transformers minor release from the one that introduced the class to v4.57.0. gemma2 `num_key_value_heads` is NOT in it: 16 in 4.42 to 4.46, then 4. A declared-but-unusable value (a string, a null), an unlisted or missing `model_type`, a head-count default whose `num_attention_heads` is not declared, and an incomplete source all stay `None`; nothing coerces. It reads any `MetadataSource` and depends on `mlmf-core` alone, so `mlmf-hf-layout`'s `ConfigJson` works with it without a crate-to-crate edge (C4); the PM's suggestion was to depend on `mlmf-hf-layout`, which this avoids. Tests: `crates/mlmf-hf-config/tests/defaults.rs` (behaviour) and `crates/mlmf-hf-config/tests/pinned_sources.rs`, which holds every table entry to a verbatim excerpt of the transformers source line it cites (`crates/mlmf-hf-config/tests/pinned/`, Apache-2.0, attributed in each file). Additive.

## [0.11.28] - 2026-11-10

### Added
- Design note for `mlmf-hf-config` (ROADMAP S-14, CireSnave 2026-11-10, via the PM: "S-14: A.  Filling in verified defaults we can be sure are always correct is not outside what MLMF should do... Rebuild the parser."): `docs/superpowers/specs/2026-11-10-mlmf-hf-config-design.md`. It records that the gap plan's two defaults are not universal (read at transformers v4.57.0: an absent `num_key_value_heads` is the head count for llama and phi3 but 8, 16, 32 or 4 for mistral, mixtral, gemma, gemma2, qwen2 and qwen3; an absent `head_dim` is a fixed 128 or 256 for qwen3 and gemma), and proposes a per-`model_type` default table, each entry citing the config class, the transformers version and a test pinning the cited line, with absent staying absent otherwise. Documentation only.

### Changed
- ROADMAP S-31: the graph and operator export rows are closed as moved to ML-ConvertAnt (CireSnave 2026-11-10, via the PM: a "translation layer between Fuel's computation graph and ONNX's"); MLMF reads and writes ONNX and S-54 stays done. ROADMAP S-14 points at the design note.

## [0.11.27] - 2026-11-10

### Added
- `.github/workflows/corpus-tests.yml`: the corpus tests run on the self-hosted runner (ROADMAP S-36, CireSnave 2026-11-10, via the PM: "S-36: A"). Triggers are push to `main`, a daily schedule and manual dispatch, never `pull_request`; the job reads no secrets and the token is read-only. It sets `MLMF_CORPUS_REQUIRED=1` so a missing corpus fails the tests that would have skipped, and its last step fails the run if any captured test output contains `SKIPPED` or `PARTIAL:` (and if fewer than four logs were captured, so an empty set cannot read as zero skips). It is inert until the repository variable `CORPUS_RUNNER_ENABLED` is `true` and a runner labelled `mlmf-corpus` is registered. Not covered, and named as such in the workflow: `mlmf-pickle`'s `corpus_pth`, `mlmf-gguf`'s `imatrix_raw` and `mlmf-source-hub`'s `live_hub`. No library change.

## [0.11.26] - 2026-11-10

### Changed
- CI runs `cargo test`, `cargo clippy` and `cargo doc` with `--workspace` (ROADMAP S-22, CireSnave 2026-11-10, via the PM: "S-22: Switch to whole workspace."). A whole-workspace clippy (`-D warnings`, all targets) and doc (`RUSTDOCFLAGS=-D warnings`) run was clean on `main` before the switch, which the retired root crate used to prevent. The 69 per-crate plain test, doc and clippy steps are gone; the steps that name one crate are the second-configuration ones (`--no-default-features`, a feature, a corpus).
- The old `ci_coverage` test file is deleted, as its header said it would be. Its toolchain-pin, redirect-needs-`shell: bash` and no-default-features guards live on in `crates/mlmf-core/tests/ci_hygiene.rs`, with a new `the_workspace_steps_are_present_and_armed` that requires the three workspace steps and `RUSTDOCFLAGS: -D warnings` on the doc step (sabotaged: removing that variable turned it red). Tests only; no library change.

## [0.11.25] - 2026-11-10

### Changed
- SPEC section 4.3 records that `MetaValue` means the same thing in every format and that nothing coerces (ROADMAP S-40, CireSnave 2026-11-10, via the PM: "S-40: Same meaning in every format, no coercion."). Documentation only: `crates/mlmf-core/src/meta.rs` already pins the non-coercing behaviour in its tests (`as_u64` widens within a kind and answers `None` across kinds).

## [0.11.24] - 2026-11-10

### Removed
- GGUF v1 code and the big-endian transcoder question, closed by CireSnave's rulings of 2026-11-10 relayed by the PM (ROADMAP S-06: "Delete any GGUF version 1 file code."; S-07: "If not [any big-endian GGUF downloadable], stop work on big-endian GGUF until someone supplies one."). Deleted the `v1_deferral` test of mlmf-gguf (the bookmark test that asserted v1 was refused), the "GGUF v1 is refused, and that is a decision" section of `crates/mlmf-gguf/src/lib.rs` (replaced by a short note that any version other than 2 and 3 is refused by name), and the `mlmf_refuses_v1_that_fuel_reads` test with its `MLMF_V1_FIXTURE_REQUIRED` flag in `crates/mlmf-conformance/tests/fuel_differential.rs` and its CI comment. The generic `GgufError::UnsupportedVersion` refusal and the named `ByteSwapped` refusal stay; no behaviour changes. The v1 corpus FILE `legacy/tinyllamas-stories-260k-f32.gguf` stays on disk (PM, 2026-11-10: the ruling was about code, not data, and the file is shared and has no upstream copy); no code added here refers to it, and the corpus tests still tolerate it being refused.

## [0.11.23] - 2026-11-10

### Removed
- `MLMF_TEAM_BRIEFING.md` (ROADMAP S-46, CireSnave 2026-11-10, via the PM: "S-46: Delete it."). Its own header warned it was stale and its body called v0.1.0 production-ready. No code changed.

## [0.11.22] - 2026-11-10

### Added
- `mlmf-source-hub`: `RemoteHash::verify(&self, path)` (ROADMAP S-64 slice 2, hash verification). Checks a file on disk against the hash the Hub reported: `Sha256` is the sha256 of the bytes, `GitBlobSha1` is the git blob id, sha1 of `"blob <size>\0"` plus the bytes with `<size>` read from the file. The file is streamed, hex case is ignored, and a missing file or a mismatch is a `HubError` naming the kind and both values, never a match. It is a separate call, not folded into `fetch`: a caller that listed the repo holds the hash and chooses to verify. New direct dependencies `sha1` and `sha2` (RustCrypto, crates.io, latest 0.11), approved by the PM `[TASK]` of 2026-11-10; `crates/mlmf-source-hub/tests/direct-deps.allow` lists them. Tests in `crates/mlmf-source-hub/tests/verify.rs` use values from `git hash-object` and `sha256sum`; dropping the size header from the blob hash was sabotaged (applied, verified by count) and two tests went red. Additive.

## [0.11.21] - 2026-11-10

### Changed
- `mlmf-source-hub`: a dropped download is resumed by the next call (ROADMAP S-64, Range resume). `HubSource::fetch` and `fetch_to` (and `fetch_to_with_progress`) used to restart at byte 0 over whatever `<name>.part` a drop left behind. A download now writes a sidecar `<name>.part.meta` naming the repo, revision and file, and the next download resumes the `.part` with `Range: bytes=<len>-` ONLY if the sidecar matches exactly: a `.part` from another revision or file, or with no sidecar, is discarded, because appending to it would give a corrupt file with the right name. It resumes only on a 206 whose `Content-Range` starts at that length; a 200 (a server that ignores `Range`), a failed ranged request, or a 206 that starts elsewhere falls back to one plain request for the whole file. The finished file must equal the size the server declared (`Content-Range` total when resuming, else `Content-Length`) or the download is an error and nothing is renamed into place. `Progress.downloaded` starts at the resumed offset. The sidecar is removed on success. No API change and no new dependency. Tests: `crates/mlmf-source-hub/tests/resume.rs` (loopback; two guards sabotaged and went red: trusting a `.part` whatever its sidecar says, and accepting a 206 at any start). Resuming does not verify content: a resumed file is as trustworthy as the `.part` was, and hash verification (S-64 slice 2) is the guard for that.

## [0.11.20] - 2026-11-10

### Added
- `mlmf-source-hub`: `HubSource::fetch_to_with_progress` and `Progress` (ROADMAP S-64, progress callback). `fetch_to` with a callback run after every chunk written, given the bytes written so far (`downloaded`, never decreasing) and the size the server declared (`total`, `None` for a reply with no `Content-Length`, never a guess). `fetch_to` is now this with a callback that does nothing; the download copy loop is a 64 KiB read/write loop in place of `io::copy`, and `fetch` is unchanged in behaviour. Tests in `crates/mlmf-source-hub/tests/fetch_to.rs`: the counts grow strictly to the full size with the declared total, and a dropped download reports only the bytes that arrived (the cumulative count was sabotaged to a per-chunk size and the growth test went red). Additive.

## [0.11.19] - 2026-11-10

### Added
- `mlmf-source-hub`: `HubSource::fetch_to` (ROADMAP S-64, fetch-to-path). Downloads one file at a revision to exactly the path the caller names and returns the commit SHA it came from. It neither reads nor writes the cache, and always downloads; missing parent directories are created. The bytes go to `<dest>.part` and are renamed into place, so `dest` is the complete file or what it was before: a dropped download leaves an existing `dest` untouched, and a complete one replaces it. Test: `crates/mlmf-source-hub/tests/fetch_to.rs` (the dropped-download guard was sabotaged by writing straight to `dest`, and went red). Additive.

## [0.11.18] - 2026-11-10

### Fixed
- `mlmf-source-hub`: `HubSource::fetch` named the temp file of an in-progress download with `with_extension("part")`, which REPLACES the extension, so `model.gguf` and `model.bin` in one directory both used `model.part` (a dropped fetch of one left a file the other would reuse, and two concurrent fetches wrote the same file). The temp file is now the full name plus `.part` (`model.gguf.part`). A dropped download still leaves only the `.part`, never a short file at the real name. Test: `crates/mlmf-source-hub/tests/part_name.rs` (red before the fix, on the missing `model.gguf.part`).

## [0.11.17] - 2026-11-10

### Added
- `mlmf-gguf`: `ShardedGguf`, `ShardInput`, `ShardSlice`, `ShardedError` (ROADMAP S-63 slice 2). One `TensorContainer` over the N files of a `gguf-split` model, given in any order and checked with `validate_shard_set`. The shards are laid end to end in `split.no` order and each descriptor's range is shifted by the summed lengths of the shards before it, so a range from this container is a position in that concatenation, NOT a file offset: read through `tensor_bytes`, or turn a range into a shard and a shard-local range with `locate`. A tensor whose range runs past its own shard is an error for the whole set (its virtual range would otherwise land in the next shard's bytes); a name declared in two shards keeps the first and is reported; metadata is shard 1's and nothing is merged. Pure: it opens nothing. Additive.

## [0.11.16] - 2026-11-10

### Added
- `mlmf-source-hub`: `HubSource::list_files`, `FileListing`, `RemoteFile`, `RemoteHash` (ROADMAP S-64 slice 1). Lists a repo's files at a revision with size and hash, following `Link: rel="next"` pages. The Hub's sha256 exists only for LFS files; every other file has a git blob sha1, so `RemoteHash` is `Sha256` or `GitBlobSha1`. Refuses an unknown entry type, a malformed entry, and a next-page link that leaves the configured endpoint (the token is never sent elsewhere). Additive; no new dependency. Verifying a downloaded file against its hash is a later slice.

## [0.11.15] - 2026-11-10

### Added
- `mlmf-gguf`: `validate_shard_set`, `ShardFacts`, `ShardSetError` (ROADMAP S-63 slice 1). Pure: takes the file name, `SplitInfo` and tensor count the caller read from each shard and confirms they are exactly one complete `gguf-split` set, returning the shards in `split.no` order. Refuses an empty input, a differing prefix or `split.count`, a file name that disagrees with `split.no`, a duplicate or missing shard, and a declared `split.tensors.count` that is not the sum; an undeclared total is not checked or guessed. Additive.

## [0.11.14] - 2026-11-09

### Changed
- Docs: ROADMAP rows S-63 (merged sharded-GGUF reader, lightbulb B5 second half) and S-64 (`mlmf-source-hub` listing with hashes, fetch-to-path, progress, resume; lightbulb F1) added. No code change; both rows are open and not started.

## [0.11.13] - 2026-11-06

### Changed
- Docs: ROADMAP row D-13 closed; two stale statements in the gguf-tensors and source-file plans annotated, originals kept.

## [0.11.12] - 2026-11-06

### Changed
- Docs: ROADMAP row D-12 closed; the gptq and awq plans carry a status line on how `quant_method` is handled in the shipped readers.

## [0.11.11] - 2026-11-06

### Changed
- Docs: ROADMAP row D-11 closed; the ggml plan line about a future `mlmf-ggjt` marked superseded by the 2026-09-26 ruling, original text kept.

## [0.11.10] - 2026-11-05

### Changed
- Docs: ROADMAP row D-08 closed; the SPEC paragraph on `mlmf-source-file` / `mlmf-hf-layout` marked superseded, original text kept.

## [0.11.9] - 2026-11-05

### Changed
- Docs: ROADMAP row D-07 closed; five stale cells and four plan items of the fuel migration inventory marked superseded or done, original text kept; `ModelConfig` wording corrected (the typed struct is gone, `ConfigJson` is the reader), tokenizer parser named (`mlmf-hf-tokenizer`, BPE only).

## [0.11.8] - 2026-11-04

### Changed
- Docs: ROADMAP rows D-06 and D-09 closed with evidence (both claims were already false at `origin/main`); the superseded hf-layout metadata plan gets a status line.

## [0.11.7] - 2026-11-01

### Added
- U-2 corpus currency (ROADMAP S-35): `crates/mlmf-test-support/data/corpus-provenance.tsv` records source, revision and fetch date per corpus tier, and `corpus_currency.rs` fails when a fetch is older than 180 days or a tier replayed by `corpus-metadata.tsv` has no row. Offline: it measures age, not upstream. Test and docs only; no published crate changes behaviour.

## [0.11.6] - 2026-10-31

### Added
- `LICENSE-MIT` and `LICENSE-APACHE` in the 18 published crates that carried none, byte-identical to the root files (holder "Eric Evans", decision 263). All 21 published crates now ship both in their `cargo package --list`; `mlmf-conformance` and `mlmf-test-support` are `publish = false` and carry none.

## [0.11.5] - 2026-10-31

### Changed
- Docs: ROADMAP `licence` row closed. Decision 263 (copyright holder "Eric Evans") was already what the four `LICENSE-MIT` files say; measured, no file changed.

## [0.11.4] - 2026-10-31

### Changed
- Docs: ROADMAP rows S-01, S-03, S-11, S-19, S-20, S-27, S-28, S-29 and S-32 closed as moot, each with its grep and positive control in the row. The legacy root package they concern was retired in 0.7.12, or their work was delivered under other rows (S-47, S-48, S-49, S-51, S-54, S-58). No row was decided; the CALL each carried was overtaken by events.

## [0.11.3] - 2026-10-31

### Changed
- Docs: ROADMAP S-02 closed as moot. The GGUF quantizer stubs lived in `gguf_export.rs`, deleted in 0.7.12; the writer is `encode_gguf`, which takes already-encoded tensors. Quantizer encoders are conversion and belong to ml-convertant.

## [0.11.2] - 2026-10-31

### Changed
- Docs: ROADMAP S-42 closed as a census of the `mlmf-gguf` multi-assert tests (crude regex, ref 9ddbcc76); the mutation sweep is not done.

## [0.11.1] - 2026-10-31

### Changed
- Docs: ROADMAP S-41 closed with the measured cost of `array_len` / `array_get` on GGUF token lists. `array_get` is cheap; `GgufMetadata::parse` is O(vocab bytes) because it skips the array, not O(keys).

## [0.11.0] - 2026-10-31

### Added
- `mlmf-meta`: canonical keys `BOS_TOKEN_TEXT` and `EOS_TOKEN_TEXT`, and the HuggingFace rows for the token ids (`config.json:bos_token_id` / `eos_token_id`), the token texts (`tokenizer_config.json:bos_token` / `eos_token`), the two `add_*_token` flags and the chat-template names array (`tokenizer_config.json:chat_template_names`). The text keys have no GGUF row (GGUF declares an id and indexes its token table), and there is no `tokenizer_config.json:*_token_id` row, asserted by a test. `SpecialTokens::extract` now reads a token's text by two paths in order, a direct declaration first and then the token table, and records which in `SpecialToken::text_source` (`TextSource::{Declared, Indexed}`). New `SpecialTokens::unusable` names keys the file declared with a shape the extractor does not read, such as `config.json:eos_token_id` as a list of ids (Llama-3.1 declares three).
- `mlmf-conformance` `hf_meta`: `HfLayout` read through `mlmf-meta`, so the table's spellings are checked against what the producer emits, including the `chat_template.<name>` join `TemplateSet` needs; plus a local-checkpoint scan that announces its skip.

### Changed
- **Breaking** (`mlmf-meta`): `SpecialToken::id` is now `Option<u64>`, and `SpecialToken` has a new `text_source` field. A token declared by text alone, as HuggingFace's `tokenizer_config.json` does, has no id, and inventing `0` would be a supplied default. The GGUF path is unchanged in behaviour: `id` is `Some(n)` and `text_source` is `Some(Indexed)` when the table resolved it. Pre-1.0, so the second number moves; the PM allocates the version.

## [0.10.18] - 2026-10-31

### Added
- `mlmf-hf-layout`: `HfLayout::from_files` builds ONE `MetadataSource` over a checkpoint's sidecars, with keys spelled `<filename>:<key>` (S-15 PR2). `config.json`, `generation_config.json` and `special_tokens_map.json` are flattened to dotted paths exactly as `ConfigJson` does; `tokenizer_config.json` gives `tokenizer_config.json:bos_token` (and `eos_token`, `unk_token`, `pad_token`) as the token's text whether the file used a bare string or an `AddedToken` object, with declared flags as `...:bos_token.lstrip` and so on, the `add_bos_token` / `add_eos_token` booleans, every other leaf flattened, and the chat template under PM ruling A: the string, or the list entry named `default`, at `tokenizer_config.json:chat_template`, the other names in `tokenizer_config.json:chat_template_names` with one `tokenizer_config.json:chat_template.<name>` key per body. The `chat_template.jinja` and `chat_template.json` sidecars sit under their own filename keys and are never merged with the `tokenizer_config.json` ones. An explicit `null` token is absent; a typed key with the wrong shape, an unrepresentable leaf, and a template name declared twice are `Declaration::Unreadable`. A file name `HfLayout` does not read is refused by name. No `tokenizer_config.json:*_token_id` key exists.

## [0.10.17] - 2026-10-31

### Added
- `mlmf-hf-layout`: `TokenizerConfig::parse` reads `tokenizer_config.json` (`bos_token`, `eos_token`, `unk_token`, `pad_token` as text in either of their shapes, `add_bos_token`, `add_eos_token`, `chat_template`), with the chat template kept in the shape the file used (`ChatTemplate::Single`, or `Named` for the `{name, template}` list). An explicit `null` token is "declared nothing", not malformed (Qwen3 and Qwen2.5 declare `"bos_token": null`). `parse_chat_template_jinja` and `parse_chat_template_json` read the two sidecar spellings; sources are returned separately and never merged. First slice of ROADMAP S-15; measured over 16 Hub repos and 3 local checkpoints.

## [0.10.16] - 2026-10-31

### Added
- `mlmf-gguf`: `GgufModelConfig::effective_head_count_kv()` applies the one default the GGUF specification states for `head_count_kv`: absent with a declared scalar `head_count` gives `Uniform(head_count)`. The declared `head_count_kv` field is untouched, so declared and derived stay distinguishable. A declared `head_count_kv` is returned as declared; the result is `None` for per-layer or absent `head_count`, for a `head_count_kv` that was declared but unusable, and for an incomplete metadata index. Warrant: `ggml-org/ggml` `docs/gguf.md` at `6af560d55df03ad92116e3c0a697779584477e85`, line 465, "If not present or if present and equal to `[llm].attention.head_count`, the model does not use GQA", read as key/value heads equal to `head_count` (an inference, ruled acceptable by the PM).

## [0.10.15] - 2026-10-31

### Added
- `mlmf-source-hub`: `HubSource::open_ranged(repo, revision, filename)` returns a `HubRangedFile`, a `mlmf_core::RangedSource` that reads a Hub file by HTTP `Range` request instead of downloading it, so `mlmf-safetensors`' `parse_header_ranged` and `mlmf-gguf`'s `read_header_region` move only the header over the network. The length comes from a one-byte `Content-Range` probe, which also proves the server honours `Range`; a server answering 200 is an error, never a silent whole-file download. Every reply is checked (206, the `Content-Range` asked for, exactly the bytes asked for); a range past the end is `Truncated` before any request; nothing is cached. Also `HubSource::with_endpoint` (mirror or test server).
- `mlmf-source-hub` tests: `crates/mlmf-source-hub/tests/support/range_server.rs`, a loopback HTTP server that serves a blob with `Range` support and counts the bytes it sends, so "reads only the header" is measured on the wire. Closes the Hub half of ROADMAP S-08.

## [0.10.14] - 2026-10-31

### Changed
- ROADMAP: S-16 closed as superseded by S-13 (`GgufMetadata::model_config()`), with the reason recorded: the GGUF spelling is `{arch}`-templated and `mlmf-meta`'s lookups match static strings, and a one-sided cross-format row has no consumer. Reopens with the HuggingFace spellings (S-15). Docs only.

## [0.10.13] - 2026-10-30

### Added
- `mlmf-gguf`: `GgufMetadata::model_config()` returns `GgufModelConfig`, the model-shape keys the file DECLARES (`architecture`, `context_length`, `embedding_length`, `block_count`, `feed_forward_length`, `head_count`, `head_count_kv`, both layer-norm epsilons, `rope_freq_base`, `rope_dimension_count`, `vocab_size`). Every field is `Option`; nothing is derived from another field (`head_count_kv` is `None` when undeclared, never copied from `head_count`); the `{arch}` prefix is the file's own `general.architecture`; counts the file declares per layer are kept as `GgufCount::PerLayer`; a key present with a wrong shape or unreadable to the parser is named in `malformed` rather than folded into `None`. The key names were read from the 30 local corpus files (S-13).

## [0.10.12] - 2026-10-30

### Added
- `mlmf-safetensors`: `parse_header_ranged` and `parse_tensors_ranged` read the length prefix and header through a `mlmf_core::RangedSource` (exactly two ranges, `0..8` and `8..8 + header_len`) and return `RangedTensors`, whose `tensor_bytes` reads one tensor's range on demand. `SafetensorsError::Source` (non-exhaustive enum) reports a failing source.
- `mlmf-gguf`: `read_header_region` reads from a `RangedSource` until the key-value block and tensor directory both parse (doubling from `INITIAL_READ`, bounded by a caller `limit` and the source's length, never re-reading) and returns a `HeaderRegion`; `HeaderRegion::tensors` gives `RangedGgufTensors`. `GgufError::Source` (non-exhaustive enum) reports a failing source.
- ROADMAP S-08: the header half is done, the trait CALL is answered, and the hub HTTP Range implementation stays open. No tensor data is read while parsing, and the tests count the bytes read to prove it.

## [0.10.11] - 2026-10-30

### Changed
- `mlmf-hf-layout`: package description now names all four modules (shard index, `config.json`, `generation_config.json`, `special_tokens_map.json`) instead of only the shard index (ROADMAP D-10).
- ROADMAP: D-01, D-02 and D-03 closed on a measurement (the README claim is gone; `ONNX_SUPPORT.md` and `GGUF_EXPORT_SUMMARY.md` no longer exist). D-06, D-08, D-12 and D-13 stay open: they live in historical plan documents kept verbatim.

## [0.10.10] - 2026-10-30

### Changed
- ROADMAP: the nine open `src/...` rows of the file-length table are closed as obsolete. The root crate is retired (S-37), `git ls-tree -r origin/main` finds no file under `src/`, and no tracked `.rs` file exceeds 1000 lines. Docs only.

## [0.10.9] - 2026-10-30

### Added
- `mlmf-mlx` (S-23): new format-axis crate, `crates/mlmf-mlx`. `locate_layers` finds MLX-packed linear layers (`U32` `weight` `[out, in*bits/32]`, `scales` and `biases` `[out, in/group_size]`, plus the Linear's own optional `bias`) and `MlxConfig` parses `config.json`'s `quantization` section (`bits`, `group_size`, `mode`, each `Option`, none defaulted). Shapes were read from the real safetensors header of `mlx-community/Qwen2.5-0.5B-Instruct-4bit`. No I/O and no dequantization, so no packing-order claim is made beyond the shapes.

## [0.10.8] - 2026-10-30

### Changed
- `mlmf-test-support`: now holds the two corpus tables `data/corpus-metadata.tsv` and `data/corpus-safetensors.tsv` (moved from `crates/mlmf-gguf/tests` and `crates/mlmf-safetensors/tests`) and exports them as `GGUF_CORPUS_METADATA_TSV` and `SAFETENSORS_CORPUS_TSV`. The two `include_str!("../../...")` reads in `mlmf-conformance` that reached outside their crate (SUP-004) now go through it; no test reads outside its own package. No shipped API changed.

## [0.10.7] - 2026-10-30

### Changed
- ROADMAP: the `unused-parameters` / `unused-return-values` row closed on a measurement: 0 / 0 from `coderipper check` over all 22 members, with a seeded positive control. S-34 (provenance stamp) closed as moot under S-33.

## [0.10.6] - 2026-10-30

### Changed
- `Cargo.lock`: 30 packages updated to the latest compatible versions (`cargo update`; no manifest requirement changed). `crates/mlmf-core/tests/transitive-deps.snapshot` re-blessed for the five `mlmf-core` transitive bumps (smallvec, syn, thiserror, thiserror-impl, unicode-ident). `fuel-formats` stays at 0.24.0 on purpose, see ROADMAP S-61.

## [0.10.5] - 2026-10-30

### Changed
- ROADMAP: S-37 closed as obsolete; the root crate it describes was retired in 0.7.12.

## [0.10.4] - 2026-10-30

### Added
- `crates/mlmf-gguf/src/split.rs`: pure helpers for llama.cpp's split (sharded) GGUF layout, no I/O. `parse_split_file_name` reads `<prefix>-NNNNN-of-MMMMM.gguf`; `shard_file_names` builds the plain file names of every shard and refuses a prefix that could leave the model directory; `SplitInfo::from_source` reads `split.no` (u16, zero-based), `split.count` (u16) and `split.tensors.count` (i32, the total across shards) and rejects a missing `split.no`, `split.no >= split.count`, a `split.count` of 0 (the half-written placeholder) and a negative total; `SplitInfo::matches_file_name` compares a shard's declared position with its name. Key names, types and the zero-based numbering were checked against llama.cpp `master` on 2026-10-30. All new types are `#[non_exhaustive]`; additive. Requested by lightbulb.
- ROADMAP: S-62.
## [0.10.3] - 2026-10-30

### Changed
- `crates/mlmf-conformance/tests/fuel_differential.rs`: the GGUF/GGML AD-1 differential now compares payload bytes, in a weak form: mlmf `tensor_bytes` against the file buffer sliced by fuel's range, because `fuel-formats` 0.24 exposes offsets and no GGUF payload reader. Measured 2026-10-30 over the 30-file corpus: 30 files agreed, 2562 tensors, 1156925952 bytes identical; slicing one byte short turns it red. ROADMAP S-39 done. Test only; no library change.


## [0.10.2] - 2026-10-30

### Changed
- `crates/mlmf-conformance/tests/fuel_differential_safetensors.rs`: the AD-1 differential now compares tensor payload bytes (mlmf `tensor_bytes` against the reference `TensorView::data()`), not only descriptors and ranges. Measured 2026-10-30 over the 9-file corpus: 664 tensors, 2924751236 bytes, all identical; a one-byte truncation of the reference side turns it red. The GGUF/GGML half (`crates/mlmf-conformance/tests/fuel_differential.rs`) still compares ranges only, so ROADMAP S-39 is partial. Test only; no library change.

## [0.10.1] - 2026-10-30

### Changed
- ROADMAP: S-38 closed as obsolete. `loader.rs` (`load_safetensors_mmap`) no longer exists at `origin/main` and the `For now, use regular loading` comment is in no `.rs` file; `crates/mlmf-conformance/tests/mmap_zero_copy.rs` asserts `tensor_bytes` returns a borrowed `Cow` through a live mmap for both GGUF and safetensors. Documentation only.
## [0.10.0] - 2026-10-30

### Added
- **Breaking (struct shape):** `crates/mlmf-meta/src/template.rs` `TemplateSet` and `crates/mlmf-meta/src/tokens.rs` `SpecialTokens` gain `unreadable: Vec<String>` (format-spelled keys the file declared but the parse could not decode) and `index_incomplete: bool` (the source's `index_complete()` was `false`, so an empty result is not a fact about the file). Both extractors now read through `MetadataSource::declaration`, so an undecodable key is no longer indistinguishable from an absent one. Neither struct is `#[non_exhaustive]`, so a struct-literal construction outside this workspace breaks; `extract` callers are unaffected. The PM allocates the number.

### Changed
- ROADMAP: S-17 marked done.

## [0.9.1] - 2026-10-30

### Added
- `crates/mlmf-gguf/src/metadata.rs` `GgufMetadata::parse_from(&dyn ByteSource, origin)` and `crates/mlmf-safetensors/src/header.rs` `parse_header_from(&dyn ByteSource)`: the `ByteSource` entry points, equal to `parse` / `parse_header` over `source.as_bytes()`. Additive. The PM allocates the number.

### Changed
- `crates/mlmf-conformance/tests/mmap_zero_copy.rs` now reaches the mapped file through the new constructors.
- ROADMAP: S-10 marked done.


## [0.9.0] - 2026-10-30

### Added
- **Breaking (struct shape):** `crates/mlmf-meta/src/template.rs` `TemplateSet::malformed_names` records the three malformed template-name shapes that were dropped with no record: an empty-name key (`tokenizer.chat_template.`), a non-string element of the names array (`tokenizer.chat_templates[<i>]`) and a names key that is not an array (`tokenizer.chat_templates`). The field is new on a struct without `#[non_exhaustive]`, so a struct-literal construction outside this workspace breaks; `TemplateSet::extract` callers are unaffected. The PM allocates the number.
- `crates/mlmf-gguf/src/lib.rs`: a "Metadata only" doc section pointing at `GgufMetadata::parse`.

### Changed
- ROADMAP: S-18 marked done; S-09 closed as satisfied by `GgufMetadata::parse` (`crates/mlmf-gguf/src/metadata.rs:87`).
## [0.8.0] - 2026-10-30

### Changed
- **Breaking (behaviour):** `crates/mlmf-awq/src/config.rs` `AwqConfig::parse_from_model_config` now returns `Err` when `quantization_config.quant_method` is present but not a string, matching `mlmf-gptq`; it previously recorded `quant_method` in `malformed` and returned `Ok`. Every other wrong-shaped field still lands in `malformed`. Callers that matched on `malformed` containing `"quant_method"` must handle the `Err`; none exist in this workspace.
- ROADMAP: S-43 marked done.

## [0.7.35] - 2026-10-30

### Changed
- `crates/mlmf-core/tests/purity.rs`: the lexer, tokenizer and `use`-tree expander move to `crates/mlmf-core/tests/purity_scan/mod.rs` (788 lines to 488 plus 310), clearing the last File-length row. The scanner is moved unchanged apart from four `pub` markers; the policy and the five tests, including `the_gate_can_fail`, stay in `purity.rs` and run through it. No behaviour change.
- ROADMAP: that File-length row marked done.

## [0.7.34] - 2026-10-30

### Changed
- `crates/mlmf-gguf/src/metadata.rs` and `crates/mlmf-gguf/src/value.rs`: each `tests` module moves to `crates/mlmf-gguf/src/metadata/tests.rs` and `crates/mlmf-gguf/src/value/tests.rs` (1147 to 520 plus 626, 734 to 350 plus 383 lines). The one test edit: the case table in `decode_value_round_trips_every_type` becomes a `scalar_cases()` helper, because Codacy counted the moved function at 84 lines against a limit of 50. The same 99 `mlmf-gguf` unit tests run under the same names.
- ROADMAP: those two File-length rows marked done.

## [0.7.33] - 2026-10-30

### Added
- `SECURITY.md`: "Supported versions" (CireSnave 2026-10-29): the latest release line receives security fixes; an older line gets a backport only when it is small, otherwise the advisory says it is not fixed; no support period is promised.

## [0.7.32] - 2026-10-30

### Changed
- `crates/mlmf-gguf/src/tensors.rs`: the `tests` module moves to `crates/mlmf-gguf/src/tensors/tests/records.rs` and `crates/mlmf-gguf/src/tensors/tests/container.rs` (1419 lines to 560 plus two test files of about 430 lines each, each under Codacy's file-length limit), clearing the file-length row for it. No code change; the same 99 `mlmf-gguf` unit tests run under the same names.
- ROADMAP: that File-length row marked done.

## [0.7.31] - 2026-10-29

### Changed
- `mlmf-test-support` (new, `publish = false`): holds `armed` / `armed_by`, the REQUIRE-gate arming predicate that lived in `mlmf-core`'s `tests/support` directory. `mlmf-core`, `mlmf-gguf`, `mlmf-safetensors`, `mlmf-pickle` and `mlmf-conformance` take it as a `[dev-dependencies]` edge instead of a `#[path = "../../mlmf-core/..."]` include, which reached outside the including crate's package and would not resolve when its tests ran from the published tarball (ROADMAP SUP-004: 8 of the 10 reads; the 2 `include_str!` reads left are in the unpublished `mlmf-conformance`).
- `crates/mlmf-core/tests/deps.rs`: a plain `[dev-dependencies]` edge is allowed only to a workspace member whose own manifest says `publish = false`. A dev-dependency on a publishable member or an external crate, a `[dev-dependencies.NAME]` table and a `[target...dev-dependencies]` table are still refused. Tests: a publishable member, `publish = true`, a registry list and an external crate each refused; the real workspace read at least one edge.

## [0.7.30] - 2026-10-29

### Security
- Dependabot alert 1 (critical, `zip` <= 9.0.4, fixed in 9.0.5): `Cargo.lock` now resolves `zip` 9.1.3. `zip` was never a direct dependency; it came in through `fuel-formats` and `fuel-ir`, which `mlmf-conformance` takes behind the off-by-default `fuel-differential` feature.

### Changed
- `mlmf-conformance`: `fuel-formats` is now a crates.io dependency (`0.24.0`) instead of a git pin at commit 6609d15, which also meets the rule that cross-repo dependencies are published versions. Pinned to the 0.24 line on purpose: `fuel-formats` 0.25 deleted its own GGUF parser and reads through `mlmf-gguf`, so a differential against it would compare mlmf with itself. 0.24.0 is the newest release with the independent parser and `zip` 9. `fuel_differential` (30 corpus files) and `fuel_differential_safetensors` (9 files) pass unchanged.
- ROADMAP: S-61 marked done.

## [0.7.29] - 2026-10-29

### Changed
- `mlmf-tensor-names`: `crates/mlmf-tensor-names/src/mapping_file.rs` is declared public API for the reachability check, as `mlmf-oracle`'s `file.rs` was before the move (0.7.28). Clears 13 new advisory findings; no code change.

## [0.7.28] - 2026-10-28

### Added
- `mlmf-tensor-names`: `translate_with(direction, name, &MappingFile)` answers from the declared table first and falls back to a mapping file only for a name the table lacks. A file entry that disagrees with a table row is a `LookupError::Conflict`, a file for the other direction is `WrongDirection`, and nothing loads a file implicitly. Names match byte-exactly (ROADMAP S-60). ROADMAP S-21 (last piece).

### Changed
- The mapping-file type (`MappingFile`, `Entry`, `Evidence`, `EvidenceKind`, `FileError`) now lives in `mlmf_tensor_names::mapping_file`; `mlmf-oracle` re-exports it, so `mlmf_oracle::MappingFile` and friends still resolve. `mlmf-oracle` no longer depends on `serde_json` directly, and `mlmf-tensor-names` gains `serde_json` (the first dependency of that crate).

## [0.7.27] - 2026-10-26

### Added
- `mlmf-oracle` (ROADMAP S-21): the tensor-name mapping file (`MappingFile`, `Entry`, `Evidence`; JSON, versioned, unique sources and targets, evidence per entry with model, prompt SHA-256 and date for an oracle entry) and the `Oracle` trait with `accept`, which checks every proposal against its request and drops a source or target claimed twice rather than picking one. Names compare byte-exactly, with no normalization and no model-fail-then-ask loop (ROADMAP S-60). No I/O, never on a load path.

### Changed
- ROADMAP: S-59 marked done.

## [0.7.26] - 2026-10-26

### Changed
- Documentation only; no code changed.

## [0.7.25] - 2026-10-25

### Added
- `mlmf-awq`: `read_layer` (a located layer's qweight/qzeros/scales/bias as stored bytes), `write_layer` (checks byte lengths against the declared geometry and returns the tensors for a container writer), and `AwqConfig::to_standalone_json` / `to_quantization_config_json` (absent fields are omitted, never defaulted). Bytes are moved, never unpacked or repacked (ROADMAP S-53). ROADMAP S-05.

## [0.7.24] - 2026-10-25

### Added
- `docs/superpowers/specs/2026-10-25-mlmf-oracle-design.md`: design for `mlmf-oracle` (ROADMAP S-21), the offline mapping-file emitter. Docs only; no code.

## [0.7.23] - 2026-10-25

### Changed
- Documentation only; no code changed.

## [0.7.22] - 2026-10-25

### Added
- `mlmf-tensor-names` (ROADMAP S-30): `translate(Direction, name)` and `translate_all` convert tensor names between HuggingFace and GGUF spellings for the dense Llama-style layout (embedding, norms, Q/K/V/O, gate/up/down, Qwen3 Q/K norms, output head; `.weight` and `.bias`) from a declared table. A name with no entry is `None`, and `translate_all` refuses naming every missing name rather than returning a partial map. Names only: the Q/K permutation llama.cpp applies when converting Llama weights is value conversion and is not done. Not ported from the removed `name_mapping.rs`: `Architecture`/`uses_rope` (interpretation), the invented `wte`/`h.N` target naming (a consumer's convention), and detection (see `mlmf-gguf-arch`).

## [0.7.21] - 2026-10-25

### Changed
- Documentation only; no code changed.

## [0.7.20] - 2026-10-25

### Added
- `mlmf-gguf-arch` (ROADMAP S-12): `classify(&dyn MetadataSource, &[TensorDescriptor])` names a GGUF file's family (`Llama`, `Qwen2`, `Qwen3`, `Qwen3Moe`, `Phi`, `Phi3`, `Gemma`, `Gemma3`, `Glm4`, `Lfm2`, `SmolLm3`, `Gpt2`, `GptNeoX`) with a `Basis` saying whether `general.architecture` declared it or tensor names showed it. The answer is `None` when the file does not say: an unlisted, non-string or undecodable declaration is never replaced by a tensor-name guess, an absent key in a partial metadata view is not inferred from, and `blk.*` names alone (the layout of nearly every llama.cpp architecture) name no family. Only the distinctive GPT-2 and GPT-NeoX layouts are inferred, and a file showing both is `None`. Differs from fuel's `arch.rs`, which answers `Llama`/`Qwen3Moe` from `blk.*`. Mutating each guard (partial-view check, declared-value precedence, the `blk.*` arm, the both-layouts arm) turns a test red.

## [0.7.19] - 2026-10-25

### Changed
- Documentation only; no code changed.

## [0.7.18] - 2026-10-25

### Added
- Documentation only; no code changed.

## [0.7.17] - 2026-10-25

### Added
- `mlmf-onnx` reads (ROADMAP S-58): `parse_model` reads an ONNX `ModelProto` and reports `ir_version`, producer strings, `model_version`, `doc_string`, `opset_import`s, `metadata_props`, the graph name, each initializer (`name`, `data_type`, `dims`, and its elements as a `TensorData`: `raw_data` as a byte range of the input, external-data key/values, or the typed field that holds them, which is not decoded), inputs and outputs, and each node as a byte range. A field the file does not write is `None`, an `opset_import` domain the file leaves out is `None` and not the empty string, and a dimension with neither value nor name is kept as unknown. Both packed and unpacked `dims` are read. `dtype_of_onnx` is the inverse of `onnx_data_type`. Checked against the reference `onnx` package's reading of three files: the writer's golden model, a model PyTorch's exporter wrote (from the `onnx` repository's test data), and a generated file carrying typed, external, anonymous, packed, negative-varint and above-2**32 cases; mutating the reader (dropping packed `dims`, a typed field, external data, a dimension, the varint width) turns the tests red.

## [0.7.16] - 2026-10-25

### Changed
- ROADMAP: S-54 (ONNX writer, PR #156), S-55 (`.pt2`, PR #158) and S-56 (StableHLO envelope, PR #159) marked done; new row S-57 records the cost of reading weights out of a StableHLO module (MLIR attribute decoding) and leaves it open until a consumer asks.

## [0.7.15] - 2026-10-25

### Added
- New crate `mlmf-pt2` (ROADMAP S-55): `parse_pt2` reads a `torch.export` `.pt2` archive (zip layout, `archive_format`/`archive_version`/`byteorder`, per-model weights and constants configs, the raw tensor bytes as file ranges; the exported graph is reported as an opaque byte range) and `encode_pt2` writes one from caller-supplied parts (graph JSON and sample-inputs blob opaque; archive root, `archive_version` and stream version required, never defaulted). A tensor whose torch dtype code has no `DType` is returned with `dtype: None` rather than refused. Checked against a real PyTorch 2.14.1 archive (an independent `zipfile`+`json` reader gives the expected rows) and in the other direction: the archive this crate writes loads with `torch.export.load` and runs to the same output as the original.

## [0.7.14] - 2026-10-25

### Added
- New crate `mlmf-stablehlo` (ROADMAP S-56): `parse_bytecode` reads the MLIR bytecode envelope that StableHLO portable artifacts use (magic, bytecode version, producer string such as `StableHLO_v1.18.0`, and every section's id, declared alignment and byte range) and `encode_bytecode` writes one from a version, a producer and opaque section bytes (`0xCB` padding, shortest-form varints, power-of-two alignment as the specification requires). Section contents are not decoded. Checked against a StableHLO artifact written by JAX 0.12.0.1 and a file MLIR itself wrote (an independent stdlib reader gives the same section tables; parse-then-encode reproduces both byte for byte); a file this crate writes under a different producer string parses with MLIR's own reader and prints the same module, and a damaged copy is refused by it. Reading the weights out of a module's constants would mean decoding MLIR's attribute encoding and is left as an open question.

## [0.7.12] - 2026-10-25

### Removed (breaking)
- The legacy root `mlmf` package: `src/` (26 files), `examples/`, the build script, the vendored ONNX schema, `.cargo/config.toml`, the `root-crate-tests` CI job, `documented_imports` and `model_config_literals` (guards whose only subject was the root crate), and three root documents that described only that code (`FIXES_SUMMARY.md`, `GGUF_EXPORT_SUMMARY.md`, `ONNX_SUPPORT.md`). The repository root is now a virtual workspace. The package could not be published (its `candlelight` dependency was a git dependency, which crates.io refuses and which breaks the portfolio's no-git-dependencies rule), crates.io `mlmf` stays at 0.2.0, and nothing in the portfolio depended on it. The code is at tag `v0.7.11`; `MIGRATION.md` maps each module to its replacement or says why it was removed.

### Changed
- `README.md` rewritten for the workspace; `CONTRIBUTING.md` uses `--workspace`; `ROADMAP.md` says the root was retired. Backticks were removed from citations of root source files in the root documents (the documented-paths guard rejects backticked paths that no longer exist); the text is otherwise unchanged.

## [0.7.11] - 2026-10-25

### Added
- New crate `mlmf-onnx` (ROADMAP S-54, ONNX writing): `encode_model` writes a `ModelProto` from caller-supplied initializers (`raw_data` already in its element type), `opset_import`s, producer strings, `metadata_props` and graph inputs/outputs, with graph nodes as opaque pre-encoded `NodeProto` bytes. `ir_version` and the opsets are required arguments, never defaulted; optional strings stay absent when `None`; a wrong byte length, a duplicate initializer name or a dtype with no ONNX type is refused. Byte-identical to what the reference `onnx` package serializes for the same model (golden file, regenerated by `tests/make_golden.py`, accepted by `onnx.checker`); the golden check caught a real mismatch in the first draft (`dims` is unpacked in `onnx.proto`). Choosing operators or building a graph from weights is not done here, and the old root-crate exporter that did it is not carried over.

## [0.7.10] - 2026-10-25

### Changed
- `.github/workflows/ci.yml`: the coderipper `portfolio.yml` caller is repinned to `ee9c3950c510fae136d316fed3bd9ecda343cede` (`# 0.9.24`), the commit whose workflow installs coderipper 0.9.24 (the PM's coderipper notice of 2026-10-24; the commit exists and is one ahead of the `v0.9.24` tag).
- Design spec section 10: amended. Architecture detection, tensor-name mapping and the oracle are no longer non-goals (CireSnave 2026-10-24: detecting how a file is stored is in scope; supplying a value the file does not declare is not).
- `ROADMAP.md`: S-47 to S-52 (fuel row 42 slices F1, E1, F2, E3, E2, E4) marked done.

## [0.7.9] - 2026-10-25

### Added
- New crate `mlmf-bnb` (fuel row 42 slice E4, reading only): `locate_layers` finds bitsandbytes 4-bit layers in an open container by their `quant_state.bitsandbytes__<type>` tensor; `read_layer` returns the packed weight, `absmax`, `quant_map`, `nested_absmax` and `nested_quant_map` as the file's bytes (each `None` if absent) and the parsed `quant_state` JSON; `parse_quant_state` returns every field as `Option`, with `quant_type` unjudged and unknown keys listed. No dequantization (that is the conversions project's) and no check that a blocksize divides a row. Checked against real bitsandbytes output (16 rows of a Qwen3-0.6B NF4 double-quant layer, Apache-2.0, vendored with its licence and provenance), whose pieces were also re-read from the real 576 MB checkpoint by HTTP range requests and found byte-identical.

## [0.7.8] - 2026-10-25

### Added
- New crate `mlmf-pickle` (fuel row 42 slice E2): `parse_pth` reads a `torch.save` checkpoint's zip directory (zip64 aware, stored entries) and the tensor index in `data.pkl` with a bounded pickle reader that records what the pickle would build and executes nothing. Returns each tensor's name, dtype, shape, strides, storage offset and storage entry, plus the storage's byte range in the file; a tensor whose storage class has no dtype is an error, and non-tensor entries are listed rather than dropped. Objects live in an arena (a memo `GET` is an index, not a clone), every length is bounded by the remaining bytes, and `REDUCE`/`NEWOBJ` are gated by `ALLOWED_REDUCE_TARGETS`, whose exact content a test pins (spec AD-3). A rewrite, not a port, of Fuel's reader (itself derived from candle's `pickle.rs`); it does not carry over that reader's `DICT`-as-empty-dict or clone-on-GET. Checked against a real 3.5 MB checkpoint: all 152 tensors match Fuel's `read_pth_tensor_info` and an independent Python reader, storage byte sums included.

## [0.7.7] - 2026-10-25

### Added
- `mlmf-gguf`: `read_tokenizer_data`, `GgufTokenizerData`, `TokenizerDataError` read the `tokenizer.ggml.*` keys as plain data (fuel row 42 slice E3). Every field is `Option`: an absent key is `None`, with no defaulted `pre`, `add_bos_token` or `add_eos_token` and no case folding of the model name; merges stay unsplit strings; a wrong-typed key, an out-of-range id or a non-UTF-8 token is an error, never `None`. `index_complete` travels with the data. Checked against an independent Python reader over the 30 v2/v3 files of the GGUF corpus (`tests/corpus-tokenizer.tsv`).

## [0.7.6] - 2026-10-25

### Added
- `mlmf-gguf`: `encode_gguf`, `encode_gguf_head`, `GgufTensorToWrite`, `GgufVersion`, `GgufEncodeError`, `GgufHead` (fuel row 42 slice F2). Pure, no I/O. Tensors arrive already encoded in their ggml type and are laid down untouched, dims as stored (innermost first, what this crate's readers report), each tensor padded to the alignment (`general.alignment`, else the spec's 32). Refuses a missing `general.architecture` (and `general.quantization_version` when any tensor is quantized) rather than writing a guess, an empty or mixed array, duplicate keys or tensor names, and a byte length that is not what the type and dims require. For the same inputs the v2 output is byte-identical to a port of fuel's `write_gguf`, checked in `mlmf-conformance`.

### Removed
- The `write_check_has_no_consumer` test in `mlmf-core` (deleted; its path is not cited here because the documented-paths guard rejects a deleted file), the deferral detector for `WriteCheck`, and the "Nothing consumes this yet" section of `write_check.rs`: `encode_gguf` now consumes `WriteCheck`, which is the event the detector's header says to delete both on. The module doc now says who consumes it.

## [0.7.5] - 2026-10-25

### Added
- `mlmf-gguf`: `parse_raw_imatrix`, `RawImatrix`, `RawImatrixEntry`, `RawImatrixError` read `llama-imatrix`'s raw positional layout (fuel row 42 slice E1). Pure, no I/O; every length is bounded against the remaining bytes before allocation. Values come back as stored: unlike fuel's reader this does not divide by `ncall`; `ncall`, the trailer's `last_call` and the dataset name are returned beside them. Checked against a real 1.3 MB file (`bartowski/Llama-3.2-1B-Instruct-GGUF`) with facts measured by an independent reader; the test announces `SKIPPED` when the file is absent.

## [0.7.4] - 2026-10-25

### Added
- `mlmf-safetensors`: `encode_safetensors`, `encode_header`, `TensorToWrite`, `EncodeError`, `name_of`. Lays tensors already encoded in their file dtype into a safetensors image (fuel row 42 slice F1, CireSnave 2026-10-25). Pure, no I/O: the caller writes the bytes. Tensors are ordered widest dtype first then by name so each starts aligned; length, duplicate-name, `__metadata__` and overflow errors refuse rather than write. Checked in `mlmf-conformance` against the upstream `safetensors` crate in both directions.

## [0.7.3] - 2026-10-25

### Changed
- `ROADMAP.md`: rows S-54..S-56 (ONNX writing, `.pt2`, StableHLO) from CireSnave's board 282 ruling. Docs only.

## [0.7.1] - 2026-10-25

### Changed
- `ROADMAP.md`: rows S-47..S-53 record CireSnave's ruling on fuel row 42 (slices E and F come to MLMF as file I/O; slice C and the i-quant decoders go to ml-convertant). Docs only.

## [0.7.0] - 2026-10-24

### Removed (breaking)
CireSnave, 2026-10-24: MLMF's code must add to its ability to read or write model files,
without interpreting or guessing about them. The rule is now in `CLAUDE.md`. Removed because
it does not:
- Multi-modal support: `multimodal`, `multimodal_loader`, `multimodal_processor` (cross-modal
  attention, fusion, `MultiModalModel::infer`), their exports and examples. Fixes #143.
- Distributed loading: `distributed`, `distributed_core`, `distributed_loader`, including
  `ShardingStrategy` and its `ModalitySpecific` variant, and the distributed examples.
- Post-training quantization: `quantization` (`QuantizationEngine`, calibration datasets,
  activation statistics) and its examples. The metadata types that DESCRIBE a file's
  quantization (`ModelQuantizationInfo`, `CalibrationMethod`) stay.
- Model caching: `cache`, `cached_loader` (`ModelCache`, `CachedModelLoader`).
- Model cards: `model_card` (`ModelCardGenerator` and its types), and its example.
- The Feature 6 and Feature 8 summary docs.

The removed code is at `ciresnave/mlmf` commit `bfc84ac`, for any project that wants it.
`impl Display for Architecture`, which lived in `model_card`, moved to `name_mapping`.

### Changed
- All inter-crate `version` requirements are 0.7.0.
- `ROADMAP.md`: the integrate-or-retire section is replaced by CireSnave's ruling that AWQ
  loading and saving stay in MLMF, with an inventory of what exists.

## [0.6.22] - 2026-10-24

### Documentation
- `ROADMAP.md`: spec-to-roadmap audit. 46 rows for work the specs, plans and summary docs
  describe and the roadmap did not list (25 need a CireSnave call), 13 rows for docs that
  contradict the code, and a list of items verified done. Docs only; nothing started.

## [0.6.21] - 2026-10-24

### Changed
- `ONNXLoader::infer_model_config` (private) drops its never-read `name_mapper`
  parameter. The `modality` parameters of `load_distributed_modality` and
  `load_single_modality`, `deploy_shard_to_node`'s `model_path` and `select_node`'s
  `request` are underscore-prefixed as planned call sites. No behaviour change.
  Resolves 5 of the remaining 6 `unused-parameters` findings; the sixth,
  `process_modality`'s `model`, is a live no-op filed as an issue.

## [0.6.20] - 2026-10-24

### Fixed
- `save_as_onnx` ignored its `export_options`: it built fresh writer options and never read
  the argument. `opset_version` and `custom_metadata` now reach the writer;
  `optimize_graph` and `preserve_metadata`, which the writer cannot honour, are refused
  with an error instead of accepted and dropped. Behaviour change: `convert` to ONNX with
  `preserve_metadata: true` now returns that error (the ONNX writer itself still refuses
  to write a graph, so no export that succeeded before fails now).

## [0.6.19] - 2026-10-24

### Fixed
- `save_as_gguf` wrote the model's tensors as an empty map, ignoring its `model`,
  and returned `Ok` with a tensor-less file. It now writes `model.raw_tensors`, and
  refuses with an error when there are none. Behaviour change: a call that used to
  return `Ok` on an empty model now returns `Err`.

## [0.6.18] - 2026-10-24

### Changed
- `distributed_loader.rs` (removed in 0.7.0): the nine parameters of the private `todo!()` stubs
  (`deploy_model`, `scale_cluster`, `NodeManager::new`, `ShardManager::new` and
  `migrate_shard`, `LoadBalancer::new`, `HealthMonitor::new`) are underscore-prefixed.
  Resolves 9 of the root crate's 17 `unused-parameters` findings; no behaviour change,
  not breaking. The other 8 are triaged in `ROADMAP.md`.

## [0.6.17] - 2026-10-24

### Added
- `crates/mlmf-exl2`, `mlmf-core`, `mlmf-gguf` and `mlmf-safetensors` each gain a
  `.coderipper.toml` declaring the file holding their flagged `reachability`
  items as published API (9 findings, verified clean with CodeRipper 0.9.14).
  `ROADMAP.md` now records the root crate's 17 `unused-parameters` and 1
  `unused-return-values` findings. Config and docs only; not breaking.

## [0.6.16] - 2026-10-24

### Fixed
- `.coderipper.toml`: the `mlmf-awq`, `mlmf-gptq` and `mlmf-hf-tokenizer` public-API
  declarations now live in each crate's own `.coderipper.toml`, which is the file a
  per-member check reads; 0.6.14's root-file entries had no effect. Repinned the
  `portfolio.yml` caller to d14a22b (CodeRipper 0.9.14). Config and CI only; not breaking.

## [0.6.15] - 2026-10-23

### Added
- `ROADMAP.md`: recorded that `mlmf-awq`, `mlmf-gptq` and `mlmf-hf-tokenizer`
  are each independently published to crates.io with real downloads but
  have no in-repo consumer (root `mlmf`'s `awq` feature is a stub; its
  `tokenizers` feature wraps the external crate). Facts and two options
  (integrate vs. retire) only, no decision — flagged to CireSnave's board
  per the PM. Documentation only; not breaking.

## [0.6.14] - 2026-10-23

### Added
- `.coderipper.toml`: declared `mlmf-awq`, `mlmf-gptq` and `mlmf-hf-tokenizer`'s
  public API under `[reachability] public_api` (7 files, 64 of the 73
  `reachability` findings from the per-member portfolio sweep). All three
  crates are independently published to crates.io; their entry points
  (`parse_standalone`/`parse_from_model_config`/`locate_layers`/`parse`) are
  exercised only by each crate's own unit tests and have no in-repo
  consumer yet (root `mlmf`'s `awq` feature is still a stub; its
  `tokenizers` feature wraps the external crate, not `mlmf-hf-tokenizer`).
  Configuration only; no code change, not breaking.

## [0.6.13] - 2026-10-23

### Fixed
- `ROADMAP.md`: a peer notice had reported 17 `unused-parameters` findings;
  recounting raw finding lines directly from the sweep job log on
  `origin/main` found 0 for both `unused-parameters` and
  `unused-return-values`. The PM traced the "17" to an earlier,
  different-method baseline (root-package-only, pre-workspace-split) and
  confirmed 0/0 for the current per-member sweep; removed as a backlog item.
  `reachability`'s count (73) was re-verified and is unchanged.

## [0.6.12] - 2026-10-23

### Added
- `ROADMAP.md`: a file-length row per Codacy finding on PR #132 (15
  files, biggest non-comment-LOC first, none started) — pulled from
  the check run's own annotations rather than a peer notice that had
  undercounted at 8.

## [0.6.11] - 2026-10-23

### Fixed
- `lint-suppression` baseline rows (ROADMAP.md): 12 of 14 `#[allow(...)]`
  attributes across src and tests now carry a `reason = "..."`; the other
  2 (src/validation.rs's `unreachable_patterns` allows) had the
  attribute removed outright after `cargo check` confirmed, with the
  attribute removed, that neither produces a warning — the suppression
  was unneeded, not just unexplained.
- `licence` baseline row (ROADMAP.md), partial: every git-tracked `.rs`
  file (165) now carries `// SPDX-License-Identifier: MIT OR Apache-2.0`
  as its first line. `LICENSE-MIT`'s copyright-holder wording is
  unchanged, pending board 263.

## [0.6.10] - 2026-10-23

### Added
- `ROADMAP.md`: one row per failing rule from the first portfolio-wide
  CodeRipper sweep (PR #130) on `origin/main`, plus a note on the sweep's
  own `protoc`-related infrastructure defect (reported to the PM; fix
  belongs in `ciresnave/coderipper`, not here).

## [0.6.9] - 2026-10-23

### Added
- `.github/workflows/ci.yml`: an advisory-only, non-blocking `portfolio` job
  that runs CodeRipper's shared portfolio check (CireSnave, 2026-10-23:
  "Roll out advisory-only, non-blocking CodeRipper checks everywhere.").
  Not a required status check, and does not silence any existing rule.

## [0.6.8] - 2026-10-23

### Fixed
- `.github/workflows/ci.yml`'s `cargo metadata --locked` step moved to run
  first in `core-gates`, before any unlocked cargo invocation. It used to
  run fourth (after `cargo fmt`, two `cargo test -p mlmf-core` steps, and
  `scripts/check-deps.sh`), all of which resolve without `--locked` and so
  were free to silently rewrite the in-runner `Cargo.lock` before the
  dedicated check ever saw it — which is exactly how 0.6.7's own
  manifest/lockfile drift (fixed in #128) shipped on `main` with every
  `core-gates` leg green. Measured directly: restoring the committed
  drifted pair and running `cargo metadata --locked` first fails (exit
  101) as expected; running an unlocked `cargo test -p mlmf-core` first
  silently flips all 14 lockfile version lines to match the manifest, and
  the same `--locked` check then passes.
- Added a final `git diff --exit-code Cargo.lock` step at the end of
  `core-gates`, after every other cargo invocation in that job, as
  defense in depth: the moved check stops an existing drift from being
  masked, but nothing before stopped a later unlocked step in the same
  run from introducing a new one after the check passed.

## [0.6.7] - 2026-10-23

### Fixed
- `Cargo.lock` had drifted from `Cargo.toml`: every `mlmf-*` crate's
  recorded lock version still read `0.6.5` after the workspace version was
  bumped to `0.6.6`. `cargo update -p mlmf` resyncs it to this release's
  version.

## [0.6.6] - 2026-10-21

### Added
- `NOTICE` at the workspace root (also shipped inside `mlmf-ggml` and
  `mlmf-gguf`'s packages) crediting `ggml-org/llama.cpp` and `ggml-org/ggml`
  (MIT) for the type-geometry and required-key/version-support tables those
  two crates measure from and quote, with the upstream licence text copied
  from their LICENSE files and a README Acknowledgements section pointing
  to it.
- `crates/mlmf-ggml/src/types.rs` and `crates/mlmf-gguf/src/header.rs` now pin
  the exact upstream commit (`9d57ce456c94d241dde672b2db9cf18879766568`) their
  comments cite, instead of a file:line reference alone; `header.rs` also
  now names which parts of its header checks correspond to the GGUF spec's
  `## Version History` and which (the byte-swap heuristic) have no spec
  section at all. Not breaking: doc comments only, no behaviour change.

## [0.6.5] - 2026-10-21

### Security
- `rustls-webpki` 0.103.15 -> 0.103.16 (RUSTSEC-2026-0382: certificate
  verification may accept distrusted intermediates).
- `webpki-roots` 1.0.9 -> 1.0.10 (RUSTSEC-2026-0381: bundled roots trusted
  distrusted emSign intermediates).
- `rustls` 0.23.45 -> 0.23.46 (RUSTSEC-2026-0346, -0347, -0348, -0349).
  Dependency-only; no code change, not breaking.

## [0.6.4] - 2026-10-19

### Added
- `.coderipper.toml` declares the published API under `[reachability] public_api` (21 files). Configuration only; no code change, not breaking.

## [0.6.3] - 2026-10-18

### Added
- `GLOSSARY.md`: 53 terms the crates and docs use, each with a source pointer; linked from the README. Documentation only; not breaking.

## [0.6.2] - 2026-10-16

### Security
- CI hardening (Q14): GitHub Actions in `.github/workflows/ci.yml` are pinned to
  full commit SHAs, the workflow declares least-privilege `permissions: contents: read`,
  and `.github/CODEOWNERS` names a default owner. No code change; not breaking.

## [0.6.1] - 2026-10-08

### Fixed
- `TensorNameMapper` now recognizes qwen3's QK-Norm components -- GGUF
  `attn_q_norm.weight`/`attn_k_norm.weight` and HF/SafeTensors
  `self_attn.q_norm.*`/`self_attn.k_norm.*` (#96). Previously these hit the
  unrecognized-component refusal added in #97/#98; they are now ordinary
  recognized renames, consistent with the existing `q_proj`/`k_proj`/`v_proj`
  entries. Not a breaking change -- purely additive recognition.

## [0.6.0] - 2026-10-08

### Changed
- **Breaking:** `HFConfig`'s `vocab_size`, `hidden_size`, `num_attention_heads`
  and `num_hidden_layers` are now `Option<usize>` instead of `usize` (#118).
  An absent `vocab_size` previously decoded to `0`, indistinguishable from a
  file that declared `vocab_size: 0`; the other three were non-`Option`, so
  one absent key failed deserialization of the whole `config.json`.
  `HFConfig::to_model_config` now reports a missing field by name, and
  distinguishes "not declared" from "declared 0" with different error
  messages.

## [0.2.1] - 2024-11-12

### Added
- Added CHANGELOG.md to track version changes
- Added CONTRIBUTING.md with development guidelines
- Added comprehensive documentation for quantization API

### Fixed
- Updated README examples to use candlelight imports
- Fixed version specification in README examples
- Suppressed missing documentation warnings for cleaner builds

## [0.2.0] - 2024-11-12

### Added
- **Quantization API**: Complete post-training quantization (PTQ) support
  - Multiple quantization types: Int8, Int4, Mixed, Dynamic, Static
  - Calibration methods: minmax, percentile, entropy, KL divergence
  - Advanced features: block-wise quantization, symmetric quantization
  - Progress reporting and comprehensive configuration options
  - `advanced_quantization.rs` example (removed in 0.7.0) demonstrating the API
- **Candlelight Integration**: Migrated from direct candle dependencies to unified candlelight wrapper
  - Simplified dependency management
  - Consistent API across all Candle ecosystem crates
  - Better version compatibility

### Changed
- **BREAKING**: All `candle_core` imports must be changed to `candlelight`
- **BREAKING**: `LoadOptions` now includes `preserve_quantization` field
- **BREAKING**: `ModelConfig` now requires `raw_config` field
- Updated all examples to use candlelight imports
- Fixed all compilation errors after candlelight migration

### Fixed
- Resolved 51 compilation errors in quantization module
- Fixed doctest compilation issues across multiple files
- Corrected tensor name mapping for quantized models
- Fixed device validation and dtype checking

### Documentation
- Added comprehensive quantization API documentation
- Updated README with candlelight usage examples
- Fixed all doctest examples to use new API

## [0.1.0] - 2024-11-01

### Added
- Initial release of MLMF (Machine Learning Model Files)
- Support for multiple model formats: SafeTensors, GGUF, ONNX, PyTorch, AWQ
- Architecture detection for LLaMA, GPT-2, GPT-NeoX model families
- Dynamic tensor name mapping between formats
- Memory-efficient loading with memory mapping support
- Progress reporting system
- Comprehensive error handling and validation
- Model conversion capabilities
- Multi-modal support framework
