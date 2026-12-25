// SPDX-License-Identifier: MIT OR Apache-2.0
//! AD-1: a differential against a GGUF reader MLMF did not write.
//!
//! Spec §9 §7 AD-1: *"Before Fuel switches its dependency, a differential
//! harness parses a real corpus with both the origin implementation and the
//! ported one and asserts byte-identical tensor descriptors and byte-identical
//! tensor bytes."* `tests/cross_backend.rs` compares `mlmf-gguf` against
//! `mlmf-safetensors`; two MLMF backends agreeing with each other proves
//! nothing about agreement with a reader written by someone else. This file is
//! the missing half.
//!
//! # The reference reader is `ggus`, not Fuel (S-61, 2026-12-24)
//!
//! This file used to compare against `fuel-formats` 0.24.0, the parser
//! `mlmf-gguf` was ported from. `fuel-formats` 0.25 deleted that parser (its
//! `gguf.rs` now says the one reader is `fuel_loaders::quantized::gguf_file::Content::open`,
//! over `mlmf-gguf`), so against any newer `fuel-formats` this test would
//! compare `mlmf-gguf` with itself, and agreement from a shared implementation
//! is indistinguishable from agreement between independent ones. CireSnave,
//! 2026-12-24 (relayed by pm-assist): *"latest always"*. So the dependency
//! moved and the test moved with it: the reference is now the `ggus` crate
//! (crates.io, MIT, no code shared with this workspace), and `fuel-formats`
//! stays only for `tests/fuel_differential_safetensors.rs`, whose reference is
//! upstream `safetensors`, which `fuel-formats` re-exports.
//!
//! **Never run by a bare `cargo build`/`cargo test`.** `ggus` and
//! `fuel-formats` are `optional = true` behind the `fuel-differential` feature
//! (off by default). Run explicitly:
//!
//! ```text
//! cargo test -p mlmf-conformance --features fuel-differential
//! ```
//!
//! # What the comparison asserts
//!
//! Per file both readers accept: the same metadata KEY set, the same tensor
//! set, and per tensor the same ggml type code, the same dimensions in declared
//! order, and the same absolute byte range, where `ggus`'s range is its own
//! offset plus ITS OWN `nbytes` geometry (an independent block-size table, not
//! `mlmf-ggml`'s). Then `mlmf-gguf`'s `tensor_bytes` is compared with the file
//! sliced by `ggus`'s range.
//!
//! What the 2026-12-24 port changed, compared with the `fuel-formats` version:
//!
//! - **Shape order.** `ggus` does not reverse dimensions, so the two sides
//!   agree on declared order directly. (`fuel-formats` reversed them, which was
//!   the first finding of the old version; that finding belonged to Fuel's
//!   parser and went with it.)
//! - **ggml code coverage.** `ggus` knows codes 0..=33 (including the IQ
//!   family), so the corpus files that `fuel-formats` refused (IQ4_NL, IQ3_S,
//!   IQ4_XS) are now compared instead of being counted as a known divergence.
//! - **Byte geometry** is now independent on both sides, where the old version
//!   recomputed Fuel's end offset from `mlmf-ggml`'s own table.
//!
//! # What this file does NOT check
//!
//! - **Metadata VALUES.** Key sets only; `ggus` exposes raw value bytes and a
//!   type tag, and MLMF has its own value enum, with no shared type to
//!   compare through.
//! - **Report entries.** `parse_tensors`'s `Report` is not read; a file with a
//!   non-empty report and a shorter tensor list is still caught by the set
//!   comparison.
//! - **Files where `ggus`'s block sizes differ from ggml's.** Measured 2026-12-25 on
//!   `quants/SmolLM2-135M-Instruct-IQ3_XS.gguf` (88,202,080 bytes): `mlmf-gguf`
//!   reads all 272 tensors with an empty report and the last tensor ends
//!   exactly at the end of the file, while `ggus` 0.5.1 computes a tensor
//!   table that runs 101,376 bytes past the end and panics in `GGuf::new`.
//!   `ggus`'s `GGmlType::size()` returns 34 bytes per 32-element block for
//!   `IQ4NL` and 264 per 256 for `IQ4XS`; ggml's `block_iq4_nl` is
//!   `sizeof(ggml_half) + QK4_NL/2` = 18 bytes and `block_iq4_xs` is 136, so
//!   the difference is in `ggus`'s table, not in `mlmf-ggml`'s. Such files are
//!   tallied as refused by `ggus` and are not compared. That is a real loss of
//!   coverage on the IQ4 types (the CI files use none of them).
//! - **Files `ggus` cannot read otherwise.** It reads GGUF version 3 in native byte
//!   order only, and indexes the code byte as a Rust enum without validating
//!   it, so a file with an undefined ggml code is outside what it can be
//!   trusted on. Such a file is tallied as `other refused` (version) and is not
//!   evidence either way. `mlmf-gguf` reads v2 and v3.
//! - **`mlmf-safetensors`.** See `fuel_differential_safetensors.rs`.
//!
//! # Running in CI, and why these two files rather than the 28-file corpus
//!
//! The 28-file corpus is 1.13 GiB. CI fetches
//! `tinyllamas/stories15M-q4_0.gguf` + `stories15M-q8_0.gguf` (~43.6 MiB
//! total, pinned by revision SHA): 57 real tensors each, real names
//! (`token_embd.weight`, `blk.N.attn_*`, ...), byte ranges spanning the whole
//! ~18-26 MB file, and codes (`Q4_0`, `Q8_0`, `F32`) both readers know.
//!
//! ⚠️ **Licence: `ggml-org/models-moved` has no `license:` tag, no `LICENSE`
//! file, and no `general.license` in the GGUF metadata itself.** Its own
//! README says *"Various models to be used in llama.cpp CI workflow. Do not
//! use it in production"*, a fitness disclaimer, not a redistribution grant.
//! Same shape as the two unlicensed safetensors fixtures in `#86`, and the
//! same ruling applies: **fetched at CI time, never vendored.**
//!
//! ⚠️ **This source has already been renamed once** (`ggml-org/models` →
//! `ggml-org/models-moved`); the revision-SHA pin protects CONTENT, not the
//! repo's continued existence at that name. **If the download step ever
//! 404s, that is a fetch failure, not a differential failure.** See
//! `.github/workflows/ci.yml`'s comment on the download step.
//!
//! **A licence-free alternative worth naming:** a self-authored synthetic GGUF
//! fixture of a few KB would need no upstream. Its weakness is real: a fixture
//! this crate writes encodes THIS crate's own reading of the format.
#![cfg(feature = "fuel-differential")]

use mlmf_core::{MetadataSource, TensorContainer};
use mlmf_ggml::GgmlType;
use mlmf_gguf::GgufMetadata;

use mlmf_test_support as armed;

const DEFAULT_CORPUS_ROOT: &str = "C:/Models/gguf-corpus";

fn corpus_root() -> String {
    std::env::var("MLMF_GGUF_CORPUS").unwrap_or_else(|_| DEFAULT_CORPUS_ROOT.to_string())
}

fn corpus_required() -> bool {
    armed::armed("MLMF_CORPUS_REQUIRED")
}

/// The same 28-file list `mlmf-gguf`'s own corpus test measures, reused
/// rather than re-walking the directory (CLAUDE.md §5b: enumerate from an
/// index, not the disk) so this file and that one can never silently drift
/// to describing different corpora -- plus the two CI-fetched agreement-guard
/// files (see [`CI_REQUIRED_FILES`]), which are not part of that independently-
/// measured fixture and never will be: they carry no pre-measured expectation
/// to compare against, only a live differential.
fn corpus_files() -> Vec<String> {
    let mut files: Vec<String> = mlmf_test_support::GGUF_CORPUS_METADATA_TSV
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("file\t") && !l.trim().is_empty())
        .map(|l| {
            l.split('\t')
                .next()
                .expect("at least one column")
                .to_string()
        })
        .collect();
    files.extend(CI_REQUIRED_FILES.iter().map(|f| f.to_string()));
    files
}

/// The two small files CI actually fetches — see this file's own module doc,
/// "Running in CI" section, for why these two and not the 28-file corpus.
/// Everything else `corpus_files()` returns is local-only: allowed to be
/// absent without breaking completeness (see [`is_local_only`]), but walked
/// and asserted like any other row when it IS present, so a full local run
/// still gets the full 30-file result.
const CI_REQUIRED_FILES: &[&str] = &[
    "tinyllamas/stories15M-q4_0.gguf",
    "tinyllamas/stories15M-q8_0.gguf",
];

/// Whether `file` is allowed to be absent without breaking corpus
/// completeness — everything except [`CI_REQUIRED_FILES`].
fn is_local_only(file: &str) -> bool {
    !CI_REQUIRED_FILES.contains(&file)
}

/// One tensor's facts, on a common footing: an absolute, rebased byte range
/// (CD-4 on MLMF's side; ggus's data start plus its offset on the other) and
/// dims in **declared** order, which neither reader reorders.
struct Facts {
    name: String,
    code: u32,
    dims_declared: Vec<usize>,
    byte_start: u64,
    byte_end: u64,
}

fn mlmf_facts(bytes: &[u8], origin: &str) -> Result<Vec<Facts>, String> {
    let (meta, _report) = GgufMetadata::parse(bytes, origin).map_err(|e| e.to_string())?;
    let (tensors, _report) =
        mlmf_gguf::parse_tensors(bytes, &meta, origin).map_err(|e| e.to_string())?;
    Ok(tensors
        .tensors()
        .iter()
        .map(|d| {
            // The raw code round-trips through mlmf_ggml::GgmlType so this
            // struct carries the same numeric space ggus does — see
            // GgmlType's `code()` accessor, mirrored from `Encoding`.
            let code = match d.encoding {
                mlmf_core::Encoding::Blocked(spec) => spec.code,
                mlmf_core::Encoding::Dense(dt) => {
                    // Dense codes (F32/F16/BF16) are ggml codes too; recover
                    // the raw one via the same table used everywhere else in
                    // this workspace so there is exactly one source of truth
                    // for the numeric mapping.
                    GgmlType::ALL
                        .iter()
                        .find(|t| t.encoding() == mlmf_core::Encoding::Dense(dt))
                        .map(|t| t.code())
                        .unwrap_or(u32::MAX)
                }
            };
            Facts {
                name: d.name.clone(),
                code,
                dims_declared: d.shape.dims().to_vec(),
                byte_start: d.bytes.start,
                byte_end: d.bytes.end,
            }
        })
        .collect())
}

fn ggus_facts(bytes: &[u8]) -> Result<Vec<Facts>, String> {
    // ggus slices the data region by its own computed end (`file.rs` in
    // 0.5.1) and panics when a file declares tensors past its own end, so a
    // panic is caught and reported as a refusal that names the cause.
    let parsed = std::panic::catch_unwind(|| ggus::GGuf::new(bytes).map_err(|e| e.to_string()))
        .map_err(|_| {
            "ggus panicked while parsing (its own tensor table runs past the end of the file)"
                .to_string()
        })?;
    let gguf = parsed?;
    // `gguf.data` is a sub-slice of `bytes` (ggus's own reading of where the
    // tensor data begins, after its own alignment arithmetic); recover the
    // absolute offset from the two pointers rather than from mlmf's table.
    let data_start = (gguf.data.as_ptr() as usize)
        .checked_sub(bytes.as_ptr() as usize)
        .filter(|&d| d <= bytes.len())
        .ok_or_else(|| "ggus data slice does not lie inside the file".to_string())?
        as u64;
    let mut out = Vec::with_capacity(gguf.tensors.len());
    for (name, meta) in &gguf.tensors {
        let info = meta.to_info();
        let start = data_start + info.offset() as u64;
        out.push(Facts {
            name: (*name).to_string(),
            code: info.ty() as u32,
            dims_declared: info.shape().iter().map(|&d| d as usize).collect(),
            byte_start: start,
            byte_end: start + info.nbytes() as u64,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

fn mlmf_facts_sorted(bytes: &[u8], origin: &str) -> Result<Vec<Facts>, String> {
    let mut v = mlmf_facts(bytes, origin)?;
    v.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(v)
}

/// Names present in `a` but not `b`, by tensor name.
fn only_in<'a>(a: &'a [Facts], b: &[Facts]) -> Vec<&'a str> {
    a.iter()
        .filter(|f| !b.iter().any(|g| g.name == f.name))
        .map(|f| f.name.as_str())
        .collect()
}

/// Same key SET, named on both sides of a mismatch. Values are not compared
/// — see the module doc's "does NOT check" section.
fn metadata_key_sets_agree(meta: &GgufMetadata, other: &ggus::GGuf<'_>, file: &str) {
    let mlmf_keys: std::collections::BTreeSet<&str> = meta.keys().into_iter().collect();
    let other_keys: std::collections::BTreeSet<&str> = other.meta_kvs.keys().copied().collect();
    let missing_from_other: Vec<&str> = mlmf_keys.difference(&other_keys).copied().collect();
    let missing_from_mlmf: Vec<&str> = other_keys.difference(&mlmf_keys).copied().collect();
    assert_eq!(
        missing_from_other,
        Vec::<&str>::new(),
        "{file}: metadata keys mlmf has that ggus does not"
    );
    assert_eq!(
        missing_from_mlmf,
        Vec::<&str>::new(),
        "{file}: metadata keys ggus has that mlmf does not"
    );
}

/// The corpus root, if this machine has one, or `None` after printing a
/// loud, named skip notice. Shared by every corpus-backed test in this file
/// so each one's OWN name is what tells a reader which assertion a skip
/// took the place of, rather than one 100-line function burying both "is
/// the harness even reachable" and "do the descriptors agree" behind a
/// single early return.
fn corpus_or_skip(test_name: &str) -> Option<std::path::PathBuf> {
    let root_s = corpus_root();
    let root = std::path::PathBuf::from(&root_s);
    // Complete means "every file that isn't allowed to be local-only is
    // present" -- not "every file is present" and not merely "the directory
    // exists". A CI run with the 28-file corpus entirely absent and only the
    // two CI_REQUIRED_FILES fetched is COMPLETE by this definition.
    let complete = root.is_dir()
        && corpus_files()
            .iter()
            .all(|f| root.join(f).is_file() || is_local_only(f));
    if complete {
        return Some(root);
    }
    assert!(
        !corpus_required(),
        "MLMF_CORPUS_REQUIRED is set and the GGUF corpus under {root_s} is incomplete (a non-local-only file is missing). Refusing to pass by skipping."
    );
    use std::io::Write as _;
    let _ = writeln!(
        std::io::stderr(),
        "{}: SKIPPED ({test_name}): GGUF corpus incomplete under {root_s}. AD-1 did NOT run here. Point MLMF_GGUF_CORPUS at one, or set MLMF_CORPUS_REQUIRED=1 to make this a failure.",
        mlmf_core::NOTICE_TOKEN
    );
    None
}

/// The harness is reachable at all: the corpus resolves (or loudly skips,
/// as its own named outcome) and the fixture it will walk is the corpus
/// that was measured. Asserts nothing about parser agreement — that is
/// [`descriptors_agree_over_the_corpus`]'s job, not this one's.
#[test]
fn the_corpus_is_present_and_the_harness_resolves_it() {
    let Some(_root) = corpus_or_skip("the_corpus_is_present_and_the_harness_resolves_it") else {
        return;
    };
    assert_eq!(
        corpus_files().len(),
        30,
        "corpus-metadata.tsv's file list, plus the two CI_REQUIRED_FILES, changed size"
    );
}

/// Tally of per-file outcomes, kept apart from the assertions that produce
/// them so `descriptors_agree_over_the_corpus` reads as a loop over a
/// small, named result rather than a loop carrying four counters by hand.
#[derive(Default)]
struct Tally {
    both_ok: usize,
    other_refused_unsupported: usize,
    both_refused: usize,
    payload_tensors: usize,
    payload_bytes: u64,
}

impl Tally {
    fn record(&mut self, outcome: Outcome) {
        match outcome {
            Outcome::BothAgreed(n, nbytes) => {
                self.both_ok += 1;
                self.payload_tensors += n;
                self.payload_bytes += nbytes;
            }
            Outcome::OtherRefusedUnsupported => self.other_refused_unsupported += 1,
            Outcome::BothRefused => self.both_refused += 1,
        }
    }
}

/// What happened on one file. `mlmf` refusing a file `ggus` reads is not a
/// variant here: [`assess_file`] panics on that arm directly, because it is
/// a regression, not an outcome to tally alongside the expected ones.
enum Outcome {
    BothAgreed(usize, u64),
    OtherRefusedUnsupported,
    BothRefused,
}

/// Every assertion AD-1 makes about one file, given both sides' parse
/// results. Panics (naming the file and, where applicable, the tensor) on
/// any disagreement that is not the one documented, expected refusal.
fn assess_file(
    file: &str,
    bytes: &[u8],
    mlmf: &Result<Vec<Facts>, String>,
    other: &Result<Vec<Facts>, String>,
) -> Outcome {
    match (mlmf, other) {
        (Ok(m), Ok(f)) => {
            let (n, nbytes) = assert_descriptors_agree(file, bytes, m, f);
            Outcome::BothAgreed(n, nbytes)
        }
        (Ok(_), Err(other_err)) => {
            // The two documented limits: ggus reads GGUF v3 in native byte
            // order only, and its block sizes for IQ4_NL and IQ4_XS disagree
            // with ggml's (see the module doc), which makes its own tensor
            // table overrun the file. Assert the refusal is one of those, not
            // just that it happened, so a DIFFERENT refusal reason does not
            // hide behind this arm.
            assert!(
                other_err.contains("version not support")
                    || other_err.contains("ggus panicked while parsing"),
                "{file}: ggus refused for an UNEXPECTED reason (expected an unsupported version or its own tensor table overrunning the file): {other_err}"
            );
            Outcome::OtherRefusedUnsupported
        }
        (Err(_), Err(_)) => Outcome::BothRefused,
        (Err(mlmf_err), Ok(_)) => panic!(
            "{file}: mlmf refused a file ggus reads cleanly -- \
             that is a REGRESSION in the port, not an expected divergence: {mlmf_err}"
        ),
    }
}

/// Metadata key sets and every tensor's code/shape/byte-range, for one file
/// both sides parsed successfully.
fn assert_descriptors_agree(file: &str, bytes: &[u8], m: &[Facts], f: &[Facts]) -> (usize, u64) {
    // Metadata key sets. Re-parsed here rather than threaded out of
    // mlmf_facts/ggus_facts, both of which discard their metadata object
    // once the tensor directory is built -- cheap to redo since
    // GgufMetadata indexes without decoding (crates/mlmf-gguf/src/lib.rs's
    // own doc) and both `Ok` results already prove this file parses.
    let (meta, _) = GgufMetadata::parse(bytes, file).expect("proven Ok by the caller");
    let other = ggus::GGuf::new(bytes).expect("proven Ok by the caller");
    metadata_key_sets_agree(&meta, &other, file);

    // Same tensor SET, named on both sides of a mismatch rather than just
    // counted (CLAUDE.md §5: "Names, never counts").
    let missing_from_other = only_in(m, f);
    let missing_from_mlmf = only_in(f, m);
    assert_eq!(
        missing_from_other,
        Vec::<&str>::new(),
        "{file}: tensors mlmf has that ggus does not"
    );
    assert_eq!(
        missing_from_mlmf,
        Vec::<&str>::new(),
        "{file}: tensors ggus has that mlmf does not"
    );

    for mf in m {
        let ff = f
            .iter()
            .find(|x| x.name == mf.name)
            .unwrap_or_else(|| panic!("{file}: {} present on one side only", mf.name));
        assert_eq!(
            mf.code, ff.code,
            "{file}/{}: ggml type code disagrees",
            mf.name
        );
        assert_eq!(
            mf.dims_declared, ff.dims_declared,
            "{file}/{}: declared-order shape disagrees",
            mf.name
        );
        assert_eq!(
            (mf.byte_start, mf.byte_end),
            (ff.byte_start, ff.byte_end),
            "{file}/{}: absolute byte range disagrees",
            mf.name
        );
    }
    assert_payloads_agree(file, bytes, &meta, f)
}

/// AD-1's payload half for GGUF (ROADMAP S-39), the weak form described in
/// the file doc: mlmf's `tensor_bytes` against `bytes` sliced by ggus's
/// range. Returns `(tensors, bytes)` compared so the caller can assert the
/// population.
fn assert_payloads_agree(
    file: &str,
    bytes: &[u8],
    meta: &GgufMetadata<'_>,
    f: &[Facts],
) -> (usize, u64) {
    let (tensors, _report) = mlmf_gguf::parse_tensors(bytes, meta, file)
        .unwrap_or_else(|e| panic!("{file}: mlmf tensor table: {e}"));
    let mut total = 0u64;
    for ff in f {
        let d = tensors
            .tensor(&ff.name)
            .unwrap_or_else(|| panic!("{file}/{}: ggus has it, mlmf does not", ff.name));
        let mine = tensors
            .tensor_bytes(d)
            .unwrap_or_else(|e| panic!("{file}/{}: mlmf tensor_bytes: {e}", ff.name));
        let (start, end) = (
            usize::try_from(ff.byte_start).expect("fits"),
            usize::try_from(ff.byte_end).expect("fits"),
        );
        assert!(
            mine.as_ref() == &bytes[start..end],
            "{file}/{}: payload bytes differ from ggus's range",
            ff.name
        );
        total += mine.len() as u64;
    }
    (f.len(), total)
}

/// The differential proper: every file's tensor descriptors and metadata
/// key sets, compared against ggus. Presence/resolution is
/// [`the_corpus_is_present_and_the_harness_resolves_it`]'s job; this test
/// assumes that one already established the corpus is walkable and only
/// asserts agreement.
#[test]
fn descriptors_agree_over_the_corpus() {
    let Some(root) = corpus_or_skip("descriptors_agree_over_the_corpus") else {
        return;
    };

    let files = corpus_files();
    let mut tally = Tally::default();
    let mut checked = 0usize;
    let mut skipped_local_only = 0usize;

    for file in &files {
        let path = root.join(file);
        if is_local_only(file) && !path.is_file() {
            skipped_local_only += 1;
            continue;
        }
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{file}: {e}"));
        let mlmf = mlmf_facts_sorted(&bytes, file);
        let other = ggus_facts(&bytes);
        tally.record(assess_file(file, &bytes, &mlmf, &other));
        checked += 1;
    }

    assert_eq!(
        checked + skipped_local_only,
        files.len(),
        "corpus present but not fully walked"
    );
    assert!(
        tally.both_ok == 0 || (tally.payload_tensors > 0 && tally.payload_bytes > 0),
        "files agreed but the payload comparison walked nothing"
    );
    use std::io::Write as _;
    let _ = writeln!(
        std::io::stderr(),
        "{}: AD-1 ran on {checked} files ({skipped_local_only} local-only files not present here): {} agreed, {} refused by ggus (unsupported version, or its own table overrunning the file), {} both refused. Payload (mlmf's bytes against ggus's range): {} tensors, {} bytes.",
        mlmf_core::NOTICE_TOKEN,
        tally.both_ok,
        tally.other_refused_unsupported,
        tally.both_refused,
        tally.payload_tensors,
        tally.payload_bytes
    );
}
