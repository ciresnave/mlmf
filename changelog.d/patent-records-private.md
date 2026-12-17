kind: patent sweep record moved out of the public repo
---
### Changed

- `docs/PATENT-SWEEP.md` is removed from the repository; the record is kept privately. Patent numbers and claim readings are removed from `CHANGELOG.md`, ROADMAP S-59, S-60, S-67 and S-68, the `mlmf-oracle` design page and the `mlmf-oracle` crate docs. The rules those rows set (S-60: names compare byte-exactly, no ask-and-store loop) are unchanged. ROADMAP S-31 now cites board 688. Licence and patent-grant lines are untouched. No code changed.

- `Cargo.lock` refreshed with `cargo update -p smallvec -p sha2 -p ureq`: smallvec 1.16.4 to 1.16.6, sha2 0.11.1 to 0.11.3, ureq 3.5.0 to 3.6.0 (with ureq-proto 0.7.2 and rustls 0.23.49). Note for consumers of `mlmf-source-hub`: ureq 3.6's default `rustls` feature now selects the `aws-lc-rs` provider, so a build compiles `aws-lc-sys` (C, with cmake). `cargo check` of `mlmf-source-hub`, `mlmf-core` and `mlmf-conformance` (all targets) and `cargo deny check` (advisories, bans, licenses, sources) pass.

- ROADMAP S-63 and S-45 record a consumer check of Fuel at `origin/main` 7c9d7d75, by source search only: Fuel's `Content::from_shards` uses `ShardedGguf::parse`; Fuel has no use of `ShardIndex` or `HubSource::open_ranged`.

- ROADMAP S-61 records the `fuel-formats` 0.99.1 bump attempt: it resolves (zip 9.9.0), but `tests/fuel_differential.rs` no longer compiles against it (3 errors), so the 0.24.0 pin stays. Reverted; no code or lock change from it.
