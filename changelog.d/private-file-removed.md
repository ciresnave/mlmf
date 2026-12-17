kind: remove a private file; dependency refresh; ROADMAP rows
---
### Changed

- A private file under `docs/` was removed; the CHANGELOG, ROADMAP and oracle design page were reworded to match. The `mlmf-oracle` rules (S-60: names compare byte-exactly, no ask-and-store loop) are unchanged. No code changed.
- `Cargo.lock` refreshed with `cargo update -p smallvec -p sha2 -p ureq`: smallvec 1.16.4 to 1.16.6, sha2 0.11.1 to 0.11.3, ureq 3.5.0 to 3.6.0 (with ureq-proto 0.7.2 and rustls 0.23.49). Consumer note for `mlmf-source-hub`: ureq 3.6's default `rustls` feature now selects the `aws-lc-rs` provider, so a build compiles `aws-lc-sys` (C, with cmake). `cargo check` of `mlmf-source-hub`, `mlmf-core` and `mlmf-conformance` (all targets) and `cargo deny check` pass.
- ROADMAP S-31 cites board 688. S-63 and S-45 record a source-only consumer check of Fuel at `origin/main` 7c9d7d75: `Content::from_shards` uses `ShardedGguf::parse`; Fuel has no use of `ShardIndex` or `HubSource::open_ranged`.
- ROADMAP S-61 records the `fuel-formats` 0.99.1 bump attempt: it resolves (zip 9.9.0), but `tests/fuel_differential.rs` no longer compiles against it (3 errors), so the 0.24.0 pin stays. Reverted; no code or lock change from it.
