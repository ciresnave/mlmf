// SPDX-License-Identifier: MIT OR Apache-2.0
//! Open and lookup time against the number of metadata keys.

use std::time::Instant;

use mlmf_core::MetadataSource;
use mlmf_gguf::GgufMetadata;

/// A GGUF with no tensors and one `u8` value per key.
fn gguf(names: &[String]) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&(names.len() as u64).to_le_bytes());
    for name in names {
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.push(0);
    }
    b
}

#[test]
fn open_and_lookup_time_stay_proportional_to_the_key_count() {
    // The bound is wide on purpose: indexed, this takes well under a second
    // in a debug build, and a per-key scan of all keys takes minutes.
    let names: Vec<String> = (0..100_000).map(|i| format!("k{i:06}")).collect();
    let bytes = gguf(&names);
    let started = Instant::now();
    let (meta, report) = GgufMetadata::parse(&bytes, "t.gguf").expect("parses");
    for name in &names {
        assert!(meta.get(name).is_some());
    }
    let took = started.elapsed();
    assert!(report.is_empty());
    assert!(took.as_secs() < 20, "open and lookup took {took:?}");
}
