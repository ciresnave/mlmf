// SPDX-License-Identifier: MIT OR Apache-2.0
//! Streaming write (ROADMAP S-05): `StreamPlan` lets a caller write a
//! safetensors file one tensor at a time, holding one tensor (or one chunk of
//! it) and never the file.
//!
//! Two populations:
//! - a small multi-dtype file streamed to disk and read by the upstream
//!   `safetensors` crate, which shares no code with the writer, and compared
//!   byte for byte with the one-shot `encode_safetensors` image;
//! - a file of 256 MiB streamed through a single reused 1 MiB buffer into a
//!   counting sink: more bytes than the process ever holds. The sink folds
//!   every byte into a checksum, and the test compares it with the checksum
//!   of the same bytes generated independently, so a dropped, repeated or
//!   misplaced chunk changes it.

use std::io::Write;

use mlmf_core::DType;
use mlmf_safetensors::{
    StreamError, StreamPlan, TensorSpec, TensorToWrite, encode_safetensors, parse_header,
};

const NO_META: Option<&[(&str, &str)]> = None;

/// FNV-1a, folded one byte at a time, so chunking cannot change the result.
#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

struct CountingSink {
    bytes: u64,
    sum: Fnv,
}

impl Write for CountingSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.bytes += buf.len() as u64;
        self.sum.feed(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The byte at position `i` of tensor number `t`: distinct per tensor.
fn byte_at(t: usize, i: u64) -> u8 {
    (i.wrapping_mul(31).wrapping_add((t as u64).wrapping_mul(97)) >> 3) as u8
}

fn fill(buf: &mut [u8], t: usize, start: u64) {
    for (k, b) in buf.iter_mut().enumerate() {
        *b = byte_at(t, start + k as u64);
    }
}

const A_SHAPE: [usize; 2] = [2, 3];
const B_SHAPE: [usize; 1] = [10];
const C_SHAPE: [usize; 2] = [1, 1];

fn one_shot_image(a: &[u8], b: &[u8], c: &[u8]) -> Vec<u8> {
    let tensor = |name, dtype, shape, data| TensorToWrite {
        name,
        dtype,
        shape,
        data,
    };
    encode_safetensors(
        &[
            tensor("w.a", DType::F32, &A_SHAPE[..], a),
            tensor("w.b", DType::U8, &B_SHAPE[..], b),
            tensor("w.c", DType::F16, &C_SHAPE[..], c),
        ],
        Some(&[("format", "pt")]),
    )
    .expect("one shot")
}

/// Stream the three tensors to a file in plan order; returns how many.
fn stream_to(path: &std::path::Path, a: &[u8], b: &[u8], c: &[u8]) -> usize {
    let spec = |name, dtype, shape| TensorSpec { name, dtype, shape };
    // Declared in a different order from the one-shot call on purpose.
    let specs = [
        spec("w.b", DType::U8, &B_SHAPE[..]),
        spec("w.c", DType::F16, &C_SHAPE[..]),
        spec("w.a", DType::F32, &A_SHAPE[..]),
    ];
    let mut plan = StreamPlan::new(&specs, Some(&[("format", "pt")])).expect("plan");
    let mut file = std::fs::File::create(path).expect("create");
    file.write_all(plan.header()).expect("header");
    let mut written = 0usize;
    while let Some((name, len)) = plan.next().map(|(n, l)| (n.to_owned(), l)) {
        let data = match name.as_str() {
            "w.a" => a,
            "w.b" => b,
            "w.c" => c,
            other => panic!("unexpected tensor {other}"),
        };
        plan.check(&name, len).expect("check");
        file.write_all(data).expect("data");
        plan.accept(&name, len).expect("accept");
        written += 1;
    }
    plan.finish().expect("finish");
    written
}

#[test]
fn a_streamed_file_equals_the_one_shot_image_and_reads_in_the_upstream_crate() {
    let a: Vec<u8> = (0..24u8).collect();
    let b: Vec<u8> = (100..110u8).collect();
    let c = [7u8, 8];
    let one_shot = one_shot_image(&a, &b, &c);
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("safetensors_stream.bin");
    let written = stream_to(&path, &a, &b, &c);
    assert_eq!(written, 3, "population: three tensors streamed");

    let on_disk = std::fs::read(&path).expect("read back");
    assert_eq!(
        on_disk, one_shot,
        "stream and one-shot images are identical"
    );
    let st = safetensors::SafeTensors::deserialize(&on_disk).expect("upstream reads it");
    assert_eq!(st.names().len(), 3);
    assert_eq!(st.tensor("w.b").expect("w.b").data(), &b[..]);
}

/// The checksum the sink must reach, generated apart from the streamed
/// buffer: the header, then every tensor's bytes from (tensor, position), so
/// a dropped, repeated or misplaced chunk changes only the sink's sum.
fn expected_checksum(header: &[u8], tensors: usize, per_tensor: u64) -> Fnv {
    let mut expected = Fnv::new();
    expected.feed(header);
    let mut one = vec![0u8; 4096];
    for tensor in 0..tensors {
        let mut pos = 0u64;
        while pos < per_tensor {
            for (k, b) in one.iter_mut().enumerate() {
                *b = byte_at(tensor, pos + k as u64);
            }
            expected.feed(&one);
            pos += one.len() as u64;
        }
    }
    expected
}

#[test]
fn a_quarter_gibibyte_streams_through_one_mebibyte() {
    const TENSORS: usize = 16;
    const PER_TENSOR: u64 = 16 * 1024 * 1024;
    const CHUNK: usize = 1024 * 1024;

    let names: Vec<String> = (0..TENSORS)
        .map(|i| format!("layer.{i:03}.weight"))
        .collect();
    let shape = [PER_TENSOR as usize];
    let specs: Vec<TensorSpec<'_>> = names
        .iter()
        .map(|n| TensorSpec {
            name: n,
            dtype: DType::U8,
            shape: &shape,
        })
        .collect();
    let mut plan = StreamPlan::new(&specs, NO_META).expect("plan");

    let mut sink = CountingSink {
        bytes: 0,
        sum: Fnv::new(),
    };
    sink.write_all(plan.header()).expect("header");
    let header_len = sink.bytes;
    let plan_header = plan.header().to_vec();

    let mut buf = vec![0u8; CHUNK];
    let mut t = 0usize;
    while let Some((name, len)) = plan.next().map(|(n, l)| (n.to_owned(), l)) {
        assert_eq!(len, PER_TENSOR);
        plan.check(&name, len).expect("check");
        let mut at = 0u64;
        while at < len {
            fill(&mut buf, t, at);
            sink.write_all(&buf).expect("chunk");
            at += CHUNK as u64;
        }
        plan.accept(&name, len).expect("accept");
        t += 1;
    }
    plan.finish().expect("finish");

    let expected = expected_checksum(&plan_header, TENSORS, PER_TENSOR);

    let total = TENSORS as u64 * PER_TENSOR;
    assert_eq!(t, TENSORS, "population: every tensor streamed");
    assert_eq!(sink.bytes, header_len + total);
    assert!(total >= 256 << 20, "256 MiB went through a 1 MiB buffer");
    assert_eq!(sink.sum.0, expected.0, "checksum of what the sink received");
}

#[test]
fn sabotage_the_wrong_tensor_a_short_tensor_and_an_early_finish_are_refused() {
    let shape = [4usize];
    let specs = [
        TensorSpec {
            name: "a",
            dtype: DType::U8,
            shape: &shape,
        },
        TensorSpec {
            name: "b",
            dtype: DType::U8,
            shape: &shape,
        },
    ];
    let mut plan = StreamPlan::new(&specs, NO_META).expect("plan");
    assert!(matches!(
        plan.accept("b", 4),
        Err(StreamError::OutOfOrder { .. })
    ));
    assert!(matches!(
        plan.accept("a", 3),
        Err(StreamError::LengthMismatch { .. })
    ));
    plan.accept("a", 4).expect("a");
    assert!(matches!(
        plan.finish(),
        Err(StreamError::Unfinished { remaining: 1, .. })
    ));
}

#[test]
fn the_planned_header_declares_the_bytes_that_follow() {
    let shape = [5usize];
    let specs = [TensorSpec {
        name: "x",
        dtype: DType::U8,
        shape: &shape,
    }];
    let plan = StreamPlan::new(&specs, NO_META).expect("plan");
    let mut image = plan.header().to_vec();
    image.extend_from_slice(&[1, 2, 3, 4, 5]);
    let header = parse_header(&image).expect("the planned header parses");
    assert_eq!(header.data_start as usize + 5, image.len());
}
