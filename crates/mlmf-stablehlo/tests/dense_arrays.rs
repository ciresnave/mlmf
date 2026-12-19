// SPDX-License-Identifier: MIT OR Apache-2.0
//! Builtin `DenseArrayAttr` (`array<i32: 1, 2>`) against a file MLIR itself
//! wrote. Ground truth is MLIR's printed module (`make_dense_array_fixture.py`
//! prints it; jax 0.12.1, MLIR 24.0.0git):
//!
//! ```text
//! a = array<i32: 1, -2, 3>   b = array<f32: 1.5, 2.5>   c = array<i64: 10, 20, 30, 40>
//! d = array<i8: 7>   e = array<f64: 0.25>   f = array<i16>   g = array<i1: true, false, true>
//! ```
//!
//! Limit: one producer (MLIR 24.0.0git, bytecode version 6).

use mlmf_stablehlo::{BuiltinDenseArray, read_builtin_dense_arrays, read_builtin_dense_constants};

const ARRAYS: &[u8] = include_bytes!("fixtures/dense_arrays.mlirbc");

fn bytes(a: &BuiltinDenseArray) -> Vec<u8> {
    ARRAYS[a.data.start as usize..a.data.end as usize].to_vec()
}

fn the(el: &str, count: u64) -> BuiltinDenseArray {
    let all = read_builtin_dense_arrays(ARRAYS).unwrap();
    let hits: Vec<_> = all
        .iter()
        .filter(|a| a.element_type.as_deref() == Some(el) && a.count == count)
        .collect();
    assert_eq!(hits.len(), 1, "{el} x{count} in {all:?}");
    hits[0].clone()
}

#[test]
fn the_file_yields_all_seven_arrays_and_no_other() {
    assert_eq!(read_builtin_dense_arrays(ARRAYS).unwrap().len(), 7);
    assert!(
        read_builtin_dense_constants(ARRAYS).unwrap().is_empty(),
        "an array is not a dense constant"
    );
}

#[test]
fn integer_and_float_arrays_are_their_printed_values() {
    let a = the("i32", 3);
    assert_eq!((a.element_bytes, a.element_type_code), (Some(4), 0));
    assert_eq!(bytes(&a), [1i32, -2, 3].map(i32::to_le_bytes).concat());
    let b = the("f32", 2);
    assert_eq!(bytes(&b), [1.5f32, 2.5].map(f32::to_le_bytes).concat());
    let c = the("i64", 4);
    assert_eq!(
        bytes(&c),
        [10i64, 20, 30, 40].map(i64::to_le_bytes).concat()
    );
    assert_eq!(bytes(&the("i8", 1)), [7]);
    assert_eq!(bytes(&the("f64", 1)), 0.25f64.to_le_bytes());
}

#[test]
fn an_empty_array_has_count_zero_and_no_bytes() {
    let f = the("i16", 0);
    assert!(bytes(&f).is_empty());
}

#[test]
fn a_bool_array_is_reported_as_stored_with_no_byte_width() {
    let g = the("i1", 3);
    assert_eq!(g.element_bytes, None);
    // Unlike a dense i1 constant (packed eight to a byte), an i1 array is one
    // byte per element in this producer.
    assert_eq!(bytes(&g), [1, 0, 1]);
}

#[test]
fn sabotage_a_blob_length_that_overruns_its_attribute_is_an_error() {
    let a = the("i8", 1);
    // The blob is `length, bytes`; MLIR's one-byte varint holds `value << 1 | 1`,
    // so a length of 1 is the byte 3, and sits just before the data.
    let at = a.data.start as usize - 1;
    assert_eq!(
        ARRAYS[at],
        (1 << 1) | 1,
        "anchor: the length byte was found"
    );
    let mut damaged = ARRAYS.to_vec();
    damaged[at] = (5 << 1) | 1;
    assert!(read_builtin_dense_arrays(&damaged).is_err());
}
