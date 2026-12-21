// SPDX-License-Identifier: MIT OR Apache-2.0
//! Builtin `SparseElementsAttr` against a file MLIR itself wrote. Ground truth
//! is MLIR's printed module (`make_sparse_fixture.py` prints it; jax 0.12.1,
//! MLIR 24.0.0git):
//!
//! ```text
//! a = sparse<[[0, 1], [2, 3]], [1.5, 2.5]> : tensor<4x4xf32>
//! b = sparse<[[1], [3]], [7, 9]> : tensor<5xi32>
//! ```
//!
//! Limit: one producer (MLIR 24.0.0git, bytecode version 6).

use mlmf_stablehlo::{BuiltinSparse, read_builtin_sparse_elements};

const SPARSE: &[u8] = include_bytes!("fixtures/sparse_elements.mlirbc");

fn the(shape: &[u64]) -> BuiltinSparse {
    let all = read_builtin_sparse_elements(SPARSE).unwrap();
    let hits: Vec<_> = all.iter().filter(|s| s.shape == shape).collect();
    assert_eq!(hits.len(), 1, "{shape:?} in {all:?}");
    hits[0].clone()
}

fn bytes(r: &std::ops::Range<u64>) -> &'static [u8] {
    &SPARSE[r.start as usize..r.end as usize]
}

#[test]
fn the_file_yields_both_sparse_attributes() {
    assert_eq!(read_builtin_sparse_elements(SPARSE).unwrap().len(), 2);
}

#[test]
fn the_float_matrix_has_its_printed_coordinates_and_values() {
    let a = the(&[4, 4]);
    assert_eq!(a.indices.shape, [2, 2]);
    assert_eq!(a.indices.element_type.as_deref(), Some("i64"));
    assert_eq!(
        bytes(&a.indices.data),
        [0i64, 1, 2, 3].map(i64::to_le_bytes).concat()
    );
    assert_eq!(a.values.element_type.as_deref(), Some("f32"));
    assert_eq!(
        bytes(&a.values.data),
        [1.5f32, 2.5].map(f32::to_le_bytes).concat()
    );
}

#[test]
fn the_integer_vector_has_its_printed_coordinates_and_values() {
    let b = the(&[5]);
    assert_eq!(b.indices.shape, [2, 1]);
    assert_eq!(
        bytes(&b.indices.data),
        [1i64, 3].map(i64::to_le_bytes).concat()
    );
    assert_eq!(b.values.element_type.as_deref(), Some("i32"));
    assert_eq!(
        bytes(&b.values.data),
        [7i32, 9].map(i32::to_le_bytes).concat()
    );
}

/// MLIR's one-byte varint stores `value << 1 | 1`: code 20 is 0x29.
const SPARSE_ATTR: u8 = (20 << 1) | 1;

#[test]
fn sabotage_a_values_reference_past_the_attributes_is_an_error() {
    // The entry of `a` is [code, type ref 3, indices ref 5, values ref 6].
    let anchor = [SPARSE_ATTR, (3 << 1) | 1, (5 << 1) | 1, (6 << 1) | 1];
    let at: Vec<usize> = SPARSE
        .windows(4)
        .enumerate()
        .filter(|(_, w)| *w == anchor)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(at.len(), 1, "the anchor must find `a` once: {at:?}");
    let mut damaged = SPARSE.to_vec();
    damaged[at[0] + 3] = (100 << 1) | 1;
    assert_ne!(damaged, SPARSE, "the mutation must have been applied");
    assert!(
        read_builtin_sparse_elements(&damaged).is_err(),
        "a values reference past the attributes must be an error"
    );
}
