// SPDX-License-Identifier: MIT OR Apache-2.0
//! Builtin `DenseStringElementsAttr` against a file MLIR itself wrote. Ground
//! truth is MLIR's printed module (`make_dense_string_fixture.py` prints it;
//! jax 0.12.1, MLIR 24.0.0git):
//!
//! ```text
//! a = dense<["ab", "cde"]> : tensor<2x!tf.string>   s = dense<"zz"> : tensor<3x!tf.string>
//! m = dense<[["p", "q"], ["r", "s"]]> : tensor<2x2x!tf.string>   e = dense<""> : tensor<2x!tf.string>
//! ```
//!
//! Limit: one producer (MLIR 24.0.0git, bytecode version 6).

use mlmf_stablehlo::{
    BuiltinDenseStrings, read_builtin_dense_constants, read_builtin_dense_strings,
};

const STRINGS: &[u8] = include_bytes!("fixtures/dense_strings.mlirbc");

fn the(shape: &[u64], splat: bool) -> BuiltinDenseStrings {
    let all = read_builtin_dense_strings(STRINGS).unwrap();
    let hits: Vec<_> = all
        .iter()
        .filter(|s| s.shape == shape && s.splat == splat)
        .collect();
    assert_eq!(hits.len(), 1, "{shape:?} splat={splat} in {all:?}");
    hits[0].clone()
}

fn texts(s: &BuiltinDenseStrings) -> Vec<&str> {
    s.values.iter().map(String::as_str).collect()
}

#[test]
fn the_file_yields_four_string_attributes_and_no_dense_constants() {
    assert_eq!(read_builtin_dense_strings(STRINGS).unwrap().len(), 4);
    assert!(read_builtin_dense_constants(STRINGS).unwrap().is_empty());
}

#[test]
fn a_list_has_one_string_per_element_in_file_order() {
    assert_eq!(texts(&the(&[2], false)), ["ab", "cde"]);
    assert_eq!(texts(&the(&[2, 2], false)), ["p", "q", "r", "s"]);
}

#[test]
fn a_splat_is_stored_once_and_returned_as_stored() {
    assert_eq!(texts(&the(&[3], true)), ["zz"]);
    assert_eq!(texts(&the(&[2], true)), [""]);
}

/// MLIR's one-byte varint stores `value << 1 | 1`; the builtin code for
/// `DenseStringElementsAttr` (19) is the byte 0x27.
const STRING_ATTR: u8 = (19 << 1) | 1;

#[test]
fn sabotage_a_string_reference_past_the_table_is_an_error() {
    // The list `a` is five bytes: [code, type ref, not-splat, ref, ref + 1 (+2 on disk)].
    // The 2-D list `m` starts alike but goes on with a third consecutive ref.
    let at: Vec<usize> = (0..STRINGS.len() - 5)
        .filter(|&i| {
            STRINGS[i] == STRING_ATTR
                && STRINGS[i + 2] == 1
                && STRINGS[i + 4] == STRINGS[i + 3] + 2
                && STRINGS[i + 5] != STRINGS[i + 4] + 2
        })
        .collect();
    assert_eq!(
        at.len(),
        1,
        "the anchor must find the list `a` once: {at:?}"
    );
    let mut damaged = STRINGS.to_vec();
    damaged[at[0] + 3] = (100 << 1) | 1;
    assert_ne!(damaged, STRINGS, "the mutation must have been applied");
    assert!(
        read_builtin_dense_strings(&damaged).is_err(),
        "a string reference past the table must be an error"
    );
}
