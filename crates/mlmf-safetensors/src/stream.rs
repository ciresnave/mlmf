// SPDX-License-Identifier: MIT OR Apache-2.0
//! Writing a safetensors file one tensor at a time (ROADMAP S-05, streaming
//! write), without this crate doing any I/O.
//!
//! [`encode_safetensors`](crate::encode_safetensors) needs every tensor's
//! bytes at once, so the whole file exists in memory. The format does not
//! need that: the header records only names, dtypes, shapes and offsets, all
//! of which follow from declarations, and the data region is the tensors laid
//! end to end in a fixed order. A [`StreamPlan`] is built from the
//! declarations, hands the caller the header bytes, and then checks, tensor
//! by tensor, that what the caller writes is the tensor the file expects next
//! and is as long as its shape and dtype require.
//!
//! # Memory bound
//!
//! The plan holds the header (about 100 bytes per tensor) and one `(name,
//! length)` pair per tensor. It never sees tensor bytes, only their lengths,
//! so the writer's memory is independent of the size of the data. The caller
//! holds at most the one tensor it is writing, or less if it copies in
//! chunks.
//!
//! # Contract
//!
//! The file is correct only if the caller writes [`StreamPlan::header`], then
//! every tensor's bytes in the order [`StreamPlan::next`] reports, and calls
//! [`StreamPlan::finish`]. For each tensor: [`StreamPlan::check`] before the
//! write, then the write, then [`StreamPlan::accept`] only once the write
//! succeeded. A write that fails is therefore never counted, so `finish`
//! cannot vouch for a file missing part of a tensor. The plan refuses a
//! tensor out of order, of the wrong length, or a second time, and refuses
//! `finish` while any is missing.
//! The bytes it is given are the caller's, already in the file's dtype; this
//! module never converts them.

use crate::encode::{EncodeError, TensorSpec, encode_header_for_specs, required_len};

/// Why a streamed write was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamError {
    /// The declarations cannot make a header.
    Encode(EncodeError),
    /// A tensor other than the one the file expects next was offered.
    OutOfOrder {
        /// The tensor the file expects next.
        expected: String,
        /// The tensor offered.
        got: String,
    },
    /// The offered tensor's length is not what its shape and dtype require.
    LengthMismatch {
        /// The offending tensor.
        tensor: String,
        /// Bytes its shape and dtype require.
        expected: u64,
        /// Bytes offered.
        got: u64,
    },
    /// Every tensor was already written.
    Complete {
        /// The tensor offered after the last one.
        got: String,
    },
    /// `finish` was called with tensors still unwritten.
    Unfinished {
        /// The first tensor not written.
        next: String,
        /// How many tensors are still missing.
        remaining: usize,
    },
}

impl std::fmt::Display for StreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Encode(e) => write!(f, "cannot build the header: {e}"),
            Self::OutOfOrder { expected, got } => {
                write!(f, "tensor {got:?} offered, the file expects {expected:?}")
            }
            Self::LengthMismatch {
                tensor,
                expected,
                got,
            } => write!(
                f,
                "tensor {tensor:?}: {got} bytes offered, {expected} required"
            ),
            Self::Complete { got } => {
                write!(f, "tensor {got:?} offered after the last tensor")
            }
            Self::Unfinished { next, remaining } => {
                write!(f, "{remaining} tensors unwritten, the next is {next:?}")
            }
        }
    }
}

impl std::error::Error for StreamError {}

impl From<EncodeError> for StreamError {
    fn from(e: EncodeError) -> Self {
        Self::Encode(e)
    }
}

/// The header and the order of a safetensors file whose tensors will arrive
/// one at a time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamPlan {
    header: Vec<u8>,
    /// `(name, required byte length)` in file order.
    order: Vec<(String, u64)>,
    done: usize,
}

impl StreamPlan {
    /// Plan a file from declarations alone.
    ///
    /// `metadata` is the `__metadata__` string map, as for
    /// [`encode_header`](crate::encode_header).
    ///
    /// # Errors
    ///
    /// [`StreamError::Encode`] for anything [`EncodeError`] names; nothing is
    /// planned for an input that fails.
    pub fn new<K, V>(
        specs: &[TensorSpec<'_>],
        metadata: Option<&[(K, V)]>,
    ) -> Result<Self, StreamError>
    where
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let encoded = encode_header_for_specs(specs, metadata)?;
        let order = encoded
            .order
            .iter()
            .map(|&i| Ok((specs[i].name.to_string(), required_len(&specs[i])?)))
            .collect::<Result<Vec<_>, EncodeError>>()?;
        Ok(Self {
            header: encoded.bytes,
            order,
            done: 0,
        })
    }

    /// The length prefix and padded JSON header: the first bytes of the file.
    #[must_use]
    pub fn header(&self) -> &[u8] {
        &self.header
    }

    /// The tensor the file expects next, with its byte length; `None` when
    /// every tensor has been written.
    #[must_use]
    pub fn next(&self) -> Option<(&str, u64)> {
        self.order
            .get(self.done)
            .map(|(name, len)| (name.as_str(), *len))
    }

    /// How many tensors are still to be written.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.order.len() - self.done
    }

    /// Say whether the tensor `name` of `len` bytes is the one the file
    /// expects next, without recording anything. Call it BEFORE writing the
    /// bytes: a refusal means they must not be written.
    ///
    /// # Errors
    ///
    /// [`StreamError::Complete`], [`StreamError::OutOfOrder`] or
    /// [`StreamError::LengthMismatch`].
    pub fn check(&self, name: &str, len: u64) -> Result<(), StreamError> {
        let Some((expected, required)) = self.next() else {
            return Err(StreamError::Complete {
                got: name.to_string(),
            });
        };
        if expected != name {
            return Err(StreamError::OutOfOrder {
                expected: expected.to_string(),
                got: name.to_string(),
            });
        }
        if required != len {
            return Err(StreamError::LengthMismatch {
                tensor: name.to_string(),
                expected: required,
                got: len,
            });
        }
        Ok(())
    }

    /// Record that the tensor `name` of `len` bytes has been written in full.
    ///
    /// Call it AFTER the last byte of the tensor reached the sink, never
    /// before: the plan cannot see I/O, so a tensor it counts as written
    /// before the write is one `finish` would wrongly vouch for if the write
    /// then failed. If a write fails, do not call this; the tensor stays the
    /// next one expected and the sink holds part of it, so rewind the sink to
    /// where the tensor began and write it again, or discard the file.
    /// A refused call changes nothing.
    ///
    /// # Errors
    ///
    /// The same as [`StreamPlan::check`].
    pub fn accept(&mut self, name: &str, len: u64) -> Result<(), StreamError> {
        self.check(name, len)?;
        self.done += 1;
        Ok(())
    }

    /// Confirm that every tensor was written.
    ///
    /// # Errors
    ///
    /// [`StreamError::Unfinished`] naming the first missing tensor.
    pub fn finish(self) -> Result<(), StreamError> {
        match self.next() {
            None => Ok(()),
            Some((next, _)) => Err(StreamError::Unfinished {
                next: next.to_string(),
                remaining: self.remaining(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::TensorToWrite;
    use crate::encode_safetensors;
    use mlmf_core::DType;

    const NO_META: Option<&[(&str, &str)]> = None;

    fn specs() -> Vec<TensorSpec<'static>> {
        vec![
            TensorSpec {
                name: "b",
                dtype: DType::U8,
                shape: &[3],
            },
            TensorSpec {
                name: "a",
                dtype: DType::F32,
                shape: &[2],
            },
        ]
    }

    #[test]
    fn the_plan_orders_widest_first_and_reports_lengths() {
        let plan = StreamPlan::new(&specs(), NO_META).unwrap();
        assert_eq!(plan.next(), Some(("a", 8)));
        assert_eq!(plan.remaining(), 2);
    }

    #[test]
    fn streamed_bytes_equal_the_one_shot_image() {
        let (a, b) = ([1u8, 2, 3, 4, 5, 6, 7, 8], [9u8, 10, 11]);
        let whole = encode_safetensors(
            &[
                TensorToWrite {
                    name: "a",
                    dtype: DType::F32,
                    shape: &[2],
                    data: &a,
                },
                TensorToWrite {
                    name: "b",
                    dtype: DType::U8,
                    shape: &[3],
                    data: &b,
                },
            ],
            NO_META,
        )
        .unwrap();
        let mut plan = StreamPlan::new(&specs(), NO_META).unwrap();
        let mut out = plan.header().to_vec();
        plan.accept("a", a.len() as u64).unwrap();
        out.extend_from_slice(&a);
        plan.accept("b", b.len() as u64).unwrap();
        out.extend_from_slice(&b);
        plan.finish().unwrap();
        assert_eq!(out, whole);
    }

    #[test]
    fn out_of_order_wrong_length_and_early_finish_are_refused() {
        let mut plan = StreamPlan::new(&specs(), NO_META).unwrap();
        assert!(matches!(
            plan.accept("b", 3),
            Err(StreamError::OutOfOrder { .. })
        ));
        assert!(matches!(
            plan.accept("a", 7),
            Err(StreamError::LengthMismatch {
                expected: 8,
                got: 7,
                ..
            })
        ));
        assert_eq!(plan.remaining(), 2, "a refusal changes nothing");
        plan.accept("a", 8).unwrap();
        assert!(matches!(
            plan.clone().finish(),
            Err(StreamError::Unfinished { remaining: 1, .. })
        ));
        plan.accept("b", 3).unwrap();
        assert!(matches!(
            plan.accept("b", 3),
            Err(StreamError::Complete { .. })
        ));
        plan.finish().unwrap();
    }

    #[test]
    fn a_write_that_failed_is_never_counted() {
        let mut plan = StreamPlan::new(&specs(), NO_META).unwrap();
        plan.check("a", 8).unwrap();
        assert_eq!(plan.remaining(), 2, "check records nothing");
        // The write of "a" fails here, so accept is not called.
        assert!(matches!(
            plan.check("b", 3),
            Err(StreamError::OutOfOrder { .. })
        ));
        assert!(matches!(
            plan.clone().finish(),
            Err(StreamError::Unfinished { remaining: 2, .. })
        ));
        plan.check("a", 8).unwrap();
        plan.accept("a", 8).unwrap();
        plan.accept("b", 3).unwrap();
        plan.finish().unwrap();
    }

    #[test]
    fn a_bad_declaration_plans_nothing() {
        let dup = [specs()[0], specs()[0]];
        assert!(matches!(
            StreamPlan::new(&dup, NO_META),
            Err(StreamError::Encode(EncodeError::DuplicateName { .. }))
        ));
    }
}
