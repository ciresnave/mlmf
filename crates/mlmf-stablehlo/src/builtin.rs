// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dense constants stored by MLIR's own `builtin` dialect: inline
//! `DenseTypedElementsAttr` and `DenseResourceElementsAttr` (`dense_resource<k>`),
//! whose bytes live in the resource section.
//!
//! ```text
//! DenseTypedElementsAttr    { code = 18, type: type ref, data: blob }    // blob = varint length + bytes
//! DenseResourceElementsAttr { code = 16, type: type ref, handle: varint }
//! DenseArrayAttr            { code = 17, elementType: type ref, size: varint, data: blob }   // `array<i32: 1, 2>`
//! DenseStringElementsAttr  { code = 19, type: type ref, isSplat: varint, strings: string ref[] }   // 1 ref if splat, else one per element
//! SparseElementsAttr       { code = 20, type: type ref, indices: attr ref, values: attr ref }   // both refs are dense constants
//! RankedTensorType          { code = 13, shape: svarint[], elementType: type ref }
//! RankedTensorTypeWithEncoding { code = 14, encoding: attr ref, shape, elementType }
//! IntegerType { code = 0, (width << 2) | signedness: varint }   // 0 signless, 1 signed, 2 unsigned
//! IndexType 1, BFloat16Type 3, Float16Type 4, Float32Type 5, Float64Type 6
//!
//! resource_offset_section { numExternalGroups: varint,
//!     external: { key: string ref, group }[],       // key is a string index
//!     dialect:  { key: dialect index, group }[] }    // until the section ends
//! group    { numResources: varint, { key: string ref, size: varint, kind: byte }[] }
//! resource_section: the entries' bytes, back to back, `size` each
//! blob entry { alignment: varint, size: varint, 0xCB padding, bytes }
//! ```
//!
//! A `dense_resource` handle is the index into the dialect-group entries
//! flattened in file order (external groups do not count), as MLIR's own reader
//! numbers them.
//!
//! Codes are `mlir/include/mlir/IR/BuiltinDialectBytecode.td` and the layouts
//! `mlir/lib/Bytecode/Reader/BytecodeReader.cpp`, `.../Writer/BytecodeWriter.cpp`
//! and `mlir/lib/IR/BuiltinDialectBytecode.cpp` (Apache-2.0 with LLVM
//! exceptions, read 2026-11-21); MLIR says the order of its codes is not to
//! change. Types whose code is not listed above are reported
//! as the code, never guessed.
//!
//! Stays on the file side of the line: where the bytes are and what the file
//! declares about them. A splat (`dense<1.0> : tensor<4xf32>`) is stored as one
//! element and returned as stored; an `i1` blob is returned as stored (MLIR
//! packs it eight to a byte).
//!
//! Limit: measured against MLIR 24.0.0git bytecode version 6 via jaxlib
//! 0.12.1, the one producer tried.

use std::ops::Range;

use crate::offsets::{AttrTypeEntry, EntryKind};
use crate::tensors::{
    Module, TensorError, entry_bytes, find_section, ranked, section_bytes, varint,
};

const ATTR_DENSE_RESOURCE: u64 = 16;
const ATTR_DENSE_ARRAY: u64 = 17;
const ATTR_DENSE_TYPED: u64 = 18;
const ATTR_DENSE_STRING: u64 = 19;
const ATTR_SPARSE: u64 = 20;
const TYPE_RANKED_TENSOR: u64 = 13;
const TYPE_RANKED_TENSOR_WITH_ENCODING: u64 = 14;
const SECTION_RESOURCE: u8 = 5;
const SECTION_RESOURCE_OFFSET: u8 = 6;
const BLOB_KIND: u8 = 0;
const PAD: u8 = 0xCB;

/// Where a constant's bytes are stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DenseSource {
    /// Inline in the attribute (`DenseTypedElementsAttr`).
    Elements,
    /// A named blob in the resource section (`dense_resource<key>`).
    Resource {
        /// The resource's key, as in `dense_resource<key>`.
        key: String,
    },
}

/// One builtin dense constant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltinDenseConstant {
    /// Index of the attribute among the file's attributes.
    pub attribute: usize,
    /// Dimensions as declared.
    pub shape: Vec<u64>,
    /// The builtin dialect's code for the element type, as in the file (an
    /// integer type is code 0 whatever its width).
    pub element_type_code: u64,
    /// The element type's name when this crate knows it (`f32`, `bf16`, `i8`,
    /// `si16`, `ui32`, `index`, ...); `None` for any other type.
    pub element_type: Option<String>,
    /// Bytes per element for types whose width is a whole number of bytes;
    /// `None` otherwise (`i1`, sub-byte, `index`, unknown).
    pub element_bytes: Option<u64>,
    /// Where the bytes are stored.
    pub source: DenseSource,
    /// Absolute byte range of the data in the file, as stored.
    pub data: Range<u64>,
}

struct Element {
    code: u64,
    name: Option<String>,
    bytes: Option<u64>,
}

fn integer(payload: u64) -> Option<Element> {
    let width = payload >> 2;
    let prefix = match payload & 3 {
        0 => "i",
        1 => "si",
        2 => "ui",
        _ => return None,
    };
    let whole = width >= 8 && width.is_multiple_of(8);
    Some(Element {
        code: 0,
        name: Some(format!("{prefix}{width}")),
        bytes: whole.then_some(width / 8),
    })
}

/// The element types that carry no payload; a code not named is reported as the
/// code alone, never guessed.
fn named(code: u64) -> Element {
    let (name, bytes) = match code {
        1 => (Some("index"), None),
        3 => (Some("bf16"), Some(2)),
        4 => (Some("f16"), Some(2)),
        5 => (Some("f32"), Some(4)),
        6 => (Some("f64"), Some(8)),
        _ => (None, None),
    };
    Element {
        code,
        name: name.map(String::from),
        bytes,
    }
}

/// An element type entry of the builtin dialect: a bare code, plus the
/// width-and-signedness varint for an integer.
fn element(b: &[u8]) -> Option<Element> {
    let mut pos = 0;
    let code = varint(b, &mut pos, "element").ok()?;
    let el = match code {
        0 => integer(varint(b, &mut pos, "integer").ok()?)?,
        _ => named(code),
    };
    (pos == b.len()).then_some(el)
}

/// A ranked tensor type of the builtin dialect with its element.
struct Described {
    shape: Vec<u64>,
    element: Element,
}

fn describe(m: &Module<'_>, type_ref: u64) -> Option<Described> {
    let t = m.type_entry(type_ref).filter(|t| m.is_ours(t))?;
    let r = ranked(
        entry_bytes(m.file, t),
        (TYPE_RANKED_TENSOR, TYPE_RANKED_TENSOR_WITH_ENCODING),
    )?;
    let e = m.type_entry(r.element).filter(|e| m.is_ours(e))?;
    Some(Described {
        shape: r.shape,
        element: element(entry_bytes(m.file, e))?,
    })
}

/// One dialect-group resource entry that has a blob.
struct Resource<'f> {
    key: &'f str,
    /// `None` for a declaration with no data.
    data: Option<Range<u64>>,
}

/// Decode `{alignment, size, padding, bytes}` at the start of `entry`.
fn blob(file: &[u8], entry: Range<u64>) -> Result<Range<u64>, TensorError> {
    const BAD: TensorError = TensorError::Malformed("resource blob");
    let bytes = &file[entry.start as usize..entry.end as usize];
    let mut pos = 0;
    let align = varint(bytes, &mut pos, "resource alignment")?;
    let size = varint(bytes, &mut pos, "resource size")?;
    let ok = usize::try_from(align).ok().filter(|a| a.is_power_of_two());
    let align = ok.ok_or(BAD)?;
    while !(entry.start as usize + pos).is_multiple_of(align) {
        if bytes.get(pos) != Some(&PAD) {
            return Err(BAD);
        }
        pos += 1;
    }
    let end = usize::try_from(size).ok().and_then(|s| pos.checked_add(s));
    if end != Some(bytes.len()) {
        return Err(BAD);
    }
    Ok(entry.start + pos as u64..entry.end)
}

fn string<'f>(m: &Module<'f>, index: u64) -> Result<&'f str, TensorError> {
    usize::try_from(index)
        .ok()
        .and_then(|i| m.strings.get(i))
        .copied()
        .ok_or(TensorError::Malformed("resource key out of range"))
}

/// Walks the resource-offset section.
struct Walk<'a, 'f> {
    m: &'a Module<'f>,
    offsets: &'f [u8],
    pos: usize,
    /// Offset of the next entry within the resource section.
    at: u64,
    start: u64,
    len: u64,
}

impl<'f> Walk<'_, 'f> {
    fn next(&mut self, what: &'static str) -> Result<u64, TensorError> {
        varint(self.offsets, &mut self.pos, what)
    }

    /// One group's entries; recorded into `out` when it is `Some`.
    fn group(&mut self, out: Option<&mut Vec<Resource<'f>>>) -> Result<(), TensorError> {
        let n = self.next("resource group size")?;
        let mut out = out;
        for _ in 0..n {
            let r = self.keyed_entry()?;
            if let Some(o) = out.as_deref_mut() {
                o.push(r);
            }
        }
        Ok(())
    }

    /// `key, size, kind` from the offsets, then the entry they describe.
    fn keyed_entry(&mut self) -> Result<Resource<'f>, TensorError> {
        let key = string(self.m, self.next("resource key")?)?;
        let size = self.next("resource entry size")?;
        let kind = *self
            .offsets
            .get(self.pos)
            .ok_or(TensorError::Malformed("resource kind"))?;
        self.pos += 1;
        self.entry(key, size, kind)
    }

    /// Step over the external groups; they are not counted toward a handle.
    fn skip_externals(&mut self) -> Result<(), TensorError> {
        let externals = self.next("external resource groups")?;
        for _ in 0..externals {
            self.next("external resource key")?;
            self.group(None)?;
        }
        Ok(())
    }

    fn entry(&mut self, key: &'f str, size: u64, kind: u8) -> Result<Resource<'f>, TensorError> {
        let end =
            self.at
                .checked_add(size)
                .filter(|e| *e <= self.len)
                .ok_or(TensorError::Malformed(
                    "resource entry overruns its section",
                ))?;
        let range = self.start + self.at..self.start + end;
        self.at = end;
        // A zero-size blob is a declaration: a name with no data.
        if size == 0 {
            return Ok(Resource { key, data: None });
        }
        if kind != BLOB_KIND {
            return Err(TensorError::Malformed("resource is not a blob"));
        }
        let data = blob(self.m.file, range)?;
        Ok(Resource {
            key,
            data: Some(data),
        })
    }
}

/// The dialect-group resources of the file, flattened in file order. Empty when
/// the file has no resource sections.
fn resources<'f>(m: &Module<'f>) -> Result<Vec<Resource<'f>>, TensorError> {
    let Some(off) = m.sections.iter().find(|s| s.id == SECTION_RESOURCE_OFFSET) else {
        return Ok(Vec::new());
    };
    let res = find_section(&m.sections, SECTION_RESOURCE, "Resource")?;
    let mut w = Walk {
        m,
        offsets: section_bytes(m.file, off),
        pos: 0,
        at: 0,
        start: res.data.start,
        len: res.data.end - res.data.start,
    };
    w.skip_externals()?;
    let mut out = Vec::new();
    while w.pos < w.offsets.len() {
        w.next("resource group dialect")?;
        w.group(Some(&mut out))?;
    }
    if w.at != w.len {
        return Err(TensorError::Malformed(
            "resource entries do not fill the section",
        ));
    }
    Ok(out)
}

/// `code, type ref`, then what `rest` reads; `None` if the entry is another
/// attribute.
fn header(b: &[u8]) -> Result<Option<(u64, u64, usize)>, TensorError> {
    let mut pos = 0;
    let code = varint(b, &mut pos, "attribute")?;
    if code != ATTR_DENSE_RESOURCE && code != ATTR_DENSE_TYPED {
        return Ok(None);
    }
    let ty = varint(b, &mut pos, "dense type ref")?;
    Ok(Some((code, ty, pos)))
}

/// The inline blob's range inside an attribute entry whose payload starts at `pos`.
fn inline_data(e: &AttrTypeEntry, b: &[u8], mut pos: usize) -> Result<Range<u64>, TensorError> {
    let len = varint(b, &mut pos, "dense blob length")?;
    let ends = usize::try_from(len).ok().and_then(|l| pos.checked_add(l));
    if ends != Some(b.len()) {
        return Err(TensorError::Malformed(
            "dense blob does not end its attribute",
        ));
    }
    Ok(e.data.start + pos as u64..e.data.end)
}

fn resource_data(
    b: &[u8],
    mut pos: usize,
    res: &[Resource<'_>],
) -> Result<(String, Range<u64>), TensorError> {
    let handle = varint(b, &mut pos, "resource handle")?;
    if pos != b.len() {
        return Err(TensorError::Malformed("bytes follow a resource handle"));
    }
    let r = usize::try_from(handle)
        .ok()
        .and_then(|h| res.get(h))
        .ok_or(TensorError::Malformed("resource handle out of range"))?;
    let data = r
        .data
        .clone()
        .ok_or(TensorError::Malformed("resource declared without data"))?;
    Ok((r.key.to_string(), data))
}

fn constant(
    m: &Module<'_>,
    res: &[Resource<'_>],
    attribute: usize,
    e: &AttrTypeEntry,
) -> Result<Option<BuiltinDenseConstant>, TensorError> {
    let b = entry_bytes(m.file, e);
    let Some((code, ty, pos)) = header(b)? else {
        return Ok(None);
    };
    let d = describe(m, ty).ok_or(TensorError::Unsupported { attribute })?;
    let (source, data) = if code == ATTR_DENSE_TYPED {
        (DenseSource::Elements, inline_data(e, b, pos)?)
    } else {
        let (key, data) = resource_data(b, pos, res)?;
        (DenseSource::Resource { key }, data)
    };
    Ok(Some(BuiltinDenseConstant {
        attribute,
        shape: d.shape,
        element_type_code: d.element.code,
        element_type: d.element.name,
        element_bytes: d.element.bytes,
        source,
        data,
    }))
}

/// One builtin `DenseArrayAttr` (`array<i32: 1, 2, 3>`): a flat array of one
/// element type, with no shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltinDenseArray {
    /// Index of the attribute among the file's attributes.
    pub attribute: usize,
    /// The builtin dialect's code for the element type, as in the file.
    pub element_type_code: u64,
    /// The element type's name when this crate knows it; `None` otherwise.
    pub element_type: Option<String>,
    /// Bytes per element for types whose width is a whole number of bytes;
    /// `None` otherwise.
    pub element_bytes: Option<u64>,
    /// `size`: the element count the file declares.
    pub count: u64,
    /// Absolute byte range of the data in the file, as stored.
    pub data: Range<u64>,
}

/// `DenseArrayAttr` fields after its code: `elementType`, `size`, then the blob.
fn array(
    m: &Module<'_>,
    attribute: usize,
    e: &AttrTypeEntry,
) -> Result<Option<BuiltinDenseArray>, TensorError> {
    let b = entry_bytes(m.file, e);
    let mut pos = 0;
    if varint(b, &mut pos, "attribute")? != ATTR_DENSE_ARRAY {
        return Ok(None);
    }
    let ty = varint(b, &mut pos, "dense array element type ref")?;
    let count = varint(b, &mut pos, "dense array size")?;
    let el = m
        .type_entry(ty)
        .filter(|t| m.is_ours(t))
        .and_then(|t| element(entry_bytes(m.file, t)))
        .ok_or(TensorError::Unsupported { attribute })?;
    Ok(Some(BuiltinDenseArray {
        attribute,
        element_type_code: el.code,
        element_type: el.name,
        element_bytes: el.bytes,
        count,
        data: inline_data(e, b, pos)?,
    }))
}

/// Read every builtin `DenseArrayAttr` in an MLIR bytecode file.
///
/// An array whose element type this crate cannot describe is an error, never
/// skipped. The element count is the file's `size`; the crate does not check
/// it against the byte length (an `i1` array, for one, is not whole bytes).
///
/// # Errors
///
/// [`TensorError`] when the container or an array entry cannot be read.
pub fn read_builtin_dense_arrays(file: &[u8]) -> Result<Vec<BuiltinDenseArray>, TensorError> {
    let Some(m) = Module::load(file, "builtin")? else {
        return Ok(Vec::new());
    };
    let attrs = m.entries.iter().filter(|e| e.kind == EntryKind::Attribute);
    let mut out = Vec::new();
    for (attribute, e) in attrs.enumerate() {
        if m.is_ours(e) {
            out.extend(array(&m, attribute, e)?);
        }
    }
    Ok(out)
}

/// One builtin `DenseStringElementsAttr` (`dense<["ab", "cde"]> : tensor<2x!tf.string>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltinDenseStrings {
    /// Index of the attribute among the file's attributes.
    pub attribute: usize,
    /// Dimensions as declared.
    pub shape: Vec<u64>,
    /// `true` when the file stores one string for every element.
    pub splat: bool,
    /// The strings as stored: one if `splat`, else one per element in file order.
    pub values: Vec<String>,
}

/// Element count of `shape`, or `None` on overflow.
fn element_count(shape: &[u64]) -> Option<u64> {
    shape.iter().try_fold(1u64, |n, d| n.checked_mul(*d))
}

/// The shape of the ranked tensor type `ty`; any other type is unsupported.
fn tensor_shape(m: &Module<'_>, attribute: usize, ty: u64) -> Result<Vec<u64>, TensorError> {
    let codes = (TYPE_RANKED_TENSOR, TYPE_RANKED_TENSOR_WITH_ENCODING);
    let t = m.type_entry(ty).filter(|t| m.is_ours(t));
    t.and_then(|t| ranked(entry_bytes(m.file, t), codes))
        .map(|r| r.shape)
        .ok_or(TensorError::Unsupported { attribute })
}

/// `n` string references from `b` at `pos`, which must end the entry.
fn string_refs(
    m: &Module<'_>,
    b: &[u8],
    mut pos: usize,
    n: u64,
) -> Result<Vec<String>, TensorError> {
    // Each reference takes at least one byte, so a count beyond the bytes left is a lie.
    let n = usize::try_from(n)
        .ok()
        .filter(|n| *n <= b.len() - pos)
        .ok_or(TensorError::Malformed("dense string count"))?;
    let values = (0..n)
        .map(|_| string(m, varint(b, &mut pos, "dense string ref")?).map(String::from))
        .collect::<Result<Vec<_>, _>>()?;
    if pos != b.len() {
        return Err(TensorError::Malformed("bytes follow dense strings"));
    }
    Ok(values)
}

/// How many string references the attribute holds: one if a splat, else one per element.
fn string_count(shape: &[u64], splat: bool) -> Result<u64, TensorError> {
    let n = if splat { Some(1) } else { element_count(shape) };
    n.ok_or(TensorError::Malformed("dense string count"))
}

/// `DenseStringElementsAttr` fields after its code: type, `isSplat`, string refs.
fn strings(
    m: &Module<'_>,
    attribute: usize,
    e: &AttrTypeEntry,
) -> Result<Option<BuiltinDenseStrings>, TensorError> {
    let b = entry_bytes(m.file, e);
    let mut pos = 0;
    if varint(b, &mut pos, "attribute")? != ATTR_DENSE_STRING {
        return Ok(None);
    }
    let ty = varint(b, &mut pos, "dense string type ref")?;
    let shape = tensor_shape(m, attribute, ty)?;
    let splat = varint(b, &mut pos, "dense string splat flag")? != 0;
    let values = string_refs(m, b, pos, string_count(&shape, splat)?)?;
    Ok(Some(BuiltinDenseStrings {
        attribute,
        shape,
        splat,
        values,
    }))
}

/// Read every builtin `DenseStringElementsAttr` in an MLIR bytecode file.
///
/// A type that is not a ranked tensor is an error, never skipped. The element
/// type (a dialect type such as `!tf.string`) is not reported.
///
/// # Errors
///
/// [`TensorError`] when the container or a string entry cannot be read.
pub fn read_builtin_dense_strings(file: &[u8]) -> Result<Vec<BuiltinDenseStrings>, TensorError> {
    let Some(m) = Module::load(file, "builtin")? else {
        return Ok(Vec::new());
    };
    let attrs = m.entries.iter().filter(|e| e.kind == EntryKind::Attribute);
    let mut out = Vec::new();
    for (attribute, e) in attrs.enumerate() {
        if m.is_ours(e) {
            out.extend(strings(&m, attribute, e)?);
        }
    }
    Ok(out)
}

/// One builtin `SparseElementsAttr` (`sparse<[[0, 1]], [1.5]> : tensor<4x4xf32>`):
/// the declared shape and two dense constants, returned as stored and never
/// scattered into a dense tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltinSparse {
    /// Index of the attribute among the file's attributes.
    pub attribute: usize,
    /// Dimensions of the whole tensor as declared.
    pub shape: Vec<u64>,
    /// The coordinates of the stored values (an integer tensor of shape `[n, rank]`).
    pub indices: BuiltinDenseConstant,
    /// The stored values, one per coordinate.
    pub values: BuiltinDenseConstant,
}

/// The dense constant that attribute reference `r` names.
fn dense_ref(
    m: &Module<'_>,
    res: &[Resource<'_>],
    attribute: usize,
    r: u64,
) -> Result<BuiltinDenseConstant, TensorError> {
    let i = usize::try_from(r).map_err(|_| TensorError::Malformed("sparse attribute ref"))?;
    let entries = m.entries.iter().filter(|e| e.kind == EntryKind::Attribute);
    let e = entries
        .clone()
        .nth(i)
        .filter(|e| m.is_ours(e))
        .ok_or(TensorError::Unsupported { attribute })?;
    constant(m, res, i, e)?.ok_or(TensorError::Unsupported { attribute })
}

/// `SparseElementsAttr` as `(type, indices, values)` references; `None` if
/// `b` is another attribute.
fn sparse_refs(b: &[u8]) -> Result<Option<(u64, u64, u64)>, TensorError> {
    let mut pos = 0;
    if varint(b, &mut pos, "attribute")? != ATTR_SPARSE {
        return Ok(None);
    }
    let ty = varint(b, &mut pos, "sparse type ref")?;
    let indices = varint(b, &mut pos, "sparse indices ref")?;
    let values = varint(b, &mut pos, "sparse values ref")?;
    if pos != b.len() {
        return Err(TensorError::Malformed("bytes follow a sparse attribute"));
    }
    Ok(Some((ty, indices, values)))
}

/// `SparseElementsAttr` fields after its code: type, indices, values.
fn sparse(
    m: &Module<'_>,
    res: &[Resource<'_>],
    attribute: usize,
    e: &AttrTypeEntry,
) -> Result<Option<BuiltinSparse>, TensorError> {
    let Some((ty, indices, values)) = sparse_refs(entry_bytes(m.file, e))? else {
        return Ok(None);
    };
    Ok(Some(BuiltinSparse {
        attribute,
        shape: tensor_shape(m, attribute, ty)?,
        indices: dense_ref(m, res, attribute, indices)?,
        values: dense_ref(m, res, attribute, values)?,
    }))
}

/// Read every builtin `SparseElementsAttr` in an MLIR bytecode file.
///
/// Its indices and values must be dense constants this crate can describe;
/// otherwise it is an error, never skipped.
///
/// # Errors
///
/// [`TensorError`] when the container or a sparse entry cannot be read.
pub fn read_builtin_sparse_elements(file: &[u8]) -> Result<Vec<BuiltinSparse>, TensorError> {
    let Some(m) = Module::load(file, "builtin")? else {
        return Ok(Vec::new());
    };
    let res = resources(&m)?;
    let attrs = m.entries.iter().filter(|e| e.kind == EntryKind::Attribute);
    let mut out = Vec::new();
    for (attribute, e) in attrs.enumerate() {
        if m.is_ours(e) {
            out.extend(sparse(&m, &res, attribute, e)?);
        }
    }
    Ok(out)
}

/// Read every builtin dense constant (inline `DenseTypedElementsAttr` and
/// `dense_resource`) in an MLIR bytecode file.
///
/// Attributes that are neither are not reported. One that cannot be described
/// (a dynamic or unranked type) is an error, never skipped.
///
/// # Errors
///
/// [`TensorError`] when the container or the sections it needs cannot be read.
pub fn read_builtin_dense_constants(file: &[u8]) -> Result<Vec<BuiltinDenseConstant>, TensorError> {
    let Some(m) = Module::load(file, "builtin")? else {
        return Ok(Vec::new());
    };
    let res = resources(&m)?;
    let attrs = m.entries.iter().filter(|e| e.kind == EntryKind::Attribute);
    let mut out = Vec::new();
    for (attribute, e) in attrs.enumerate() {
        if m.is_ours(e) {
            out.extend(constant(&m, &res, attribute, e)?);
        }
    }
    Ok(out)
}
