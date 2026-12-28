// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ModelProto` reading. Field numbers are `onnx.proto3`'s.
//!
//! Nothing is interpreted: tensor payloads and graph nodes are reported as
//! byte ranges of the input, and a field the file does not carry is `None`,
//! never a default.

use std::fmt;
use std::ops::Range;

use mlmf_core::DType;

use crate::encode::Dim;
use crate::scan::{Field, Fields, Scalar};

/// How many `TypeProto`s may be nested in one another. The reader recurses
/// once per level, so a file cannot be allowed to choose the number.
pub const MAX_TYPE_DEPTH: usize = 32;
/// `TensorProto.data_location` value that means the bytes live elsewhere.
const EXTERNAL: i64 = 1;
/// `TensorProto` fields that hold elements as typed, repeated values rather
/// than `raw_data`, with how each writes a value.
const TYPED_FIELDS: [(u64, Scalar, &str); 6] = [
    (4, Scalar::Fixed32, "TensorProto.float_data"),
    (5, Scalar::Varint, "TensorProto.int32_data"),
    (6, Scalar::Bytes, "TensorProto.string_data"),
    (7, Scalar::Varint, "TensorProto.int64_data"),
    (10, Scalar::Fixed64, "TensorProto.double_data"),
    (11, Scalar::Varint, "TensorProto.uint64_data"),
];

/// The ONNX element type code for each [`DType`], inverted: `None` for a code
/// this crate has no [`DType`] for (including `STRING`, `UNDEFINED`, and the
/// 4-bit and other newer types).
#[must_use]
pub fn dtype_of_onnx(code: i32) -> Option<DType> {
    Some(match code {
        1 => DType::F32,
        2 => DType::U8,
        3 => DType::I8,
        4 => DType::U16,
        5 => DType::I16,
        6 => DType::I32,
        7 => DType::I64,
        9 => DType::Bool,
        10 => DType::F16,
        11 => DType::F64,
        12 => DType::U32,
        13 => DType::U64,
        14 => DType::C64,
        15 => DType::C128,
        16 => DType::BF16,
        17 => DType::F8E4M3,
        19 => DType::F8E5M2,
        _ => return None,
    })
}

/// Where a tensor's elements are.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TensorData {
    /// `raw_data`: little-endian element bytes, as a range of the input.
    Raw(Range<usize>),
    /// `data_location = EXTERNAL`: the bytes are in another file, described
    /// by the `external_data` key/value entries (`location`, `offset`,
    /// `length`, `checksum`), in file order.
    External(Vec<(String, String)>),
    /// The elements are in the typed repeated fields (`float_data` and the
    /// like): one entry per occurrence, in file order. They are not decoded:
    /// that is a conversion.
    Typed(Vec<TypedValues>),
    /// The tensor carries no element data (a zero-element tensor, or one
    /// whose writer left it out).
    Absent,
}

/// One occurrence of a typed element field of a `TensorProto`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TypedValues {
    /// The `TensorProto` field number: `float_data` (4), `int32_data` (5),
    /// `string_data` (6), `int64_data` (7), `double_data` (10) or
    /// `uint64_data` (11).
    pub field: u64,
    /// The stored bytes, as a range of the input. For `string_data` it is one
    /// element. For the others it is a packed run or a single value, so the
    /// ranges of one field, joined in order, are that field's values back to
    /// back: little-endian for `float_data` and `double_data`, varints for the
    /// integer fields. The bytes are not checked.
    pub bytes: Range<usize>,
}

/// A graph initializer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxTensor {
    /// `name`; `None` if the file has none.
    pub name: Option<String>,
    /// `data_type`, as written; `None` if absent.
    pub data_type: Option<i32>,
    /// The [`DType`] for `data_type`, if this crate has one.
    pub dtype: Option<DType>,
    /// `dims`, as written (a negative value is not rejected).
    pub dims: Vec<i64>,
    /// Where the elements are.
    pub data: TensorData,
    /// `segment` (`TensorProto.Segment`), as a range of the input.
    pub segment: Option<Range<usize>>,
    /// `doc_string`; `None` if the file has none.
    pub doc_string: Option<String>,
    /// `metadata_props`, in file order.
    pub metadata: Vec<(String, String)>,
}

/// Which `TypeProto.value` arm a file's type holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeKind {
    /// `tensor_type` (1).
    Tensor,
    /// `sequence_type` (4).
    Sequence,
    /// `map_type` (5).
    Map,
    /// `optional_type` (9).
    Optional,
    /// `sparse_tensor_type` (8).
    SparseTensor,
    /// `opaque_type` (7).
    Opaque,
}

/// A `TypeProto` found inside another one.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ParsedType {
    /// Which arm it holds; `None` if it holds none.
    pub kind: Option<TypeKind>,
    /// The `elem_type` code of a `tensor_type` arm, as written.
    pub elem_type: Option<i32>,
    /// The shape of a `tensor_type` arm; `None` if the file has none.
    pub shape: Option<Shape>,
    /// One entry per dimension of `shape`, as in [`ParsedValue`].
    pub dim_denotations: Option<Vec<Option<String>>>,
    /// What any other arm declares.
    pub contents: Option<TypeContents>,
    /// `TypeProto.denotation`; `None` if the file has none.
    pub denotation: Option<String>,
}

/// What a non-tensor `TypeProto` arm declares. Every `None` means the file
/// does not write that field.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TypeContents {
    /// `sequence_type`: the element type (1).
    Sequence(Option<Box<ParsedType>>),
    /// `optional_type`: the element type (1).
    Optional(Option<Box<ParsedType>>),
    /// `map_type`.
    Map {
        /// `key_type` (1), an element type code.
        key_type: Option<i32>,
        /// `value_type` (2).
        value_type: Option<Box<ParsedType>>,
    },
    /// `sparse_tensor_type`.
    SparseTensor {
        /// `elem_type` (1), as written.
        elem_type: Option<i32>,
        /// `shape` (2).
        shape: Option<Shape>,
        /// One entry per dimension of `shape`.
        dim_denotations: Option<Vec<Option<String>>>,
    },
    /// `opaque_type`.
    Opaque {
        /// `domain` (1).
        domain: Option<String>,
        /// `name` (2).
        name: Option<String>,
    },
}

/// A graph input, output or value-info entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedValue {
    /// `name`; `None` if the file has none.
    pub name: Option<String>,
    /// The tensor `elem_type` code, as written.
    pub elem_type: Option<i32>,
    /// The [`DType`] for `elem_type`, if this crate has one.
    pub dtype: Option<DType>,
    /// The tensor shape. `None`: no shape in the file. A dimension with
    /// neither `dim_value` nor `dim_param` is `None` inside the vector.
    pub shape: Option<Shape>,
    /// `TensorShapeProto.Dimension.denotation` (3) per dimension, in the order
    /// of `shape` and the same length; `None` when `shape` is `None`, and
    /// `None` inside the vector for a dimension that carries none.
    pub dim_denotations: Option<Vec<Option<String>>>,
    /// Which `TypeProto` arm the file holds; `None` if it has no type.
    pub type_kind: Option<TypeKind>,
    /// The message of any arm but `tensor_type`, as a range of the input;
    /// never interpreted. `None` for a tensor or when there is no type.
    pub type_body: Option<Range<usize>>,
    /// What the arm in `type_body` declares; `None` when `type_body` is.
    pub type_contents: Option<TypeContents>,
    /// `TypeProto.denotation`; `None` if the file has none.
    pub type_denotation: Option<String>,
    /// `doc_string`; `None` if the file has none.
    pub doc_string: Option<String>,
    /// `metadata_props`, in file order.
    pub metadata: Vec<(String, String)>,
}

/// An `opset_import` entry as the file has it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedOpset {
    /// `domain`; `None` if the entry has none (the empty string, the default
    /// ONNX domain, is what the specification says an absent domain means).
    pub domain: Option<String>,
    /// `version`; `None` if the entry has none.
    pub version: Option<i64>,
}

/// A `TensorAnnotation` (`GraphProto.quantization_annotation`) as the file
/// has it: which tensor, and the names of the tensors that hold its
/// quantization parameters. Nothing here says how to use them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAnnotation {
    /// `tensor_name`; `None` if the entry has none.
    pub tensor_name: Option<String>,
    /// `quant_parameter_tensor_names`: (key, value) pairs in file order.
    pub parameters: Vec<(String, String)>,
}

/// A `SparseTensorProto` (`GraphProto.sparse_initializer`) as the file has
/// it. The values and indices are ordinary tensors, reported with byte
/// ranges; nothing is densified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSparse {
    /// `dims`: the dense shape the file declares.
    pub dims: Vec<i64>,
    /// `values`; `None` if the file has none.
    pub values: Option<OnnxTensor>,
    /// `indices`; `None` if the file has none.
    pub indices: Option<OnnxTensor>,
}

/// A `FunctionProto` (`ModelProto.functions`) as the file has it: its
/// declared name, interface and opsets, and its nodes as byte ranges. Nothing
/// says what the function computes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFunction {
    /// `name`; `None` if the file has none.
    pub name: Option<String>,
    /// `domain`; `None` if the file has none.
    pub domain: Option<String>,
    /// `doc_string`; `None` if the file has none.
    pub doc_string: Option<String>,
    /// `input` names, in file order.
    pub inputs: Vec<String>,
    /// `output` names, in file order.
    pub outputs: Vec<String>,
    /// Each `NodeProto`, as a range of the input.
    pub nodes: Vec<Range<usize>>,
    /// `opset_import` entries.
    pub opset_imports: Vec<ParsedOpset>,
    /// `overload`; `None` if the file has none.
    pub overload: Option<String>,
    /// `attribute` names, in file order.
    pub attributes: Vec<String>,
    /// Each `attribute_proto` (`AttributeProto`), as a range of the input.
    pub attribute_protos: Vec<Range<usize>>,
    /// `value_info` entries, in file order.
    pub value_info: Vec<ParsedValue>,
    /// `metadata_props`, in file order.
    pub metadata: Vec<(String, String)>,
}

/// A model file, read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxFile {
    /// `ir_version`.
    pub ir_version: Option<i64>,
    /// `producer_name`.
    pub producer_name: Option<String>,
    /// `producer_version`.
    pub producer_version: Option<String>,
    /// `model_version`.
    pub model_version: Option<i64>,
    /// `doc_string`.
    pub doc_string: Option<String>,
    /// `opset_import`s, in file order.
    pub opset_imports: Vec<ParsedOpset>,
    /// `metadata_props`, in file order.
    pub metadata: Vec<(String, String)>,
    /// The graph's `name`; `None` if there is no graph or it has no name.
    pub graph_name: Option<String>,
    /// Each `NodeProto`, as a range of the input.
    pub nodes: Vec<Range<usize>>,
    /// `GraphProto.doc_string`; `None` if the graph has none.
    pub graph_doc_string: Option<String>,
    /// `ModelProto.functions`, in file order.
    pub functions: Vec<ParsedFunction>,
    /// Each `ModelProto.training_info` message, as a range of the input.
    pub training_info: Vec<Range<usize>>,
    /// `ModelProto.domain`, the reverse-DNS name of the model's producer domain.
    pub domain: Option<String>,
    /// Each `ModelProto.configuration` (`DeviceConfigurationProto`), as a range of the input.
    pub configuration: Vec<Range<usize>>,
    /// `GraphProto.metadata_props`, in file order.
    pub graph_metadata: Vec<(String, String)>,
    /// `GraphProto.quantization_annotation` entries, in file order.
    pub quantization_annotations: Vec<ParsedAnnotation>,
    /// `GraphProto.sparse_initializer` entries, in file order.
    pub sparse_initializers: Vec<ParsedSparse>,
    /// `GraphProto.value_info` entries: the types and shapes a producer
    /// recorded for intermediate values, as written.
    pub value_info: Vec<ParsedValue>,
    /// Weights, in file order.
    pub initializers: Vec<OnnxTensor>,
    /// Graph inputs.
    pub inputs: Vec<ParsedValue>,
    /// Graph outputs.
    pub outputs: Vec<ParsedValue>,
}

/// Why a file cannot be read.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseError {
    /// The input ends inside a field.
    Truncated {
        /// Offset where more bytes were needed.
        offset: usize,
    },
    /// A varint runs past ten bytes.
    BadVarint {
        /// Offset of the varint.
        offset: usize,
    },
    /// A wire type this reader does not handle (groups, or 6 and 7).
    BadWireType {
        /// Offset of the tag.
        offset: usize,
        /// The wire type.
        wire_type: u64,
    },
    /// A field number of zero.
    BadField {
        /// Offset of the tag.
        offset: usize,
    },
    /// A known field arrived with the wrong wire type.
    WrongType {
        /// The message and field, for example `TensorProto.dims`.
        field: &'static str,
        /// Offset of the tag.
        offset: usize,
    },
    /// `TypeProto`s are nested more than [`MAX_TYPE_DEPTH`] deep.
    TypeTooDeep {
        /// Offset of the type that is one too deep.
        offset: usize,
    },
    /// A string field is not UTF-8.
    NotUtf8 {
        /// The message and field.
        field: &'static str,
        /// Offset of the field's bytes.
        offset: usize,
    },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TypeTooDeep { offset } => {
                write!(f, "type at {offset} is nested over {MAX_TYPE_DEPTH} deep")
            }
            Self::Truncated { offset } => write!(f, "input ends inside a field at {offset}"),
            Self::BadVarint { offset } => write!(f, "varint at {offset} is longer than 10 bytes"),
            Self::BadWireType { offset, wire_type } => {
                write!(f, "unsupported wire type {wire_type} at {offset}")
            }
            Self::BadField { offset } => write!(f, "field number 0 at {offset}"),
            Self::WrongType { field, offset } => {
                write!(f, "{field} at {offset} has the wrong wire type")
            }
            Self::NotUtf8 { field, offset } => write!(f, "{field} at {offset} is not UTF-8"),
        }
    }
}

impl std::error::Error for ParseError {}

type Res<T> = Result<T, ParseError>;
/// A shape: `None` inside is a dimension with neither value nor name.
type Shape = Vec<Option<Dim>>;

fn string(f: &Field<'_>, field: &'static str) -> Res<String> {
    let (b, at) = f.bytes(field)?;
    String::from_utf8(b.to_vec()).map_err(|_| ParseError::NotUtf8 { field, offset: at })
}

fn pair(body: &[u8], base: usize, what: &'static str, k: u64, v: u64) -> Res<(String, String)> {
    let (mut key, mut val) = (String::new(), String::new());
    for f in Fields::new(body, base) {
        let f = f?;
        match f.number {
            n if n == k => key = string(&f, what)?,
            n if n == v => val = string(&f, what)?,
            _ => {}
        }
    }
    Ok((key, val))
}

/// One `Dimension`: its size or symbol, and `denotation` (3).
fn dim(body: &[u8], base: usize) -> Res<(Option<Dim>, Option<String>)> {
    let (mut size, mut denotation) = (None, None);
    walk(body, base, |f| {
        if f.number == 3 {
            denotation = Some(string(f, "TensorShapeProto.Dimension.denotation")?);
        } else if let Some(d) = dim_size(f)? {
            size = Some(d);
        }
        Ok(())
    })?;
    Ok((size, denotation))
}

/// `dim_value` (1) or `dim_param` (2); `None` for any other field.
fn dim_size(f: &Field<'_>) -> Res<Option<Dim>> {
    Ok(match f.number {
        1 => Some(Dim::Value(f.int("TensorShapeProto.Dimension.dim_value")?)),
        2 => Some(Dim::Param(string(
            f,
            "TensorShapeProto.Dimension.dim_param",
        )?)),
        _ => None,
    })
}

/// A `TensorShapeProto`: the dimensions and each one's denotation.
fn shape(body: &[u8], base: usize) -> Res<(Shape, Vec<Option<String>>)> {
    let (mut dims, mut denotations) = (Vec::new(), Vec::new());
    for f in Fields::new(body, base) {
        let f = f?;
        if f.number == 1 {
            let (b, at) = f.bytes("TensorShapeProto.dim")?;
            let (d, n) = dim(b, at)?;
            dims.push(d);
            denotations.push(n);
        }
    }
    Ok((dims, denotations))
}

/// What a `TypeProto.Tensor` holds.
#[derive(Default)]
struct TensorTy {
    elem: Option<i32>,
    shape: Option<Shape>,
    denotations: Option<Vec<Option<String>>>,
}

/// `elem_type` (1) and `shape` (2), as `TypeProto.Tensor` and
/// `TypeProto.SparseTensor` both hold them.
fn tensor_type(body: &[u8], base: usize, names: [&'static str; 2]) -> Res<TensorTy> {
    let mut out = TensorTy::default();
    for f in Fields::new(body, base) {
        let f = f?;
        match f.number {
            1 => out.elem = Some(narrow(f.int(names[0])?)),
            2 => {
                let (b, at) = f.bytes(names[1])?;
                let (dims, denotations) = shape(b, at)?;
                (out.shape, out.denotations) = (Some(dims), Some(denotations));
            }
            _ => {}
        }
    }
    Ok(out)
}

/// A code outside `i32` can match no `DType`; keep it distinguishable.
fn narrow(v: i64) -> i32 {
    i32::try_from(v).unwrap_or(i32::MIN)
}

/// Call `each` on every field of the message at `body`.
fn walk(body: &[u8], base: usize, mut each: impl FnMut(&Field<'_>) -> Res<()>) -> Res<()> {
    for f in Fields::new(body, base) {
        each(&f?)?;
    }
    Ok(())
}

/// The `TypeProto.value` arm a field number names.
const fn type_kind_of(number: u64) -> Option<TypeKind> {
    match number {
        1 => Some(TypeKind::Tensor),
        4 => Some(TypeKind::Sequence),
        5 => Some(TypeKind::Map),
        7 => Some(TypeKind::Opaque),
        8 => Some(TypeKind::SparseTensor),
        9 => Some(TypeKind::Optional),
        _ => None,
    }
}

/// A `TypeProto` being read, and where its non-tensor arm is.
#[derive(Default)]
struct TypeRead {
    ty: ParsedType,
    body: Option<Range<usize>>,
}

/// Read the `TypeProto` at `body` into `out`, `depth` levels down.
fn type_proto(body: &[u8], base: usize, depth: usize, out: &mut TypeRead) -> Res<()> {
    if depth >= MAX_TYPE_DEPTH {
        return Err(ParseError::TypeTooDeep { offset: base });
    }
    walk(body, base, |t| type_field(out, depth, t))
}

/// One `TypeProto` field: an arm, or `denotation` (6).
fn type_field(out: &mut TypeRead, depth: usize, t: &Field<'_>) -> Res<()> {
    match type_kind_of(t.number) {
        Some(kind) => type_arm(out, kind, depth, t),
        None if t.number == 6 => {
            out.ty.denotation = Some(string(t, "TypeProto.denotation")?);
            Ok(())
        }
        None => Ok(()),
    }
}

/// A `TypeProto.value` arm. `value` is a `oneof`, so an arm also clears what
/// another arm left.
fn type_arm(out: &mut TypeRead, kind: TypeKind, depth: usize, t: &Field<'_>) -> Res<()> {
    let (b, at) = t.bytes("TypeProto.value")?;
    out.ty = ParsedType {
        kind: Some(kind),
        denotation: out.ty.denotation.take(),
        ..ParsedType::default()
    };
    out.body = None;
    if kind == TypeKind::Tensor {
        let names = ["TypeProto.Tensor.elem_type", "TypeProto.Tensor.shape"];
        let t = tensor_type(b, at, names)?;
        (out.ty.elem_type, out.ty.shape, out.ty.dim_denotations) = (t.elem, t.shape, t.denotations);
    } else {
        out.body = Some(t.span("TypeProto.value")?);
        out.ty.contents = Some(contents(kind, b, at, depth)?);
    }
    Ok(())
}

/// The message of a non-tensor arm.
fn contents(kind: TypeKind, b: &[u8], at: usize, depth: usize) -> Res<TypeContents> {
    Ok(match kind {
        TypeKind::Sequence => TypeContents::Sequence(element(b, at, depth)?),
        TypeKind::Optional => TypeContents::Optional(element(b, at, depth)?),
        TypeKind::Map => map_type(b, at, depth)?,
        TypeKind::Opaque => opaque_type(b, at)?,
        TypeKind::SparseTensor | TypeKind::Tensor => sparse_type(b, at)?,
    })
}

/// A `TypeProto` held by another one.
fn nested(f: &Field<'_>, name: &'static str, depth: usize) -> Res<Option<Box<ParsedType>>> {
    let (b, at) = f.bytes(name)?;
    let mut inner = TypeRead::default();
    type_proto(b, at, depth + 1, &mut inner)?;
    Ok(Some(Box::new(inner.ty)))
}

/// `TypeProto.Sequence` or `TypeProto.Optional`: `elem_type` (1).
fn element(body: &[u8], base: usize, depth: usize) -> Res<Option<Box<ParsedType>>> {
    let mut out = None;
    walk(body, base, |f| {
        if f.number == 1 {
            out = nested(f, "TypeProto elem_type", depth)?;
        }
        Ok(())
    })?;
    Ok(out)
}

/// `TypeProto.Map`: `key_type` (1) and `value_type` (2).
fn map_type(body: &[u8], base: usize, depth: usize) -> Res<TypeContents> {
    let (mut key_type, mut value_type) = (None, None);
    walk(body, base, |f| {
        match f.number {
            1 => key_type = Some(narrow(f.int("TypeProto.Map.key_type")?)),
            2 => value_type = nested(f, "TypeProto.Map.value_type", depth)?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(TypeContents::Map {
        key_type,
        value_type,
    })
}

/// `TypeProto.Opaque`: `domain` (1) and `name` (2).
fn opaque_type(body: &[u8], base: usize) -> Res<TypeContents> {
    let (mut domain, mut name) = (None, None);
    walk(body, base, |f| {
        match f.number {
            1 => domain = Some(string(f, "TypeProto.Opaque.domain")?),
            2 => name = Some(string(f, "TypeProto.Opaque.name")?),
            _ => {}
        }
        Ok(())
    })?;
    Ok(TypeContents::Opaque { domain, name })
}

/// `TypeProto.SparseTensor`.
fn sparse_type(body: &[u8], base: usize) -> Res<TypeContents> {
    let names = [
        "TypeProto.SparseTensor.elem_type",
        "TypeProto.SparseTensor.shape",
    ];
    let t = tensor_type(body, base, names)?;
    Ok(TypeContents::SparseTensor {
        elem_type: t.elem,
        shape: t.shape,
        dim_denotations: t.denotations,
    })
}

/// `ValueInfoProto` `doc_string` (3) and `metadata_props` (4).
fn value_notes(out: &mut ParsedValue, f: &Field<'_>) -> Res<()> {
    match f.number {
        3 => out.doc_string = Some(string(f, "ValueInfoProto.doc_string")?),
        4 => {
            let (b, at) = f.bytes("ValueInfoProto.metadata_props")?;
            out.metadata
                .push(pair(b, at, "StringStringEntryProto", 1, 2)?);
        }
        _ => {}
    }
    Ok(())
}

/// Move what was read of a value's type into it.
fn take_type(out: &mut ParsedValue, read: TypeRead) {
    let t = read.ty;
    (out.type_kind, out.type_body, out.type_contents) = (t.kind, read.body, t.contents);
    (out.elem_type, out.shape, out.dim_denotations) = (t.elem_type, t.shape, t.dim_denotations);
    out.type_denotation = t.denotation;
}

fn value_info(body: &[u8], base: usize) -> Res<ParsedValue> {
    let mut out = ParsedValue {
        name: None,
        elem_type: None,
        dtype: None,
        shape: None,
        type_kind: None,
        type_body: None,
        type_contents: None,
        dim_denotations: None,
        type_denotation: None,
        doc_string: None,
        metadata: Vec::new(),
    };
    let mut ty = TypeRead::default();
    walk(body, base, |f| {
        value_notes(&mut out, f)?;
        match f.number {
            1 => {
                out.name = Some(string(f, "ValueInfoProto.name")?);
                Ok(())
            }
            2 => {
                let (b, at) = f.bytes("ValueInfoProto.type")?;
                type_proto(b, at, 0, &mut ty)
            }
            _ => Ok(()),
        }
    })?;
    take_type(&mut out, ty);
    out.dtype = out.elem_type.and_then(dtype_of_onnx);
    Ok(out)
}

/// What `TensorProto` fields say about the elements, collected in one pass.
struct TensorFields {
    raw: Option<Range<usize>>,
    typed: Vec<TypedValues>,
    external: Vec<(String, String)>,
    location: Option<i64>,
}

/// `dims` (1), `data_type` (2) and `name` (8).
fn tensor_identity(t: &mut OnnxTensor, f: &Field<'_>) -> Res<()> {
    match f.number {
        1 => f.ints("TensorProto.dims", &mut t.dims),
        2 => {
            t.data_type = Some(narrow(f.int("TensorProto.data_type")?));
            Ok(())
        }
        8 => {
            t.name = Some(string(f, "TensorProto.name")?);
            Ok(())
        }
        _ => Ok(()),
    }
}

/// `segment` (3), `doc_string` (12) and `metadata_props` (16).
fn tensor_notes(t: &mut OnnxTensor, f: &Field<'_>) -> Res<()> {
    match f.number {
        3 => t.segment = Some(f.span("TensorProto.segment")?),
        12 => t.doc_string = Some(string(f, "TensorProto.doc_string")?),
        16 => {
            let (b, at) = f.bytes("TensorProto.metadata_props")?;
            t.metadata
                .push(pair(b, at, "StringStringEntryProto", 1, 2)?);
        }
        _ => {}
    }
    Ok(())
}

/// `raw_data` (9), `external_data` (13), `data_location` (14) and the typed
/// element fields.
fn tensor_data(x: &mut TensorFields, f: &Field<'_>) -> Res<()> {
    match f.number {
        9 => x.raw = Some(f.span("TensorProto.raw_data")?),
        13 => {
            let (b, at) = f.bytes("TensorProto.external_data")?;
            x.external
                .push(pair(b, at, "StringStringEntryProto", 1, 2)?);
        }
        14 => x.location = Some(f.int("TensorProto.data_location")?),
        _ => typed_values(&mut x.typed, f)?,
    }
    Ok(())
}

/// Keep where `f`'s values are, if it is one of [`TYPED_FIELDS`].
fn typed_values(out: &mut Vec<TypedValues>, f: &Field<'_>) -> Res<()> {
    if let Some((field, of, name)) = TYPED_FIELDS.iter().find(|t| t.0 == f.number) {
        out.push(TypedValues {
            field: *field,
            bytes: f.values(*of, name)?,
        });
    }
    Ok(())
}

/// External data wins over a stray `raw_data`; then raw; then typed.
fn data_of(x: TensorFields) -> TensorData {
    match (x.location, x.raw) {
        (Some(EXTERNAL), _) => TensorData::External(x.external),
        (_, Some(r)) => TensorData::Raw(r),
        _ if x.typed.is_empty() => TensorData::Absent,
        _ => TensorData::Typed(x.typed),
    }
}

fn tensor(body: &[u8], base: usize) -> Res<OnnxTensor> {
    let mut t = OnnxTensor {
        name: None,
        data_type: None,
        dtype: None,
        dims: Vec::new(),
        data: TensorData::Absent,
        segment: None,
        doc_string: None,
        metadata: Vec::new(),
    };
    let mut x = TensorFields {
        raw: None,
        typed: Vec::new(),
        external: Vec::new(),
        location: None,
    };
    walk(body, base, |f| {
        tensor_identity(&mut t, f)?;
        tensor_notes(&mut t, f)?;
        tensor_data(&mut x, f)
    })?;
    t.dtype = t.data_type.and_then(dtype_of_onnx);
    t.data = data_of(x);
    Ok(t)
}

fn opset(body: &[u8], base: usize) -> Res<ParsedOpset> {
    let mut out = ParsedOpset {
        domain: None,
        version: None,
    };
    walk(body, base, |f| {
        match f.number {
            1 => out.domain = Some(string(f, "OperatorSetIdProto.domain")?),
            2 => out.version = Some(f.int("OperatorSetIdProto.version")?),
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

struct Graph {
    annotations: Vec<ParsedAnnotation>,
    sparse: Vec<ParsedSparse>,
    name: Option<String>,
    doc_string: Option<String>,
    value_info: Vec<ParsedValue>,
    metadata: Vec<(String, String)>,
    nodes: Vec<Range<usize>>,
    initializers: Vec<OnnxTensor>,
    inputs: Vec<ParsedValue>,
    outputs: Vec<ParsedValue>,
}

/// `node` (1), `name` (2) and `doc_string` (10).
fn graph_head(g: &mut Graph, f: &Field<'_>) -> Res<()> {
    match f.number {
        1 => g.nodes.push(f.span("GraphProto.node")?),
        2 => g.name = Some(string(f, "GraphProto.name")?),
        10 => g.doc_string = Some(string(f, "GraphProto.doc_string")?),
        _ => {}
    }
    Ok(())
}

/// `metadata_props` (16).
fn graph_props(g: &mut Graph, f: &Field<'_>) -> Res<()> {
    if f.number == 16 {
        let (b, at) = f.bytes("GraphProto.metadata_props")?;
        g.metadata
            .push(pair(b, at, "StringStringEntryProto", 1, 2)?);
    }
    Ok(())
}

/// `initializer` (5), `input` (11), `output` (12), `value_info` (13),
/// `quantization_annotation` (14) and `sparse_initializer` (15).
fn graph_lists(g: &mut Graph, f: &Field<'_>) -> Res<()> {
    match f.number {
        5 => {
            let (b, at) = f.bytes("GraphProto.initializer")?;
            g.initializers.push(tensor(b, at)?);
        }
        11 => {
            let (b, at) = f.bytes("GraphProto.input")?;
            g.inputs.push(value_info(b, at)?);
        }
        12 => {
            let (b, at) = f.bytes("GraphProto.output")?;
            g.outputs.push(value_info(b, at)?);
        }
        13 => {
            let (b, at) = f.bytes("GraphProto.value_info")?;
            g.value_info.push(value_info(b, at)?);
        }
        14 => {
            let (b, at) = f.bytes("GraphProto.quantization_annotation")?;
            g.annotations.push(annotation(b, at)?);
        }
        15 => {
            let (b, at) = f.bytes("GraphProto.sparse_initializer")?;
            g.sparse.push(sparse(b, at)?);
        }
        _ => {}
    }
    Ok(())
}

/// `TensorAnnotation`: `tensor_name` (1) and `quant_parameter_tensor_names` (2).
fn annotation(body: &[u8], base: usize) -> Res<ParsedAnnotation> {
    let mut out = ParsedAnnotation {
        tensor_name: None,
        parameters: Vec::new(),
    };
    walk(body, base, |f| {
        match f.number {
            1 => out.tensor_name = Some(string(f, "TensorAnnotation.tensor_name")?),
            2 => {
                let (b, at) = f.bytes("TensorAnnotation.quant_parameter_tensor_names")?;
                out.parameters
                    .push(pair(b, at, "StringStringEntryProto", 1, 2)?);
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok(out)
}

/// `SparseTensorProto` `values` (1) and `indices` (2).
fn sparse_part(out: &mut ParsedSparse, f: &Field<'_>) -> Res<()> {
    let (slot, what) = match f.number {
        1 => (&mut out.values, "SparseTensorProto.values"),
        2 => (&mut out.indices, "SparseTensorProto.indices"),
        _ => return Ok(()),
    };
    let (b, at) = f.bytes(what)?;
    *slot = Some(tensor(b, at)?);
    Ok(())
}

/// `SparseTensorProto`: `values` (1), `indices` (2) and `dims` (3).
fn sparse(body: &[u8], base: usize) -> Res<ParsedSparse> {
    let mut out = ParsedSparse {
        dims: Vec::new(),
        values: None,
        indices: None,
    };
    walk(body, base, |f| {
        sparse_part(&mut out, f)?;
        if f.number == 3 {
            f.ints("SparseTensorProto.dims", &mut out.dims)?;
        }
        Ok(())
    })?;
    Ok(out)
}

fn graph(body: &[u8], base: usize) -> Res<Graph> {
    let mut g = Graph {
        annotations: Vec::new(),
        sparse: Vec::new(),
        name: None,
        doc_string: None,
        value_info: Vec::new(),
        metadata: Vec::new(),
        nodes: Vec::new(),
        initializers: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    walk(body, base, |f| {
        graph_head(&mut g, f)?;
        graph_props(&mut g, f)?;
        graph_lists(&mut g, f)
    })?;
    Ok(g)
}

/// `ir_version` (1), `producer_name` (2), `producer_version` (3),
/// `model_version` (5) and `doc_string` (6).
fn model_head(m: &mut OnnxFile, f: &Field<'_>) -> Res<()> {
    match f.number {
        1 => m.ir_version = Some(f.int("ModelProto.ir_version")?),
        2 => m.producer_name = Some(string(f, "ModelProto.producer_name")?),
        3 => m.producer_version = Some(string(f, "ModelProto.producer_version")?),
        5 => m.model_version = Some(f.int("ModelProto.model_version")?),
        6 => m.doc_string = Some(string(f, "ModelProto.doc_string")?),
        _ => {}
    }
    Ok(())
}

/// `FunctionProto` `name` (1), `doc_string` (8) and `domain` (10).
fn function_text(out: &mut ParsedFunction, f: &Field<'_>) -> Res<()> {
    match f.number {
        1 => out.name = Some(string(f, "FunctionProto.name")?),
        8 => out.doc_string = Some(string(f, "FunctionProto.doc_string")?),
        10 => out.domain = Some(string(f, "FunctionProto.domain")?),
        _ => {}
    }
    Ok(())
}

/// `FunctionProto` `input` (4) and `output` (5).
fn function_names(out: &mut ParsedFunction, f: &Field<'_>) -> Res<()> {
    match f.number {
        4 => out.inputs.push(string(f, "FunctionProto.input")?),
        5 => out.outputs.push(string(f, "FunctionProto.output")?),
        _ => {}
    }
    Ok(())
}

/// `FunctionProto` `attribute` (6) and `attribute_proto` (11).
fn function_attrs(out: &mut ParsedFunction, f: &Field<'_>) -> Res<()> {
    match f.number {
        6 => out.attributes.push(string(f, "FunctionProto.attribute")?),
        11 => out
            .attribute_protos
            .push(f.span("FunctionProto.attribute_proto")?),
        _ => {}
    }
    Ok(())
}

/// `FunctionProto` `value_info` (12) and `overload` (13).
fn function_props(out: &mut ParsedFunction, f: &Field<'_>) -> Res<()> {
    match f.number {
        12 => {
            let (b, at) = f.bytes("FunctionProto.value_info")?;
            out.value_info.push(value_info(b, at)?);
        }
        13 => out.overload = Some(string(f, "FunctionProto.overload")?),
        _ => {}
    }
    Ok(())
}

/// `FunctionProto` `metadata_props` (14).
fn function_metadata(out: &mut ParsedFunction, f: &Field<'_>) -> Res<()> {
    if f.number == 14 {
        let (b, at) = f.bytes("FunctionProto.metadata_props")?;
        out.metadata
            .push(pair(b, at, "StringStringEntryProto", 1, 2)?);
    }
    Ok(())
}

/// `FunctionProto` `node` (7) and `opset_import` (9).
fn function_body(out: &mut ParsedFunction, f: &Field<'_>) -> Res<()> {
    match f.number {
        7 => out.nodes.push(f.span("FunctionProto.node")?),
        9 => {
            let (b, at) = f.bytes("FunctionProto.opset_import")?;
            out.opset_imports.push(opset(b, at)?);
        }
        _ => {}
    }
    Ok(())
}

/// `FunctionProto`, read field by field.
fn function(body: &[u8], base: usize) -> Res<ParsedFunction> {
    let mut out = ParsedFunction {
        name: None,
        domain: None,
        doc_string: None,
        inputs: Vec::new(),
        outputs: Vec::new(),
        nodes: Vec::new(),
        opset_imports: Vec::new(),
        overload: None,
        attributes: Vec::new(),
        attribute_protos: Vec::new(),
        value_info: Vec::new(),
        metadata: Vec::new(),
    };
    walk(body, base, |f| {
        function_text(&mut out, f)?;
        function_names(&mut out, f)?;
        function_body(&mut out, f)?;
        function_attrs(&mut out, f)?;
        function_props(&mut out, f)?;
        function_metadata(&mut out, f)
    })?;
    Ok(out)
}

/// `domain` (4), `training_info` (20), `functions` (25) and `configuration` (26).
fn model_extras(m: &mut OnnxFile, f: &Field<'_>) -> Res<()> {
    match f.number {
        4 => m.domain = Some(string(f, "ModelProto.domain")?),
        20 => m.training_info.push(f.span("ModelProto.training_info")?),
        26 => m.configuration.push(f.span("ModelProto.configuration")?),
        25 => {
            let (b, at) = f.bytes("ModelProto.functions")?;
            m.functions.push(function(b, at)?);
        }
        _ => {}
    }
    Ok(())
}

/// Move what the graph read into the model.
fn take_graph(m: &mut OnnxFile, g: Graph) {
    (m.graph_name, m.nodes) = (g.name, g.nodes);
    (m.graph_doc_string, m.value_info) = (g.doc_string, g.value_info);
    (m.quantization_annotations, m.sparse_initializers) = (g.annotations, g.sparse);
    (m.initializers, m.inputs, m.outputs) = (g.initializers, g.inputs, g.outputs);
    m.graph_metadata = g.metadata;
}

/// `graph` (7), `opset_import` (8) and `metadata_props` (14).
fn model_body(m: &mut OnnxFile, f: &Field<'_>) -> Res<()> {
    match f.number {
        7 => {
            let (b, at) = f.bytes("ModelProto.graph")?;
            take_graph(m, graph(b, at)?);
        }
        8 => {
            let (b, at) = f.bytes("ModelProto.opset_import")?;
            m.opset_imports.push(opset(b, at)?);
        }
        14 => {
            let (b, at) = f.bytes("ModelProto.metadata_props")?;
            m.metadata
                .push(pair(b, at, "StringStringEntryProto", 1, 2)?);
        }
        _ => {}
    }
    Ok(())
}

/// Read an ONNX model file held in memory.
///
/// Every `ModelProto` field this crate's writer emits is reported; the rest
/// are skipped. Tensor data is never copied or decoded: see [`TensorData`].
/// A field that is absent is `None` (or an empty list), never a default.
///
/// # Errors
///
/// [`ParseError`] if the bytes are not well-formed protobuf for the fields
/// read.
pub fn parse_model(file: &[u8]) -> Result<OnnxFile, ParseError> {
    let mut m = OnnxFile {
        ir_version: None,
        producer_name: None,
        producer_version: None,
        model_version: None,
        doc_string: None,
        opset_imports: Vec::new(),
        metadata: Vec::new(),
        graph_name: None,
        nodes: Vec::new(),
        graph_doc_string: None,
        functions: Vec::new(),
        training_info: Vec::new(),
        graph_metadata: Vec::new(),
        domain: None,
        configuration: Vec::new(),
        quantization_annotations: Vec::new(),
        sparse_initializers: Vec::new(),
        value_info: Vec::new(),
        initializers: Vec::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    walk(file, 0, |f| {
        model_head(&mut m, f)?;
        model_extras(&mut m, f)?;
        model_body(&mut m, f)
    })?;
    Ok(m)
}
