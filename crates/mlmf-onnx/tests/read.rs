// SPDX-License-Identifier: MIT OR Apache-2.0
//! The reader against the reference `onnx` package's reading of the same files.
//!
//! `read-*.tsv` are written by `make_read_fixtures.py` from the reference
//! package's parse of `golden.onnx`, `conv1d.onnx` (a model PyTorch's own
//! exporter wrote, from the `onnx` repository's test data) and
//! `variants.onnx`. This test prints the same rows from `parse_model`; they
//! must be equal, so a field number, a packing rule or a presence rule this
//! reader gets wrong has to agree with another implementation to pass.

use mlmf_core::DType;
use mlmf_onnx::{
    Dim, MAX_TYPE_DEPTH, OnnxFile, OnnxModel, OpsetImport, ParseError, ParsedValue, TensorData,
    TypeContents, TypeKind, dtype_of_onnx, encode_model, onnx_data_type, parse_model,
};

const GOLDEN: &[u8] = include_bytes!("golden.onnx");
const CONV1D: &[u8] = include_bytes!("conv1d.onnx");
const VARIANTS: &[u8] = include_bytes!("variants.onnx");

fn opt<T: ToString>(v: &Option<T>) -> String {
    v.as_ref().map_or_else(|| "-".into(), ToString::to_string)
}

fn list(items: Vec<String>) -> String {
    if items.is_empty() {
        "-".into()
    } else {
        items.join(",")
    }
}

fn dim(d: &Option<Dim>) -> String {
    match d {
        None => "?".into(),
        Some(Dim::Value(v)) => v.to_string(),
        Some(Dim::Param(p)) => p.clone(),
    }
}

fn value_row(kind: &str, v: &ParsedValue) -> String {
    let shape = v.shape.as_ref().map_or_else(
        || "-".into(),
        |s| format!("[{}]", s.iter().map(dim).collect::<Vec<_>>().join(",")),
    );
    format!("{kind}\t{}\t{}\t{shape}", opt(&v.name), opt(&v.elem_type))
}

fn data_text(file: &[u8], d: &TensorData) -> String {
    match d {
        TensorData::Raw(r) => {
            let head: String = file[r.clone()]
                .iter()
                .take(8)
                .map(|b| format!("{b:02x}"))
                .collect();
            format!("raw:{}:{head}", r.len())
        }
        TensorData::External(kv) => {
            let parts: Vec<String> = kv.iter().map(|(k, v)| format!("{k}={v}")).collect();
            format!("external:{}", parts.join(";"))
        }
        TensorData::Typed(v) => format!("typed:{}", v[0].field),
        TensorData::Absent => "none".into(),
        _ => unreachable!("non-exhaustive"),
    }
}

fn rows(file: &[u8], m: &OnnxFile) -> String {
    let opsets = m
        .opset_imports
        .iter()
        .map(|o| format!("{}:{}", opt(&o.domain), opt(&o.version)))
        .collect();
    let meta = m.metadata.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mut out = vec![
        format!(
            "model\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            opt(&m.ir_version),
            opt(&m.producer_name),
            opt(&m.producer_version),
            opt(&m.model_version),
            opt(&m.doc_string),
            list(opsets),
            list(meta)
        ),
        format!("graph\t{}\t{}", opt(&m.graph_name), m.nodes.len()),
    ];
    for t in &m.initializers {
        let dims = list(t.dims.iter().map(ToString::to_string).collect());
        out.push(format!(
            "init\t{}\t{}\t{dims}\t{}",
            opt(&t.name),
            opt(&t.data_type),
            data_text(file, &t.data)
        ));
    }
    out.extend(m.inputs.iter().map(|v| value_row("input", v)));
    out.extend(m.outputs.iter().map(|v| value_row("output", v)));
    out.join("\n") + "\n"
}

fn check(file: &[u8], expected: &str) {
    let got = rows(file, &parse_model(file).unwrap());
    assert_eq!(got, expected.replace("\r\n", "\n"));
}

#[test]
fn the_golden_model_reads_as_the_reference_package_reads_it() {
    check(GOLDEN, include_str!("read-golden.tsv"));
}

#[test]
fn a_model_pytorch_exported_reads_as_the_reference_package_reads_it() {
    check(CONV1D, include_str!("read-conv1d.tsv"));
}

#[test]
fn typed_external_anonymous_and_packed_tensors_read_as_the_reference_reads_them() {
    check(VARIANTS, include_str!("read-variants.tsv"));
}

#[test]
fn a_domain_the_file_does_not_write_is_none_and_an_empty_one_is_some() {
    let conv = parse_model(CONV1D).unwrap();
    assert_eq!(conv.opset_imports[0].domain, None);
    let golden = parse_model(GOLDEN).unwrap();
    assert_eq!(golden.opset_imports[0].domain.as_deref(), Some(""));
}

#[test]
fn everything_the_writer_writes_reads_back_the_same() {
    let opsets = [OpsetImport {
        domain: String::new(),
        version: 17,
    }];
    let bytes = encode_model(&OnnxModel {
        ir_version: 8,
        opset_imports: &opsets,
        producer_name: None,
        producer_version: None,
        model_version: None,
        doc_string: None,
        metadata: &[],
        graph_name: "g",
        nodes: &[],
        initializers: &[],
        inputs: &[],
        outputs: &[],
    })
    .unwrap();
    let m = parse_model(&bytes).unwrap();
    assert_eq!(m.ir_version, Some(8));
    assert_eq!(m.producer_name, None);
    assert_eq!(m.graph_name.as_deref(), Some("g"));
}

#[test]
fn a_raw_range_is_the_tensors_bytes_in_the_input() {
    let m = parse_model(GOLDEN).unwrap();
    let w = m
        .initializers
        .iter()
        .find(|t| t.name.as_deref() == Some("w"));
    let TensorData::Raw(r) = &w.unwrap().data else {
        panic!("w is raw");
    };
    let want: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    assert_eq!(&GOLDEN[r.clone()], &want[..]);
}

#[test]
fn every_code_the_writer_spells_reads_back_and_others_do_not() {
    for code in 0..=30 {
        let back = dtype_of_onnx(code);
        if let Some(d) = back {
            assert_eq!(onnx_data_type(d), Some(code), "code {code}");
        }
    }
    assert_eq!(dtype_of_onnx(8), None, "STRING has no DType");
    assert_eq!(dtype_of_onnx(1), Some(DType::F32));
}

#[test]
fn truncated_and_malformed_input_is_an_error_not_a_partial_read() {
    for cut in [1, 5, GOLDEN.len() / 2, GOLDEN.len() - 1] {
        assert!(parse_model(&GOLDEN[..cut]).is_err(), "cut at {cut}");
    }
    assert!(matches!(
        parse_model(&[0x0b]),
        Err(ParseError::BadWireType { wire_type: 3, .. })
    ));
    assert!(matches!(
        parse_model(&[0x00, 0x01]),
        Err(ParseError::BadField { .. })
    ));
    assert!(matches!(
        parse_model(&[0x12, 0x01, 0xff]),
        Err(ParseError::NotUtf8 { .. })
    ));
    assert!(matches!(
        parse_model(&[0x0a, 0x00]),
        Err(ParseError::WrongType {
            field: "ModelProto.ir_version",
            ..
        })
    ));
}

#[test]
fn an_empty_file_is_an_empty_model_not_an_error() {
    let m = parse_model(&[]).unwrap();
    assert_eq!(m.ir_version, None);
    assert!(m.initializers.is_empty());
}

/// One length-delimited protobuf field; every length here is under 128.
fn ld(field: u8, body: &[u8]) -> Vec<u8> {
    assert!(body.len() < 128);
    let tag = u32::from(field) << 3 | 2;
    let mut v = if tag < 128 {
        vec![tag as u8]
    } else {
        vec![(tag & 0x7f) as u8 | 0x80, (tag >> 7) as u8]
    };
    v.push(body.len() as u8);
    v.extend_from_slice(body);
    v
}

fn graph_with_value_info() -> Vec<u8> {
    let named = |n: &str| ld(1, n.as_bytes());
    let mut graph = ld(2, b"g");
    graph.extend(ld(10, b"about the graph"));
    graph.extend(ld(13, &named("mid_a")));
    graph.extend(ld(13, &named("mid_b")));
    ld(7, &graph)
}

#[test]
fn a_graphs_doc_string_and_value_infos_are_read_in_file_order() {
    let m = parse_model(&graph_with_value_info()).unwrap();
    assert_eq!(m.graph_doc_string.as_deref(), Some("about the graph"));
    let names: Vec<_> = m.value_info.iter().map(|v| v.name.as_deref()).collect();
    assert_eq!(names, [Some("mid_a"), Some("mid_b")], "population: two");
    assert_eq!(m.inputs.len() + m.outputs.len(), 0, "not mistaken for io");
}

#[test]
fn a_graph_that_writes_neither_reports_none_and_empty() {
    let m = parse_model(&ld(7, &ld(2, b"g"))).unwrap();
    assert_eq!(m.graph_doc_string, None);
    assert!(m.value_info.is_empty());
}

#[test]
fn sabotage_a_value_info_longer_than_its_graph_is_refused() {
    let mut bytes = graph_with_value_info();
    // The last value_info's length byte sits 8 from the end, before its
    // 7-byte body (tag, length, "mid_b").
    let at = bytes.len() - 8;
    assert_eq!(bytes[at], 7, "anchor: the length byte was found");
    bytes[at] = 100;
    assert!(parse_model(&bytes).is_err());
}

fn varint_field(field: u8, v: u8) -> Vec<u8> {
    vec![field << 3, v]
}

/// A TensorProto with dims, a data type and `raw_data`.
fn tensor_with(dims: u8, data_type: u8, raw: &[u8]) -> Vec<u8> {
    let mut t = varint_field(1, dims);
    t.extend(varint_field(2, data_type));
    t.extend(ld(9, raw));
    t
}

fn graph_with_annotation_and_sparse() -> Vec<u8> {
    let entry = [ld(1, b"SCALE_TENSOR"), ld(2, b"w_scale")].concat();
    let annotation = [ld(1, b"w"), ld(2, &entry)].concat();
    let mut sparse = ld(1, &tensor_with(2, 1, &[1, 2, 3, 4, 5, 6, 7, 8]));
    sparse.extend(ld(2, &tensor_with(2, 7, &[9u8; 16])));
    sparse.extend(varint_field(3, 10));
    let mut graph = ld(14, &annotation);
    graph.extend(ld(15, &sparse));
    ld(7, &graph)
}

#[test]
fn a_quantization_annotation_and_a_sparse_initializer_are_reported_as_declared() {
    let file = graph_with_annotation_and_sparse();
    let m = parse_model(&file).unwrap();
    assert_eq!(m.quantization_annotations.len(), 1, "population: one");
    let a = &m.quantization_annotations[0];
    assert_eq!(a.tensor_name.as_deref(), Some("w"));
    assert_eq!(a.parameters, [("SCALE_TENSOR".into(), "w_scale".into())]);

    assert_eq!(m.sparse_initializers.len(), 1, "population: one");
    let s = &m.sparse_initializers[0];
    assert_eq!(s.dims, [10]);
    let (v, i) = (s.values.as_ref().unwrap(), s.indices.as_ref().unwrap());
    assert_eq!((v.data_type, i.data_type), (Some(1), Some(7)));
    let TensorData::Raw(r) = &v.data else {
        panic!("values are raw bytes")
    };
    assert_eq!(&file[r.clone()], [1, 2, 3, 4, 5, 6, 7, 8], "not densified");
    let TensorData::Raw(r) = &i.data else {
        panic!("indices are raw bytes")
    };
    assert_eq!(r.len(), 16);
    assert!(m.initializers.is_empty(), "not mistaken for a dense one");
}

#[test]
fn a_sparse_initializer_missing_parts_reports_none_for_them() {
    let m = parse_model(&ld(7, &ld(15, &varint_field(3, 4)))).unwrap();
    let s = &m.sparse_initializers[0];
    assert_eq!(
        (s.dims.as_slice(), &s.values, &s.indices),
        (&[4][..], &None, &None)
    );
}

#[test]
fn sabotage_an_annotation_longer_than_its_graph_is_refused() {
    let mut bytes = graph_with_annotation_and_sparse();
    // ModelProto.graph tag, its length, then the annotation's tag and length.
    assert_eq!((bytes[0], bytes[2]), (0x3a, 0x72), "anchor: annotation tag");
    bytes[3] = 120;
    assert!(parse_model(&bytes).is_err());
}

fn model_with_function_and_training_info() -> Vec<u8> {
    let opset = [ld(1, b"com.example"), varint_field(2, 3)].concat();
    let mut f = ld(1, b"fn");
    f.extend(ld(10, b"com.example"));
    f.extend(ld(8, b"a function"));
    f.extend(ld(4, b"x"));
    f.extend(ld(4, b"y"));
    f.extend(ld(5, b"z"));
    f.extend(ld(7, b"nodebytes"));
    f.extend(ld(9, &opset));
    let mut m = ld(25, &f);
    m.extend(ld(20, b"training"));
    m
}

#[test]
fn a_function_and_training_info_are_reported_as_declared() {
    let file = model_with_function_and_training_info();
    let m = parse_model(&file).unwrap();
    assert_eq!((m.functions.len(), m.training_info.len()), (1, 1));
    let f = &m.functions[0];
    assert_eq!(f.name.as_deref(), Some("fn"));
    assert_eq!(f.domain.as_deref(), Some("com.example"));
    assert_eq!(f.doc_string.as_deref(), Some("a function"));
    assert_eq!(
        (f.inputs.as_slice(), f.outputs.as_slice()),
        (&["x".to_string(), "y".into()][..], &["z".to_string()][..])
    );
    assert_eq!(&file[f.nodes[0].clone()], b"nodebytes", "nodes stay bytes");
    assert_eq!(f.opset_imports[0].version, Some(3));
    assert_eq!(&file[m.training_info[0].clone()], b"training");
}

#[test]
fn a_model_with_neither_reports_empty() {
    let m = parse_model(&ld(7, &ld(2, b"g"))).unwrap();
    assert!(m.functions.is_empty() && m.training_info.is_empty());
}

#[test]
fn sabotage_a_function_longer_than_the_file_is_refused() {
    let mut bytes = model_with_function_and_training_info();
    assert_eq!(
        bytes[..2],
        [0xca, 0x01],
        "anchor: functions tag (25, length-delimited)"
    );
    assert!(bytes[2] < 120, "anchor: the length byte was found");
    bytes[2] = 125;
    assert!(parse_model(&bytes).is_err());
}

#[test]
fn a_models_domain_and_device_configurations_are_reported_as_declared() {
    let mut file = ld(4, b"org.example");
    file.extend(ld(26, b"cfg-one"));
    file.extend(ld(26, b"cfg-two"));
    let m = parse_model(&file).unwrap();
    assert_eq!(m.domain.as_deref(), Some("org.example"));
    assert_eq!(m.configuration.len(), 2);
    assert_eq!(&file[m.configuration[1].clone()], b"cfg-two");
    let none = parse_model(&ld(7, &ld(2, b"g"))).unwrap();
    assert_eq!((none.domain, none.configuration.len()), (None, 0));
}

#[test]
fn sabotage_a_domain_that_is_not_utf8_is_an_error() {
    let mut file = ld(4, b"abc");
    // tag 0x22 (field 4, length-delimited), length 3, then the text.
    assert_eq!((file[0], file[1]), (0x22, 3), "anchor: the domain field");
    file[2] = 0xff;
    assert!(parse_model(&file).is_err());
}

fn model_with_more_function_and_graph_fields() -> Vec<u8> {
    let kv = |k: &[u8], v: &[u8]| [ld(1, k), ld(2, v)].concat();
    let mut f = ld(1, b"fn");
    f.extend(ld(6, b"alpha"));
    f.extend(ld(6, b"beta"));
    f.extend(ld(11, b"attrproto"));
    f.extend(ld(12, &ld(1, b"tmp")));
    f.extend(ld(13, b"ov"));
    f.extend(ld(14, &kv(b"fk", b"fv")));
    let mut g = ld(2, b"g");
    g.extend(ld(16, &kv(b"gk", b"gv")));
    let mut m = ld(7, &g);
    m.extend(ld(25, &f));
    m
}

#[test]
fn function_attributes_overload_value_info_and_metadata_are_reported() {
    let file = model_with_more_function_and_graph_fields();
    let m = parse_model(&file).unwrap();
    assert_eq!(m.graph_metadata, [("gk".to_string(), "gv".to_string())]);
    let f = &m.functions[0];
    assert_eq!(f.attributes, ["alpha", "beta"]);
    assert_eq!(&file[f.attribute_protos[0].clone()], b"attrproto");
    assert_eq!(f.value_info[0].name.as_deref(), Some("tmp"));
    assert_eq!(f.overload.as_deref(), Some("ov"));
    assert_eq!(f.metadata, [("fk".to_string(), "fv".to_string())]);
}

#[test]
fn sabotage_a_function_overload_that_is_not_utf8_is_an_error() {
    let mut file = ld(25, &ld(13, b"ov"));
    // ModelProto.functions tag (two bytes, 0xca 0x01) and length, then the
    // overload's tag 0x6a, its length, and its text.
    assert_eq!(
        (file[0], file[1], file[3], file[4]),
        (0xca, 1, 0x6a, 2),
        "anchor: overload"
    );
    file[5] = 0xff;
    assert!(parse_model(&file).is_err());
}

#[test]
fn tensor_and_value_info_notes_are_reported_as_declared() {
    let kv = |k: &[u8], v: &[u8]| [ld(1, k), ld(2, v)].concat();
    let mut t = ld(8, b"w");
    t.extend(ld(3, b"seg"));
    t.extend(ld(12, b"a weight"));
    t.extend(ld(16, &kv(b"tk", b"tv")));
    let mut v = ld(1, b"x");
    v.extend(ld(3, b"an input"));
    v.extend(ld(4, &kv(b"vk", b"vv")));
    let g = [ld(5, &t), ld(11, &v)].concat();
    let file = ld(7, &g);
    let m = parse_model(&file).unwrap();
    let t = &m.initializers[0];
    assert_eq!(t.doc_string.as_deref(), Some("a weight"));
    assert_eq!(t.metadata, [("tk".to_string(), "tv".to_string())]);
    assert_eq!(&file[t.segment.clone().unwrap()], b"seg");
    let v = &m.inputs[0];
    assert_eq!(v.doc_string.as_deref(), Some("an input"));
    assert_eq!(v.metadata, [("vk".to_string(), "vv".to_string())]);
}

#[test]
fn sabotage_a_tensor_doc_string_that_is_not_utf8_is_an_error() {
    let mut file = ld(7, &ld(5, &ld(12, b"doc")));
    // graph tag 0x3a, length, initializer tag 0x2a, length, doc_string tag 0x62, length 3, text.
    assert_eq!(
        (file[0], file[2], file[4], file[5]),
        (0x3a, 0x2a, 0x62, 3),
        "anchor: doc_string"
    );
    file[6] = 0xff;
    assert!(parse_model(&file).is_err());
}

fn input_with_type(type_body: &[u8]) -> Vec<u8> {
    ld(7, &ld(11, &[ld(1, b"x"), ld(2, type_body)].concat()))
}

#[test]
fn a_non_tensor_type_is_named_and_kept_as_bytes() {
    let cases = [
        (4u8, TypeKind::Sequence),
        (5, TypeKind::Map),
        (7, TypeKind::Opaque),
        (8, TypeKind::SparseTensor),
        (9, TypeKind::Optional),
    ];
    for (field, kind) in cases {
        // Field 15 is in none of the arm messages, so each reads it as empty.
        let file = input_with_type(&ld(field, &ld(15, b"armbody")));
        let v = &parse_model(&file).unwrap().inputs[0];
        assert_eq!(v.type_kind, Some(kind), "field {field}");
        assert_eq!(&file[v.type_body.clone().unwrap()], &ld(15, b"armbody"));
        assert_eq!(
            (v.elem_type, v.shape.clone()),
            (None, None),
            "never read as a tensor"
        );
    }
}

#[test]
fn a_tensor_type_is_a_tensor_with_no_body_and_a_denotation_is_kept() {
    let tensor = ld(1, &varint_field(1, 1));
    let file = input_with_type(&[tensor, ld(6, b"IMAGE")].concat());
    let v = &parse_model(&file).unwrap().inputs[0];
    assert_eq!(
        (v.type_kind, v.elem_type),
        (Some(TypeKind::Tensor), Some(1))
    );
    assert_eq!(v.type_body, None);
    assert_eq!(v.type_denotation.as_deref(), Some("IMAGE"));
    let none = parse_model(&ld(7, &ld(11, &ld(1, b"x")))).unwrap();
    assert_eq!(none.inputs[0].type_kind, None);
}

#[test]
fn sabotage_a_type_denotation_that_is_not_utf8_is_an_error() {
    let mut file = input_with_type(&ld(6, b"ab"));
    // graph 0x3a, len, input 0x5a, len, name field (3 bytes), type tag 0x12, len, denotation 0x32, 2, text.
    assert_eq!(
        (file[0], file[2], file[4]),
        (0x3a, 0x5a, 0x0a),
        "anchor: input"
    );
    assert_eq!(
        (file[7], file[9], file[10]),
        (0x12, 0x32, 2),
        "anchor: denotation"
    );
    file[11] = 0xff;
    assert!(parse_model(&file).is_err());
}

fn tensor_with_dims(dims: &[Vec<u8>]) -> Vec<u8> {
    let shape = dims.iter().map(|d| ld(1, d)).collect::<Vec<_>>().concat();
    ld(1, &[varint_field(1, 1), ld(2, &shape)].concat())
}

#[test]
fn a_dimension_denotation_is_kept_beside_its_dimension() {
    let sized = [varint_field(1, 2), ld(3, b"BATCH")].concat();
    let named = ld(2, b"n");
    let file = input_with_type(&tensor_with_dims(&[sized, named, Vec::new()]));
    let v = &parse_model(&file).unwrap().inputs[0];
    assert_eq!(
        v.shape,
        Some(vec![
            Some(Dim::Value(2)),
            Some(Dim::Param("n".into())),
            None
        ])
    );
    assert_eq!(
        v.dim_denotations,
        Some(vec![Some("BATCH".to_string()), None, None])
    );
    let no_shape = input_with_type(&ld(1, &varint_field(1, 1)));
    assert_eq!(
        parse_model(&no_shape).unwrap().inputs[0].dim_denotations,
        None
    );
}

#[test]
fn sabotage_a_dimension_denotation_that_is_not_utf8_is_an_error() {
    let mut file = input_with_type(&tensor_with_dims(&[ld(3, b"QQ")]));
    let anchor = [0x1a, 2, b'Q', b'Q'];
    let at: Vec<usize> = (0..file.len() - 3)
        .filter(|&i| file[i..i + 4] == anchor)
        .collect();
    assert_eq!(at.len(), 1, "anchor: dimension denotation");
    file[at[0] + 2] = 0xff;
    assert!(parse_model(&file).is_err());
}

#[test]
fn the_last_type_arm_wins_whole() {
    let tensor = tensor_with_dims(&[ld(3, b"BATCH")]);
    let sequence = ld(4, &ld(15, b"seq"));

    let file = input_with_type(&[tensor.clone(), sequence.clone()].concat());
    let v = &parse_model(&file).unwrap().inputs[0];
    assert_eq!(v.type_kind, Some(TypeKind::Sequence));
    assert_eq!(&file[v.type_body.clone().unwrap()], &ld(15, b"seq"));
    assert_eq!(
        (
            v.elem_type,
            v.dtype,
            v.shape.clone(),
            v.dim_denotations.clone()
        ),
        (None, None, None, None)
    );

    let file = input_with_type(&[sequence, tensor].concat());
    let v = &parse_model(&file).unwrap().inputs[0];
    assert_eq!(v.type_kind, Some(TypeKind::Tensor));
    assert_eq!((v.elem_type, v.type_body.clone()), (Some(1), None));
    assert_eq!(v.dim_denotations, Some(vec![Some("BATCH".to_string())]));
}

#[test]
fn an_empty_denotation_and_a_scalar_shape_are_present_not_absent() {
    let file = input_with_type(&tensor_with_dims(&[ld(3, b"")]));
    let v = &parse_model(&file).unwrap().inputs[0];
    assert_eq!(v.dim_denotations, Some(vec![Some(String::new())]));

    let file = input_with_type(&tensor_with_dims(&[]));
    let v = &parse_model(&file).unwrap().inputs[0];
    assert_eq!(
        (v.shape.clone(), v.dim_denotations.clone()),
        (Some(vec![]), Some(vec![]))
    );
}

#[test]
fn a_dimension_denotation_is_kept_on_outputs_and_value_info() {
    let ty = tensor_with_dims(&[ld(3, b"BATCH")]);
    let value = [ld(1, b"x"), ld(2, &ty)].concat();
    let file = ld(7, &[ld(12, &value), ld(13, &value)].concat());
    let m = parse_model(&file).unwrap();
    let want = Some(vec![Some("BATCH".to_string())]);
    assert_eq!(m.outputs[0].dim_denotations, want);
    assert_eq!(m.value_info[0].dim_denotations, want);
}

/// The stored bytes of a typed tensor, its ranges joined in file order.
fn joined(file: &[u8], d: &TensorData) -> (Vec<u64>, Vec<u8>) {
    let TensorData::Typed(v) = d else {
        panic!("not typed: {d:?}");
    };
    let fields = v.iter().map(|t| t.field).collect();
    let bytes = v.iter().flat_map(|t| file[t.bytes.clone()].to_vec());
    (fields, bytes.collect())
}

#[test]
fn typed_values_written_by_the_reference_package_are_where_reported() {
    let m = parse_model(VARIANTS).unwrap();
    let data = |name: &str| {
        let t = m
            .initializers
            .iter()
            .find(|t| t.name.as_deref() == Some(name));
        joined(VARIANTS, &t.unwrap().data)
    };
    // `make_read_fixtures.py`: tf = [1.5, 2.5, 3.5] FLOAT, ti = [7, -9] INT64.
    let floats: Vec<u8> = [1.5f32, 2.5, 3.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(data("tf"), (vec![4], floats));
    let minus_nine = [0xf7, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01];
    assert_eq!(data("ti"), (vec![7], [&[7u8][..], &minus_nine].concat()));
}

/// A field with a fixed-width value: its tag, then the bytes.
fn fixed(field: u8, wire: u8, bytes: &[u8]) -> Vec<u8> {
    [&[field << 3 | wire][..], bytes].concat()
}

#[test]
fn unpacked_values_and_strings_are_one_range_each() {
    let four = 1.5f32.to_le_bytes();
    let eight = 2.5f64.to_le_bytes();
    let cases = [
        (
            4u8,
            [fixed(4, 5, &four), fixed(4, 5, &four)].concat(),
            [four, four].concat(),
        ),
        (10, fixed(10, 1, &eight), eight.to_vec()),
        (
            5,
            [varint_field(5, 3), varint_field(5, 4)].concat(),
            vec![3, 4],
        ),
        (11, ld(11, &[9, 8]), vec![9, 8]),
        (
            6,
            [ld(6, b"ab"), ld(6, b""), ld(6, b"c")].concat(),
            b"abc".to_vec(),
        ),
    ];
    for (field, body, want) in cases {
        let file = ld(7, &ld(5, &body));
        let m = parse_model(&file).unwrap();
        let (fields, bytes) = joined(&file, &m.initializers[0].data);
        assert!(
            fields.iter().all(|&f| f == u64::from(field)),
            "field {field}"
        );
        assert_eq!(bytes, want, "field {field}");
    }
    let strings = ld(7, &ld(5, &[ld(6, b"ab"), ld(6, b""), ld(6, b"c")].concat()));
    let m = parse_model(&strings).unwrap();
    let TensorData::Typed(v) = &m.initializers[0].data else {
        panic!("not typed");
    };
    let lens: Vec<usize> = v.iter().map(|t| t.bytes.len()).collect();
    assert_eq!(lens, [2, 0, 1], "one range per string, an empty one kept");
}

#[test]
fn sabotage_a_typed_field_with_another_wire_type_is_an_error() {
    let cases = [
        varint_field(4, 1),
        fixed(4, 1, &[0; 8]),
        fixed(10, 5, &[0; 4]),
        fixed(7, 5, &[0; 4]),
        varint_field(6, 1),
    ];
    for body in cases {
        let file = ld(7, &ld(5, &body));
        assert!(
            matches!(parse_model(&file), Err(ParseError::WrongType { .. })),
            "{body:?}"
        );
    }
}

#[test]
fn an_external_tensor_reports_no_in_file_location_even_with_inline_values() {
    let entry = [ld(1, b"location"), ld(2, b"w.bin")].concat();
    let body = [
        ld(9, &[0; 4]),
        ld(4, &[0; 4]),
        ld(13, &entry),
        varint_field(14, 1),
    ]
    .concat();
    let m = parse_model(&ld(7, &ld(5, &body))).unwrap();
    assert_eq!(
        m.initializers[0].data,
        TensorData::External(vec![("location".into(), "w.bin".into())])
    );
}

fn contents_of(arm: &[u8]) -> TypeContents {
    let v = &parse_model(&input_with_type(arm)).unwrap().inputs[0].clone();
    v.type_contents.clone().expect("a non-tensor arm")
}

#[test]
fn a_sequence_of_optional_tensors_is_read_to_the_bottom() {
    let tensor = ld(1, &varint_field(1, 7));
    let optional = ld(9, &ld(1, &tensor));
    let got = contents_of(&ld(4, &ld(1, &[optional, ld(6, b"D")].concat())));
    let TypeContents::Sequence(Some(elem)) = got else {
        panic!("{got:?}");
    };
    assert_eq!(elem.kind, Some(TypeKind::Optional));
    assert_eq!(elem.denotation.as_deref(), Some("D"));
    let Some(TypeContents::Optional(Some(inner))) = &elem.contents else {
        panic!("{elem:?}");
    };
    assert_eq!(
        (inner.kind, inner.elem_type, inner.shape.clone()),
        (Some(TypeKind::Tensor), Some(7), None)
    );
}

#[test]
fn map_opaque_and_sparse_arms_report_only_what_is_written() {
    let value = ld(1, &varint_field(1, 1));
    let got = contents_of(&ld(5, &[varint_field(1, 8), ld(2, &value)].concat()));
    let TypeContents::Map {
        key_type,
        value_type,
    } = got
    else {
        panic!("{got:?}");
    };
    assert_eq!(
        (key_type, value_type.unwrap().elem_type),
        (Some(8), Some(1))
    );

    assert_eq!(
        contents_of(&ld(7, &ld(2, b"Blob"))),
        TypeContents::Opaque {
            domain: None,
            name: Some("Blob".into())
        }
    );

    let dims = ld(2, &ld(1, &varint_field(1, 3)));
    let got = contents_of(&ld(8, &dims));
    let TypeContents::SparseTensor {
        elem_type, shape, ..
    } = got
    else {
        panic!("{got:?}");
    };
    assert_eq!((elem_type, shape.map(|s| s.len())), (None, Some(1)));

    let empty = contents_of(&ld(4, &[]));
    assert_eq!(empty, TypeContents::Sequence(None));
}

/// A `TypeProto` with `levels` sequences around an empty type.
fn sequences(levels: usize) -> Vec<u8> {
    (0..levels).fold(Vec::new(), |t, _| long(4, &long(1, &t)))
}

/// Like [`ld`], for a body of any length.
fn long(field: u8, body: &[u8]) -> Vec<u8> {
    let mut v = vec![field << 3 | 2];
    let mut n = body.len();
    while n >= 128 {
        v.push((n & 0x7f) as u8 | 0x80);
        n >>= 7;
    }
    v.push(n as u8);
    v.extend_from_slice(body);
    v
}

#[test]
fn types_nested_too_deep_are_an_error() {
    let file = |levels| long(7, &long(11, &long(2, &sequences(levels))));
    assert!(parse_model(&file(MAX_TYPE_DEPTH - 1)).is_ok());
    assert!(matches!(
        parse_model(&file(MAX_TYPE_DEPTH)),
        Err(ParseError::TypeTooDeep { .. })
    ));
}
