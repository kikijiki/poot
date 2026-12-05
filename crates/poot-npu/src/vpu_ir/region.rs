//! The region data and its OpenVINO IR serializer.

use std::fmt::Write as _;

use super::{VpuElem, VpuOp, VpuScalar, VpuTensor};

impl VpuElem {
    /// The `element_type` attribute spelling.
    const fn element_type(self) -> &'static str {
        match self {
            VpuElem::F16 => "f16",
            VpuElem::F32 => "f32",
            VpuElem::I32 => "i32",
        }
    }

    /// The port `precision` attribute spelling.
    const fn precision(self) -> &'static str {
        match self {
            VpuElem::F16 => "FP16",
            VpuElem::F32 => "FP32",
            VpuElem::I32 => "I32",
        }
    }
}

impl VpuScalar {
    /// The element type the constant has.
    pub const fn elem(self) -> VpuElem {
        match self {
            VpuScalar::F16(_) => VpuElem::F16,
            VpuScalar::F32(_) => VpuElem::F32,
            VpuScalar::I32(_) => VpuElem::I32,
        }
    }

    /// The constant's little-endian bytes, as the weight blob holds them.
    fn le_bytes(self) -> Vec<u8> {
        match self {
            VpuScalar::F16(bits) => bits.to_le_bytes().to_vec(),
            VpuScalar::F32(bits) => bits.to_le_bytes().to_vec(),
            VpuScalar::I32(value) => value.to_le_bytes().to_vec(),
        }
    }
}

impl VpuTensor {
    fn dims(&self) -> String {
        self.shape.iter().fold(String::new(), |mut s, d| {
            let _ = write!(s, "<dim>{d}</dim>");
            s
        })
    }

    fn shape_attr(&self) -> String {
        join_dims(&self.shape)
    }
}

fn join_dims(shape: &[usize]) -> String {
    shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// A value inside a region: a region input or a node's output. Ids are dense, in definition order.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct VpuValue(pub u32);

impl VpuOp {
    /// Whether the op is a nullary `Const`: its layer is an auxiliary constant (`aux_<id>`), not a layer
    /// named after its equation, so the compiler is never asked about it.
    const fn is_constant(&self) -> bool {
        matches!(self, VpuOp::Scalar(_))
    }

    /// How many operands the op takes; `None` for a variadic op (`Concat`).
    const fn arity(&self) -> Option<usize> {
        match self {
            VpuOp::Scalar(_) => Some(0),
            VpuOp::Exp
            | VpuOp::Negative
            | VpuOp::Sqrt
            | VpuOp::Rms { .. }
            | VpuOp::Swish
            | VpuOp::ReduceSum { .. }
            | VpuOp::ReduceMax { .. }
            | VpuOp::Reshape
            | VpuOp::Transpose { .. }
            | VpuOp::Broadcast
            | VpuOp::Slice { .. }
            | VpuOp::Convert => Some(1),
            VpuOp::Add
            | VpuOp::Subtract
            | VpuOp::Multiply
            | VpuOp::Divide
            | VpuOp::ScaledDivide { .. }
            | VpuOp::Maximum
            | VpuOp::GreaterEqual
            | VpuOp::GreedyPick
            | VpuOp::MatMul
            | VpuOp::Gather { .. } => Some(2),
            VpuOp::DynamicUpdateSlice { .. } | VpuOp::ScatterUpdate => Some(3),
            VpuOp::Concat { .. } => None,
        }
    }
}

/// One lowered equation: an op over earlier values, defining one new value.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct VpuNode {
    /// The id of the poot equation this node lowers (its output value's index).
    pub origin: u32,
    /// The op.
    pub op: VpuOp,
    /// The operands, defined earlier in the region.
    pub inputs: Vec<VpuValue>,
    /// The type of the value the node defines.
    pub out: VpuTensor,
}

impl VpuNode {
    /// The IR layer name the node's value goes by: the equation's (`v<origin>`).
    fn layer_name(&self) -> String {
        format!("v{}", self.origin)
    }
}

/// A value a region reads from outside: a runtime argument the device binds (weights, activations, state).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct VpuInput {
    /// The poot value's name.
    pub name: String,
    /// Its type.
    pub tensor: VpuTensor,
}

/// A region: the equations one vendor-compiled graph covers, in program order.
///
/// Values are numbered densely: the inputs first, then each node's output in node order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct VpuRegion {
    /// A name for the model.
    pub name: String,
    /// The runtime arguments, in argument order.
    pub inputs: Vec<VpuInput>,
    /// The equations, in program order.
    pub nodes: Vec<VpuNode>,
    /// The values the region returns, in result order.
    pub outputs: Vec<VpuValue>,
}

impl VpuRegion {
    /// The IR layer name of each argument, in argument order: the names the compiled graph reports.
    pub fn input_names(&self) -> impl Iterator<Item = String> + '_ {
        self.inputs.iter().map(|input| input.name.clone())
    }

    /// The extents of each argument, in argument order.
    pub fn input_shapes(&self) -> impl Iterator<Item = Vec<usize>> + '_ {
        self.inputs.iter().map(|input| input.tensor.shape.clone())
    }

    /// The IR layer name and poot equation of every node, in program order. A constant node (a scalar literal)
    /// is an auxiliary `Const` like an axis or a shape: it has no layer of its own to report.
    pub fn layers(&self) -> impl Iterator<Item = (String, u32)> + '_ {
        self.nodes
            .iter()
            .filter(|node| !node.op.is_constant())
            .map(|node| (node.layer_name(), node.origin))
    }

    /// The node an output value is defined by. Outputs are node values: the emitter numbers inputs first.
    fn output_node(&self, value: VpuValue) -> Option<&VpuNode> {
        self.nodes
            .get((value.0 as usize).checked_sub(self.inputs.len())?)
    }

    /// The element type of each result, in result order; `None` for one the region does not define.
    pub fn output_elems(&self) -> impl Iterator<Item = Option<VpuElem>> + '_ {
        self.outputs
            .iter()
            .map(|&value| self.output_node(value).map(|node| node.out.elem))
    }

    /// The IR layer name of each result, in result order: the name of the layer that defines it, which is
    /// what the compiled graph reports for the result.
    pub fn output_names(&self) -> impl Iterator<Item = String> + '_ {
        self.outputs.iter().map(|&value| {
            self.output_node(value)
                .map_or_else(String::new, VpuNode::layer_name)
        })
    }

    /// The extents of each result, in result order.
    pub fn output_shapes(&self) -> impl Iterator<Item = Vec<usize>> + '_ {
        self.outputs.iter().map(|&value| {
            self.output_node(value)
                .map_or_else(Vec::new, |node| node.out.shape.clone())
        })
    }
}

/// A region the emitter cannot serialize because it is not well formed.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
pub enum VpuEmitError {
    /// A node reads a value that is not defined before it.
    #[error("node for equation v{origin} reads value {value} before it is defined")]
    UndefinedOperand {
        /// The node's equation id.
        origin: u32,
        /// The undefined value's index.
        value: u32,
    },
    /// A node has the wrong number of operands for its op.
    #[error("node for equation v{origin}: {op:?} takes {expected} operands, got {actual}")]
    OperandCount {
        /// The node's equation id.
        origin: u32,
        /// The op.
        op: VpuOp,
        /// Operands the op takes.
        expected: usize,
        /// Operands the node has.
        actual: usize,
    },
    /// A result names a value the region does not define.
    #[error("result {value} is not defined by the region")]
    UndefinedResult {
        /// The undefined value's index.
        value: u32,
    },
    /// The region has no result.
    #[error("a region with no result computes nothing")]
    NoResult,
    /// An op's parameter is outside the operand's shape (an axis, a permutation or a slice range).
    #[error("node for equation v{origin}: {op:?} does not fit its operand of shape {shape:?}")]
    ParameterOutOfRange {
        /// The node's equation id.
        origin: u32,
        /// The op.
        op: VpuOp,
        /// The operand's shape.
        shape: Vec<usize>,
    },
}

/// The serialized region: the OpenVINO IR text and the constant data it references.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct VpuIr {
    /// The IR `.xml` text.
    pub xml: String,
    /// The IR `.bin` contents: the auxiliary constants (axes, permutations, shapes) the text points into.
    pub weights: Vec<u8>,
}

/// A port a layer reads: the producing layer, its output port and the type that flows.
#[derive(Clone)]
struct Port {
    layer: usize,
    port: usize,
    precision: &'static str,
    dims: String,
}

/// The port a layer defines: its shape from `tensor`, its precision as the IR spells it (a comparison's
/// boolean is a precision no region element type has).
struct Output<'a> {
    precision: &'static str,
    tensor: &'a VpuTensor,
}

struct Emitter {
    layers: String,
    edges: String,
    weights: Vec<u8>,
    next_layer: usize,
    ports: Vec<Port>,
    types: Vec<VpuTensor>,
}

impl Emitter {
    fn layer_id(&mut self) -> usize {
        let id = self.next_layer;
        self.next_layer += 1;
        id
    }

    fn edge(&mut self, from: &Port, to_layer: usize, to_port: usize) {
        let _ = write!(
            self.edges,
            r#"<edge from-layer="{}" from-port="{}" to-layer="{to_layer}" to-port="{to_port}"/>"#,
            from.layer, from.port
        );
    }

    /// A `Const` layer holding `bytes`, of the given IR element type and port precision, in the weight blob.
    fn const_layer(
        &mut self,
        element_type: &str,
        precision: &'static str,
        shape: &[usize],
        bytes: &[u8],
    ) -> Port {
        let offset = self.weights.len();
        self.weights.extend_from_slice(bytes);
        let id = self.layer_id();
        let dims = shape.iter().fold(String::new(), |mut s, d| {
            let _ = write!(s, "<dim>{d}</dim>");
            s
        });
        let _ = write!(
            self.layers,
            r#"<layer id="{id}" name="aux_{id}" type="Const" version="opset1"><data element_type="{element_type}" shape="{shape}" offset="{offset}" size="{size}"/><output><port id="0" precision="{precision}">{dims}</port></output></layer>"#,
            shape = join_dims(shape),
            size = bytes.len(),
        );
        Port {
            layer: id,
            port: 0,
            precision,
            dims,
        }
    }

    /// A rank-0 constant of the float element type `elem` holding `value`.
    fn float_const(&mut self, elem: VpuElem, value: f32) -> Port {
        let scalar = match elem {
            VpuElem::F16 => VpuScalar::F16(poot_tensor::float::f32_to_f16(value)),
            VpuElem::F32 => VpuScalar::F32(value.to_bits()),
            VpuElem::I32 => {
                unreachable!("every caller has checked that the element type is a float")
            }
        };
        self.const_layer(
            scalar.elem().element_type(),
            scalar.elem().precision(),
            &[],
            &scalar.le_bytes(),
        )
    }

    /// A stable `TopK` of one over `axis` of `values`: the largest element of each lane (`out`'s type) and, as
    /// `I32`, the index of the first element that holds it.
    fn top_one(&mut self, name: &str, values: &Port, axis: usize, out: &VpuTensor) -> (Port, Port) {
        let k = self.i64_const(&[1], true);
        let id = self.layer_id();
        let (precision, dims) = (out.elem.precision(), out.dims());
        let _ = write!(
            self.layers,
            r#"<layer id="{id}" name="{name}" type="TopK" version="opset11"><data axis="{axis}" mode="max" sort="value" stable="true" index_element_type="i32"/><input><port id="0" precision="{p}">{input}</port><port id="1" precision="I64"></port></input><output><port id="2" precision="{precision}" names="{name}">{dims}</port><port id="3" precision="I32" names="{name}_index">{dims}</port></output></layer>"#,
            p = values.precision,
            input = values.dims,
        );
        self.edge(values, id, 0);
        self.edge(&k, id, 1);
        let port = |port, precision| Port {
            layer: id,
            port,
            precision,
            dims: dims.clone(),
        };
        (port(2, precision), port(3, "I32"))
    }

    /// A 1-D (or rank-0 for `scalar`) `i64` constant for an op's second input.
    fn i64_const(&mut self, values: &[i64], scalar: bool) -> Port {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape = if scalar { vec![] } else { vec![values.len()] };
        self.const_layer("i64", "I64", &shape, &bytes)
    }

    fn i64_vec(&mut self, values: &[usize]) -> Port {
        let values: Vec<i64> = values.iter().map(|&v| v as i64).collect();
        self.i64_const(&values, false)
    }

    /// Writes one op layer with `inputs` (precision per port from the producing port; `aux` operands are
    /// `i64` constants) and one output of `out`'s type. Returns its output port.
    fn op_layer(
        &mut self,
        name: &str,
        kind: &str,
        version: &str,
        data: &str,
        inputs: &[(Port, &'static str)],
        out: &VpuTensor,
    ) -> Port {
        let result = Output {
            precision: out.elem.precision(),
            tensor: out,
        };
        self.op_layer_as(name, kind, version, data, inputs, &result)
    }

    /// [`Emitter::op_layer`] with an output port precision other than `out`'s element type's: the boolean
    /// result of a comparison, which no region value carries.
    fn op_layer_as(
        &mut self,
        name: &str,
        kind: &str,
        version: &str,
        data: &str,
        inputs: &[(Port, &'static str)],
        out: &Output<'_>,
    ) -> Port {
        let id = self.layer_id();
        let mut in_ports = String::new();
        for (index, (port, precision)) in inputs.iter().enumerate() {
            let _ = write!(
                in_ports,
                r#"<port id="{index}" precision="{precision}">{}</port>"#,
                port.dims
            );
        }
        let out_port = inputs.len();
        let input = if inputs.is_empty() {
            String::new()
        } else {
            format!("<input>{in_ports}</input>")
        };
        let _ = write!(
            self.layers,
            r#"<layer id="{id}" name="{name}" type="{kind}" version="{version}">{data}{input}<output><port id="{out_port}" precision="{p}" names="{name}">{dims}</port></output></layer>"#,
            p = out.precision,
            dims = out.tensor.dims(),
        );
        for (index, (port, _)) in inputs.iter().enumerate() {
            self.edge(port, id, index);
        }
        Port {
            layer: id,
            port: out_port,
            precision: out.precision,
            dims: out.tensor.dims(),
        }
    }
}

/// Serializes `region` to OpenVINO IR (version 11).
///
/// # Errors
///
/// [`VpuEmitError`] when the region is not well formed: an operand used before it is defined, a wrong
/// operand count, an out-of-range op parameter, or no result.
pub fn emit_vpu(region: &VpuRegion) -> Result<VpuIr, VpuEmitError> {
    if region.outputs.is_empty() {
        return Err(VpuEmitError::NoResult);
    }
    let mut e = Emitter {
        layers: String::new(),
        edges: String::new(),
        weights: Vec::new(),
        next_layer: 0,
        ports: Vec::new(),
        types: Vec::new(),
    };
    for input in &region.inputs {
        let id = e.layer_id();
        let t = &input.tensor;
        let _ = write!(
            e.layers,
            r#"<layer id="{id}" name="{name}" type="Parameter" version="opset1"><data shape="{shape}" element_type="{et}"/><output><port id="0" precision="{p}" names="{name}">{dims}</port></output></layer>"#,
            name = input.name,
            shape = t.shape_attr(),
            et = t.elem.element_type(),
            p = t.elem.precision(),
            dims = t.dims(),
        );
        e.ports.push(Port {
            layer: id,
            port: 0,
            precision: t.elem.precision(),
            dims: t.dims(),
        });
        e.types.push(t.clone());
    }
    for node in &region.nodes {
        lower_node(&mut e, node)?;
    }
    for (index, value) in region.outputs.iter().enumerate() {
        let port = e
            .ports
            .get(value.0 as usize)
            .cloned()
            .ok_or(VpuEmitError::UndefinedResult { value: value.0 })?;
        let id = e.layer_id();
        let _ = write!(
            e.layers,
            r#"<layer id="{id}" name="result_{index}" type="Result" version="opset1"><input><port id="0" precision="{p}">{dims}</port></input></layer>"#,
            p = port.precision,
            dims = port.dims,
        );
        e.edge(&port, id, 0);
    }
    let xml = format!(
        r#"<?xml version="1.0"?><net name="{name}" version="11"><layers>{layers}</layers><edges>{edges}</edges></net>"#,
        name = region.name,
        layers = e.layers,
        edges = e.edges,
    );
    Ok(VpuIr {
        xml,
        weights: e.weights,
    })
}

fn lower_node(e: &mut Emitter, node: &VpuNode) -> Result<(), VpuEmitError> {
    let origin = node.origin;
    if let Some(expected) = node.op.arity()
        && node.inputs.len() != expected
    {
        return Err(VpuEmitError::OperandCount {
            origin,
            op: node.op.clone(),
            expected,
            actual: node.inputs.len(),
        });
    }
    let mut operands = Vec::with_capacity(node.inputs.len());
    let mut shapes = Vec::with_capacity(node.inputs.len());
    let mut elems = Vec::with_capacity(node.inputs.len());
    for value in &node.inputs {
        let index = value.0 as usize;
        let (Some(port), Some(ty)) = (e.ports.get(index), e.types.get(index)) else {
            return Err(VpuEmitError::UndefinedOperand {
                origin,
                value: value.0,
            });
        };
        operands.push(port.clone());
        shapes.push(ty.shape.clone());
        elems.push(ty.elem);
    }
    let out_of_range = || VpuEmitError::ParameterOutOfRange {
        origin,
        op: node.op.clone(),
        shape: shapes.first().cloned().unwrap_or_default(),
    };
    let name = node.layer_name();
    let prec = |p: &Port| p.precision;
    let with = |operands: &[Port]| -> Vec<(Port, &'static str)> {
        operands.iter().map(|p| (p.clone(), prec(p))).collect()
    };
    let binary = |e: &mut Emitter, name: &str, kind: &str| {
        e.op_layer(
            name,
            kind,
            "opset1",
            r#"<data auto_broadcast="numpy"/>"#,
            &with(&operands),
            &node.out,
        )
    };
    let out = match &node.op {
        VpuOp::Add => lower_add(e, node, &name, &operands, &shapes, &elems),
        VpuOp::Subtract => binary(e, &name, "Subtract"),
        VpuOp::Multiply => binary(e, &name, "Multiply"),
        VpuOp::Divide => binary(e, &name, "Divide"),
        VpuOp::ScaledDivide { negative } => {
            if elems[0] != node.out.elem || elems[1] != node.out.elem || elems[0] == VpuElem::I32 {
                return Err(out_of_range());
            }
            lower_scaled_divide(e, node, &name, &operands, &shapes, *negative)
        }
        VpuOp::Maximum => binary(e, &name, "Maximum"),
        VpuOp::Exp => e.op_layer(&name, "Exp", "opset1", "", &with(&operands), &node.out),
        VpuOp::Negative => e.op_layer(&name, "Negative", "opset1", "", &with(&operands), &node.out),
        VpuOp::Sqrt => e.op_layer(&name, "Sqrt", "opset1", "", &with(&operands), &node.out),
        VpuOp::Swish => e.op_layer(&name, "Swish", "opset4", "", &with(&operands), &node.out),
        VpuOp::Rms { epsilon } => {
            let width = shapes[0].last().copied();
            let (Some(width), true) = (
                width,
                shapes[0] == node.out.shape
                    && elems[0] == node.out.elem
                    && elems[0] != VpuElem::I32,
            ) else {
                return Err(out_of_range());
            };
            lower_rms(
                e,
                node,
                &name,
                &operands[0],
                width,
                f32::from_bits(*epsilon),
            )
        }
        VpuOp::GreaterEqual => {
            // The comparison is boolean; poot's `Ge` is the operands' element type holding 1 or 0.
            let flags = e.op_layer_as(
                &format!("{name}_flags"),
                "GreaterEqual",
                "opset1",
                r#"<data auto_broadcast="numpy"/>"#,
                &with(&operands),
                &Output {
                    precision: "BOOL",
                    tensor: &node.out,
                },
            );
            e.op_layer(
                &name,
                "Convert",
                "opset1",
                &format!(
                    r#"<data destination_type="{}"/>"#,
                    node.out.elem.element_type()
                ),
                &[(flags, "BOOL")],
                &node.out,
            )
        }
        VpuOp::Scalar(scalar) => {
            let elem = scalar.elem();
            e.const_layer(
                elem.element_type(),
                elem.precision(),
                &node.out.shape,
                &scalar.le_bytes(),
            )
        }
        VpuOp::MatMul => e.op_layer(
            &name,
            "MatMul",
            "opset1",
            r#"<data transpose_a="false" transpose_b="false"/>"#,
            &with(&operands),
            &node.out,
        ),
        VpuOp::Convert => e.op_layer(
            &name,
            "Convert",
            "opset1",
            &format!(
                r#"<data destination_type="{}"/>"#,
                node.out.elem.element_type()
            ),
            &with(&operands),
            &node.out,
        ),
        VpuOp::Concat { axis } => {
            if shapes.iter().any(|s| *axis >= s.len()) {
                return Err(out_of_range());
            }
            e.op_layer(
                &name,
                "Concat",
                "opset1",
                &format!(r#"<data axis="{axis}"/>"#),
                &with(&operands),
                &node.out,
            )
        }
        VpuOp::ReduceSum { axis, keepdim } | VpuOp::ReduceMax { axis, keepdim } => {
            if *axis >= shapes[0].len() {
                return Err(out_of_range());
            }
            let kind = if matches!(node.op, VpuOp::ReduceSum { .. }) {
                "ReduceSum"
            } else {
                "ReduceMax"
            };
            let axes = e.i64_vec(&[*axis]);
            let mut ins = with(&operands);
            ins.push((axes, "I64"));
            e.op_layer(
                &name,
                kind,
                "opset1",
                &format!(r#"<data keep_dims="{keepdim}"/>"#),
                &ins,
                &node.out,
            )
        }
        VpuOp::Reshape => {
            let shape = e.i64_vec(&node.out.shape);
            let mut ins = with(&operands);
            ins.push((shape, "I64"));
            e.op_layer(
                &name,
                "Reshape",
                "opset1",
                r#"<data special_zero="false"/>"#,
                &ins,
                &node.out,
            )
        }
        VpuOp::Broadcast => {
            let shape = e.i64_vec(&node.out.shape);
            let mut ins = with(&operands);
            ins.push((shape, "I64"));
            e.op_layer(
                &name,
                "Broadcast",
                "opset3",
                r#"<data mode="numpy"/>"#,
                &ins,
                &node.out,
            )
        }
        VpuOp::Transpose { perm } => {
            let mut sorted = perm.clone();
            sorted.sort_unstable();
            if sorted.iter().enumerate().any(|(i, &p)| i != p) || perm.len() != shapes[0].len() {
                return Err(out_of_range());
            }
            let order = e.i64_vec(perm);
            let mut ins = with(&operands);
            ins.push((order, "I64"));
            e.op_layer(&name, "Transpose", "opset1", "", &ins, &node.out)
        }
        VpuOp::Slice { axis, start, end } => {
            if *axis >= shapes[0].len() || start > end || *end > shapes[0][*axis] {
                return Err(out_of_range());
            }
            let mut ins = with(&operands);
            for aux in [
                e.i64_vec(&[*start]),
                e.i64_vec(&[*end]),
                e.i64_vec(&[1]),
                e.i64_vec(&[*axis]),
            ] {
                ins.push((aux, "I64"));
            }
            e.op_layer(&name, "Slice", "opset8", "", &ins, &node.out)
        }
        VpuOp::DynamicUpdateSlice { axis } => {
            let fits = *axis < shapes[0].len()
                && shapes[1].len() == shapes[0].len()
                && shapes[1][..*axis] == shapes[0][..*axis]
                && shapes[1][*axis] <= shapes[0][*axis]
                && shapes[1][*axis + 1..] == shapes[0][*axis + 1..]
                && shapes[2].is_empty()
                && shapes[0][..=*axis]
                    .iter()
                    .copied()
                    .try_fold(1usize, usize::checked_mul)
                    .and_then(|rows| i32::try_from(rows).ok())
                    .is_some();
            if !fits {
                return Err(out_of_range());
            }
            lower_update_slice(e, node, &name, &operands, &shapes, *axis)
        }
        VpuOp::ScatterUpdate => {
            let (data, updates, slots) = (&shapes[0], &shapes[1], &shapes[2]);
            // The scratch row's slot is the one past the tensor's rows.
            let scratch_slot = data.first().and_then(|&rows| i32::try_from(rows).ok());
            let (Some(scratch_slot), [written]) = (scratch_slot, slots.as_slice()) else {
                return Err(out_of_range());
            };
            let fits = updates.len() == data.len()
                && updates[0] == *written
                && updates[1..] == data[1..]
                && elems[0] == elems[1]
                && elems[2] == VpuElem::I32;
            if !fits {
                return Err(out_of_range());
            }
            lower_scatter_update(e, node, &name, &operands, &shapes, scratch_slot)
        }
        VpuOp::GreedyPick => {
            let (values, edge) = (&shapes[0], &shapes[1]);
            let pairs = values.split_last().map(|(_, rows)| [rows, &[2]].concat());
            let fits = pairs.as_ref() == Some(&node.out.shape)
                && node.out.elem == VpuElem::I32
                && edge.is_empty()
                && elems[0] == elems[1]
                && elems[0] != VpuElem::I32;
            if !fits {
                return Err(out_of_range());
            }
            lower_greedy_pick(e, node, &name, &operands, values, elems[0])
        }
        VpuOp::Gather { axis } => {
            if *axis >= shapes[0].len() {
                return Err(out_of_range());
            }
            lower_gather(e, node, &name, &operands, &shapes, elems[1], *axis)
        }
    };
    e.ports.push(out);
    e.types.push(node.out.clone());
    Ok(())
}

/// `Add`. When both operands are tensors and at least one is narrower than the sum, each narrower operand is
/// expanded with an explicit `Broadcast` (`opset3`) to the sum's shape and the `Add` carries
/// `auto_broadcast="none"`. With `auto_broadcast="numpy"`, OpenVINO's frontend strips an explicit `Broadcast`
/// before `vpux-compiler` fuses and decomposes masked grouped-query attention (`rows >= 2`, `kv_heads <
/// q_heads`), where `DecomposeAttention` (compiler 8.3) reshapes an unexpanded `[rows, 1, tokens, cap]` mask to
/// `rows * kv_heads` heads beside `rows * q_heads` scores and aborts on `IE.Add` shape inference. Rank-0 scalar
/// operands keep `auto_broadcast="numpy"` so constant folding does not materialize a full-tensor constant in the
/// weight blob.
fn lower_add(
    e: &mut Emitter,
    node: &VpuNode,
    name: &str,
    operands: &[Port],
    shapes: &[Vec<usize>],
    elems: &[VpuElem],
) -> Port {
    let inputs = [
        (&operands[0], &shapes[0], elems[0]),
        (&operands[1], &shapes[1], elems[1]),
    ];
    if shapes[0].is_empty()
        || shapes[1].is_empty()
        || (shapes[0] == node.out.shape && shapes[1] == node.out.shape)
    {
        return e.op_layer(
            name,
            "Add",
            "opset1",
            r#"<data auto_broadcast="numpy"/>"#,
            &[
                (operands[0].clone(), operands[0].precision),
                (operands[1].clone(), operands[1].precision),
            ],
            &node.out,
        );
    }
    let target = e.i64_vec(&node.out.shape);
    let expand =
        |e: &mut Emitter, side: &str, (port, shape, elem): (&Port, &Vec<usize>, VpuElem)| {
            if *shape == node.out.shape {
                return (port.clone(), port.precision);
            }
            let expanded = e.op_layer(
                &format!("{name}_{side}"),
                "Broadcast",
                "opset3",
                r#"<data mode="numpy"/>"#,
                &[(port.clone(), port.precision), (target.clone(), "I64")],
                &VpuTensor {
                    elem,
                    shape: node.out.shape.clone(),
                },
            );
            let precision = expanded.precision;
            (expanded, precision)
        };
    let lhs = expand(e, "lhs", inputs[0]);
    let rhs = expand(e, "rhs", inputs[1]);
    e.op_layer(
        name,
        "Add",
        "opset1",
        r#"<data auto_broadcast="none"/>"#,
        &[lhs, rhs],
        &node.out,
    )
}

/// Threshold above which a computed divisor or row max-magnitude is pre-scaled by [`RESCALE_FACTOR`] so the
/// hardware's FP16 reciprocal never reaches the `16384` subnormal-flush cliff (`65504 * 0.125 = 8188 < 16384`).
const RESCALE_THRESHOLD: f32 = 8192.0;

/// Exact power-of-two scale factor (`2^-3`) applied to large divisors and large-magnitude RMS rows.
const RESCALE_FACTOR: f32 = 0.125;

/// `ScaledDivide`: branch-free operand rescaling for a computed divisor proven in `[2^-13, 65504]`
/// (`negative == false`) or `[-65504, -2^-13]` (`negative == true`).
///
/// Multiplies both numerator and divisor by `+-0.125` where `|d| > 8192` and `+-1.0` otherwise, so the hardware
/// `Divide` always receives a positive divisor inside `[2^-13, 8188]` — safely above the vendor compiler's `1e-4`
/// clamp and with a 2x margin below the `16384` reciprocal-flush cliff. Because `0.125` is an exact power of two,
/// scaling loses zero mantissa bits for normal numerators `|a| >= 2^-11`, and any smaller numerator over `|d| > 8192`
/// has true quotient `< 2^-24` (subnormal in FP16 regardless).
fn lower_scaled_divide(
    e: &mut Emitter,
    node: &VpuNode,
    name: &str,
    operands: &[Port],
    shapes: &[Vec<usize>],
    negative: bool,
) -> Port {
    let elem = node.out.elem;
    let broadcast = r#"<data auto_broadcast="numpy"/>"#;
    let d_tensor = VpuTensor {
        elem,
        shape: shapes[1].clone(),
    };
    let (cmp_kind, threshold_val, scaled_val, unit_val) = if negative {
        ("Less", -RESCALE_THRESHOLD, -RESCALE_FACTOR, -1.0f32)
    } else {
        ("Greater", RESCALE_THRESHOLD, RESCALE_FACTOR, 1.0f32)
    };
    let threshold = e.float_const(elem, threshold_val);
    let large = e.op_layer_as(
        &format!("{name}_large"),
        cmp_kind,
        "opset1",
        broadcast,
        &[
            (operands[1].clone(), operands[1].precision),
            (threshold, elem.precision()),
        ],
        &Output {
            precision: "BOOL",
            tensor: &d_tensor,
        },
    );
    let scaled_factor = e.float_const(elem, scaled_val);
    let unit_factor = e.float_const(elem, unit_val);
    let scale = e.op_layer(
        &format!("{name}_scale"),
        "Select",
        "opset1",
        broadcast,
        &[
            (large, "BOOL"),
            (scaled_factor, elem.precision()),
            (unit_factor, elem.precision()),
        ],
        &d_tensor,
    );
    let scaled_a = e.op_layer(
        &format!("{name}_num"),
        "Multiply",
        "opset1",
        broadcast,
        &[
            (operands[0].clone(), operands[0].precision),
            (scale.clone(), elem.precision()),
        ],
        &node.out,
    );
    let scaled_d = e.op_layer(
        &format!("{name}_den"),
        "Multiply",
        "opset1",
        broadcast,
        &[
            (operands[1].clone(), operands[1].precision),
            (scale, elem.precision()),
        ],
        &d_tensor,
    );
    e.op_layer(
        name,
        "Divide",
        "opset1",
        broadcast,
        &[(scaled_a, elem.precision()), (scaled_d, elem.precision())],
        &node.out,
    )
}

/// One vendor `RMS` layer over `values` using `gamma` (ones of shape `[width]`) and `epsilon`.
fn emit_rms_layer(
    e: &mut Emitter,
    name: &str,
    values: &Port,
    gamma: &Port,
    epsilon: f32,
    out: &VpuTensor,
) -> Port {
    let elem = out.elem;
    let data = format!(
        r#"<data axis="-1" elementwise_affine="true" epsilon="{epsilon}" output_type="{}"/>"#,
        elem.element_type(),
        epsilon = f64::from(epsilon),
    );
    let inputs = [
        (values.clone(), values.precision),
        (gamma.clone(), elem.precision()),
    ];
    e.op_layer(name, "RMS", "ie_internal_opset", &data, &inputs, out)
}

/// The vendor compiler's `RMS` of `values` over its last axis, `width` wide: `values * gamma /
/// sqrt(mean(values^2) + epsilon)` with `gamma` a constant vector of ones, which the compiler's frontend requires
/// as the op's second input.
///
/// The vendor `RMS` kernel returns zero for rows whose root-mean-square reaches `16384` (where `1 / rms` drops to
/// FP16's subnormal range and flushes to zero). To keep every finite FP16 row (`|x| <= 65504`) accurate without
/// flushing small rows, any row with `max(|x|) > 8192` is pre-scaled by `0.125`, bounding its scaled RMS below
/// `8189`. When `epsilon` is negligible compared to `8192^2 / width` (true for all standard norms such as
/// `1e-6`/`1e-5`), one `RMS` op runs over the conditionally scaled tensor; for large `epsilon` where `64 * epsilon`
/// would shift the root by more than `1e-4`, two `RMS` ops (`epsilon` and `epsilon / 64`) are selected per row.
fn lower_rms(
    e: &mut Emitter,
    node: &VpuNode,
    name: &str,
    values: &Port,
    width: usize,
    epsilon: f32,
) -> Port {
    let elem = node.out.elem;
    let axis = node.out.shape.len() - 1;
    let one = match elem {
        VpuElem::F16 => VpuScalar::F16(poot_tensor::float::f32_to_f16(1.0)),
        VpuElem::F32 => VpuScalar::F32(1.0f32.to_bits()),
        VpuElem::I32 => unreachable!("the caller has checked that the element type is a float"),
    };
    let gamma = e.const_layer(
        elem.element_type(),
        elem.precision(),
        &[width],
        &one.le_bytes().repeat(width),
    );
    let broadcast = r#"<data auto_broadcast="numpy"/>"#;
    let mut reduced_shape = node.out.shape.clone();
    reduced_shape[axis] = 1;
    let reduced = VpuTensor {
        elem,
        shape: reduced_shape,
    };
    let abs_x = e.op_layer(
        &format!("{name}_abs"),
        "Abs",
        "opset1",
        "",
        &[(values.clone(), values.precision)],
        &node.out,
    );
    let axes = e.i64_vec(&[axis]);
    let max_x = e.op_layer(
        &format!("{name}_max"),
        "ReduceMax",
        "opset1",
        r#"<data keep_dims="true"/>"#,
        &[(abs_x, elem.precision()), (axes, "I64")],
        &reduced,
    );
    let threshold = e.float_const(elem, RESCALE_THRESHOLD);
    let large = e.op_layer_as(
        &format!("{name}_large"),
        "Greater",
        "opset1",
        broadcast,
        &[(max_x, elem.precision()), (threshold, elem.precision())],
        &Output {
            precision: "BOOL",
            tensor: &reduced,
        },
    );
    // For a row with max(|x|) > 8192, mean(x^2) > 8192^2 / width. Leaving epsilon unscaled under a 0.125
    // pre-scale replaces eps by 64 * eps inside the root, whose relative shift is at most 31.5 * eps / mean(x^2).
    let eps_shift = 31.5 * f64::from(epsilon) * (width as f64)
        / (f64::from(RESCALE_THRESHOLD) * f64::from(RESCALE_THRESHOLD));
    if eps_shift <= 1.0e-4 {
        let down = e.float_const(elem, RESCALE_FACTOR);
        let unit = e.float_const(elem, 1.0);
        let scale = e.op_layer(
            &format!("{name}_scale"),
            "Select",
            "opset1",
            broadcast,
            &[
                (large, "BOOL"),
                (down, elem.precision()),
                (unit, elem.precision()),
            ],
            &reduced,
        );
        let scaled_x = e.op_layer(
            &format!("{name}_scaled_in"),
            "Multiply",
            "opset1",
            broadcast,
            &[
                (values.clone(), values.precision),
                (scale, elem.precision()),
            ],
            &node.out,
        );
        return emit_rms_layer(e, name, &scaled_x, &gamma, epsilon, &node.out);
    }
    let plain = emit_rms_layer(
        e,
        &format!("{name}_plain"),
        values,
        &gamma,
        epsilon,
        &node.out,
    );
    let down = e.float_const(elem, RESCALE_FACTOR);
    let scaled_x = e.op_layer(
        &format!("{name}_scaled_in"),
        "Multiply",
        "opset1",
        broadcast,
        &[(values.clone(), values.precision), (down, elem.precision())],
        &node.out,
    );
    let scaled_eps = epsilon * (RESCALE_FACTOR * RESCALE_FACTOR);
    let scaled = emit_rms_layer(
        e,
        &format!("{name}_scaled"),
        &scaled_x,
        &gamma,
        scaled_eps,
        &node.out,
    );
    e.op_layer(
        name,
        "Select",
        "opset1",
        broadcast,
        &[
            (large, "BOOL"),
            (scaled, elem.precision()),
            (plain, elem.precision()),
        ],
        &node.out,
    )
}

/// `Gather`. The NPU faults on a rank-0 index (a rank-1 index is fine; measured on Lunar Lake, POOT-040),
/// so a scalar-index gather is `Reshape(index -> [1]) -> Gather -> Reshape(-> the equation's output
/// shape)`, which computes the same value.
fn lower_gather(
    e: &mut Emitter,
    node: &VpuNode,
    name: &str,
    operands: &[Port],
    shapes: &[Vec<usize>],
    index_elem: VpuElem,
    axis: usize,
) -> Port {
    let axis_const = e.i64_const(&[axis as i64], true);
    let index_rank = shapes[1].len();
    if index_rank > 0 {
        let ins = [
            (operands[0].clone(), operands[0].precision),
            (operands[1].clone(), operands[1].precision),
            (axis_const, "I64"),
        ];
        return e.op_layer(
            name,
            "Gather",
            "opset8",
            r#"<data batch_dims="0"/>"#,
            &ins,
            &node.out,
        );
    }
    let index_1d = VpuTensor {
        elem: index_elem,
        shape: vec![1],
    };
    let one = e.i64_vec(&[1]);
    let index = e.op_layer(
        &format!("{name}_index"),
        "Reshape",
        "opset1",
        r#"<data special_zero="false"/>"#,
        &[(operands[1].clone(), operands[1].precision), (one, "I64")],
        &index_1d,
    );
    let mut kept = shapes[0].clone();
    kept[axis] = 1;
    let gathered_ty = VpuTensor {
        elem: node.out.elem,
        shape: kept,
    };
    let gathered = e.op_layer(
        &format!("{name}_rows"),
        "Gather",
        "opset8",
        r#"<data batch_dims="0"/>"#,
        &[
            (operands[0].clone(), operands[0].precision),
            (index, operands[1].precision),
            (axis_const, "I64"),
        ],
        &gathered_ty,
    );
    let shape = e.i64_vec(&node.out.shape);
    e.op_layer(
        name,
        "Reshape",
        "opset1",
        r#"<data special_zero="false"/>"#,
        &[(gathered, node.out.elem.precision()), (shape, "I64")],
        &node.out,
    )
}

/// `DynamicUpdateSlice` as a `ScatterUpdate` along axis 0: the indices are the constant offsets plus the scalar
/// index, so a literal index is a constant the vendor compiler folds and a runtime index is read from its value.
/// When `axis > 0`, the leading axes `0..=axis` of both operands are flattened into axis 0 (`[outer * len,
/// ..tail]` and `[outer * extent, ..tail]`, with offsets `o * len + step` for `o in 0..outer, step in 0..extent`)
/// and reshaped back afterwards: `vpux-compiler` 8.3's `ResolveScatterUpdateByTranspose` + `UpstreamSlice`
/// miscomputes the slice offset when `ScatterUpdate` on `axis > 0` is fed by `Slice(Transpose(...))` (as in a
/// multi-row contiguous KV cache write).
fn lower_update_slice(
    e: &mut Emitter,
    node: &VpuNode,
    name: &str,
    operands: &[Port],
    shapes: &[Vec<usize>],
    axis: usize,
) -> Port {
    let elem = node.out.elem;
    let len = shapes[0][axis];
    let extent = shapes[1][axis];
    if axis == 0 {
        let range: Vec<u8> = (0..extent as i32).flat_map(i32::to_le_bytes).collect();
        let range = e.const_layer("i32", "I32", &[extent], &range);
        let indices_ty = VpuTensor {
            elem: VpuElem::I32,
            shape: vec![extent],
        };
        let indices = e.op_layer(
            &format!("{name}_indices"),
            "Add",
            "opset1",
            r#"<data auto_broadcast="numpy"/>"#,
            &[(range, "I32"), (operands[2].clone(), operands[2].precision)],
            &indices_ty,
        );
        let axis_const = e.i64_const(&[0], true);
        return e.op_layer(
            name,
            "ScatterUpdate",
            "opset3",
            "",
            &[
                (operands[0].clone(), operands[0].precision),
                (indices, "I32"),
                (operands[1].clone(), operands[1].precision),
                (axis_const, "I64"),
            ],
            &node.out,
        );
    }
    let outer: usize = shapes[0][..axis].iter().product();
    let tail = &shapes[0][axis + 1..];
    let flat_shape = |rows: usize| {
        let mut s = Vec::with_capacity(1 + tail.len());
        s.push(rows);
        s.extend_from_slice(tail);
        s
    };
    let data_flat_ty = VpuTensor {
        elem,
        shape: flat_shape(outer * len),
    };
    let update_flat_ty = VpuTensor {
        elem,
        shape: flat_shape(outer * extent),
    };
    let data_shape = e.i64_vec(&data_flat_ty.shape);
    let data_flat = e.op_layer(
        &format!("{name}_data"),
        "Reshape",
        "opset1",
        r#"<data special_zero="false"/>"#,
        &[
            (operands[0].clone(), operands[0].precision),
            (data_shape, "I64"),
        ],
        &data_flat_ty,
    );
    let update_shape = e.i64_vec(&update_flat_ty.shape);
    let update_flat = e.op_layer(
        &format!("{name}_update"),
        "Reshape",
        "opset1",
        r#"<data special_zero="false"/>"#,
        &[
            (operands[1].clone(), operands[1].precision),
            (update_shape, "I64"),
        ],
        &update_flat_ty,
    );
    let offsets: Vec<u8> = (0..outer)
        .flat_map(|o| (0..extent).map(move |step| ((o * len + step) as i32).to_le_bytes()))
        .flatten()
        .collect();
    let offsets = e.const_layer("i32", "I32", &[outer * extent], &offsets);
    let indices_ty = VpuTensor {
        elem: VpuElem::I32,
        shape: vec![outer * extent],
    };
    let indices = e.op_layer(
        &format!("{name}_indices"),
        "Add",
        "opset1",
        r#"<data auto_broadcast="numpy"/>"#,
        &[
            (offsets, "I32"),
            (operands[2].clone(), operands[2].precision),
        ],
        &indices_ty,
    );
    let axis_const = e.i64_const(&[0], true);
    let scattered = e.op_layer(
        &format!("{name}_scattered"),
        "ScatterUpdate",
        "opset3",
        "",
        &[
            (data_flat, elem.precision()),
            (indices, "I32"),
            (update_flat, elem.precision()),
            (axis_const, "I64"),
        ],
        &data_flat_ty,
    );
    let out_shape = e.i64_vec(&node.out.shape);
    e.op_layer(
        name,
        "Reshape",
        "opset1",
        r#"<data special_zero="false"/>"#,
        &[(scattered, elem.precision()), (out_shape, "I64")],
        &node.out,
    )
}

/// Poot's greedy pick. A value is finite here when its magnitude is below the second operand (a NaN compares
/// false against everything, so it is not); `bad` is 1 for every other value. A stable `TopK` of one keeps the
/// first of equal elements, so it yields the lowest index of the largest value, and over `bad` the lowest index
/// of a value that is not finite. A row with one picks token 0 and flags that index; the rest flag -1.
/// The device rows (`vpu_greedy`, NPU4) measure ties and NaN over 151,936 values, and signed zeros, saturated
/// overflows and logits of 65504 over fewer. An infinity is not below the edge either; no row puts one into a
/// pick on the device.
fn lower_greedy_pick(
    e: &mut Emitter,
    node: &VpuNode,
    name: &str,
    operands: &[Port],
    shape: &[usize],
    elem: VpuElem,
) -> Port {
    let axis = shape.len() - 1;
    let (values, edge) = (&operands[0], &operands[1]);
    let tensor = |elem: VpuElem, last: usize| {
        let mut shape = shape.to_vec();
        shape[axis] = last;
        VpuTensor { elem, shape }
    };
    let every = tensor(elem, shape[axis]);
    let one_each = tensor(elem, 1);
    let one_index = tensor(VpuElem::I32, 1);
    let broadcast = r#"<data auto_broadcast="numpy"/>"#;
    let magnitude = e.op_layer(
        &format!("{name}_magnitude"),
        "Abs",
        "opset1",
        "",
        &[(values.clone(), values.precision)],
        &every,
    );
    let finite = e.op_layer_as(
        &format!("{name}_finite"),
        "Less",
        "opset1",
        broadcast,
        &[
            (magnitude, elem.precision()),
            (edge.clone(), edge.precision),
        ],
        &Output {
            precision: "BOOL",
            tensor: &every,
        },
    );
    let zero = e.float_const(elem, 0.0);
    let one = e.float_const(elem, 1.0);
    let bad = e.op_layer(
        &format!("{name}_bad"),
        "Select",
        "opset1",
        broadcast,
        &[
            (finite, "BOOL"),
            (zero, elem.precision()),
            (one, elem.precision()),
        ],
        &every,
    );
    let (_, largest) = e.top_one(&format!("{name}_largest"), values, axis, &one_each);
    let (worst, first_bad) = e.top_one(&format!("{name}_first_bad"), &bad, axis, &one_each);
    let half = e.float_const(elem, 0.5);
    let flagged = e.op_layer_as(
        &format!("{name}_flagged"),
        "Greater",
        "opset1",
        broadcast,
        &[(worst, elem.precision()), (half, elem.precision())],
        &Output {
            precision: "BOOL",
            tensor: &one_index,
        },
    );
    let zero_token = e.const_layer("i32", "I32", &[], &0i32.to_le_bytes());
    let no_flag = e.const_layer("i32", "I32", &[], &(-1i32).to_le_bytes());
    let choose = |e: &mut Emitter, what: &str, then: Port, otherwise: Port| {
        e.op_layer(
            &format!("{name}_{what}"),
            "Select",
            "opset1",
            broadcast,
            &[(flagged.clone(), "BOOL"), (then, "I32"), (otherwise, "I32")],
            &one_index,
        )
    };
    let token = choose(e, "token", zero_token, largest);
    let flag = choose(e, "flag", first_bad, no_flag);
    e.op_layer(
        name,
        "Concat",
        "opset1",
        &format!(r#"<data axis="{axis}"/>"#),
        &[(token, "I32"), (flag, "I32")],
        &node.out,
    )
}

/// A row write. OpenVINO's `ScatterUpdate` writes every index it is given and has no index that writes
/// nothing, so the tensor is extended by one scratch row (a copy of its first, which costs no constant), a
/// `Select` sends a padding slot (a negative word) there and keeps every row slot, and the scratch row is sliced
/// off again. Several padding rows write the scratch row; which of them wins does not matter, because it is
/// dropped. The remap is a `Select` and not an arithmetic one: on NPU4 (driver compiler 8.3) the same graph
/// remapping with `FloorMod(slots, rows + 1)` ran bit exact when every slot named a row and lost the device
/// when one was `-1`, so that remap evidently did not send `-1` to the scratch row.
fn lower_scatter_update(
    e: &mut Emitter,
    node: &VpuNode,
    name: &str,
    operands: &[Port],
    shapes: &[Vec<usize>],
    scratch_slot: i32,
) -> Port {
    let (data, updates, slots) = (&operands[0], &operands[1], &operands[2]);
    let rows = shapes[0][0];
    let of_rows = |rows: usize| {
        let mut shape = shapes[0].clone();
        shape[0] = rows;
        VpuTensor {
            elem: node.out.elem,
            shape,
        }
    };
    // `Slice` of `0..end` along the leading axis.
    let leading = |e: &mut Emitter, name: &str, from: &Port, end: usize, out: &VpuTensor| {
        let mut ins = vec![(from.clone(), from.precision)];
        for aux in [0, end, 1, 0] {
            ins.push((e.i64_vec(&[aux]), "I64"));
        }
        e.op_layer(name, "Slice", "opset8", "", &ins, out)
    };
    let scratch = leading(e, &format!("{name}_scratch"), data, 1, &of_rows(1));
    let extended_ty = of_rows(rows + 1);
    let extended = e.op_layer(
        &format!("{name}_extended"),
        "Concat",
        "opset1",
        r#"<data axis="0"/>"#,
        &[
            (data.clone(), data.precision),
            (scratch, node.out.elem.precision()),
        ],
        &extended_ty,
    );
    let indices_ty = VpuTensor {
        elem: VpuElem::I32,
        shape: shapes[2].clone(),
    };
    let zero = e.const_layer("i32", "I32", &[], &0i32.to_le_bytes());
    let is_row = e.op_layer_as(
        &format!("{name}_is_row"),
        "GreaterEqual",
        "opset1",
        r#"<data auto_broadcast="numpy"/>"#,
        &[(slots.clone(), slots.precision), (zero, "I32")],
        &Output {
            precision: "BOOL",
            tensor: &indices_ty,
        },
    );
    let spare = e.const_layer("i32", "I32", &[], &scratch_slot.to_le_bytes());
    let indices = e.op_layer(
        &format!("{name}_indices"),
        "Select",
        "opset1",
        r#"<data auto_broadcast="numpy"/>"#,
        &[
            (is_row, "BOOL"),
            (slots.clone(), slots.precision),
            (spare, "I32"),
        ],
        &indices_ty,
    );
    let axis = e.i64_const(&[0], true);
    let written = e.op_layer(
        &format!("{name}_written"),
        "ScatterUpdate",
        "opset3",
        "",
        &[
            (extended, node.out.elem.precision()),
            (indices, "I32"),
            (updates.clone(), updates.precision),
            (axis, "I64"),
        ],
        &extended_ty,
    );
    leading(e, name, &written, rows, &node.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(elem: VpuElem, shape: &[usize]) -> VpuTensor {
        VpuTensor {
            elem,
            shape: shape.to_vec(),
        }
    }

    fn region(nodes: Vec<VpuNode>, outputs: Vec<VpuValue>) -> VpuRegion {
        VpuRegion {
            name: "r".into(),
            inputs: vec![
                VpuInput {
                    name: "a".into(),
                    tensor: tensor(VpuElem::F16, &[2, 3]),
                },
                VpuInput {
                    name: "b".into(),
                    tensor: tensor(VpuElem::F16, &[3, 4]),
                },
            ],
            nodes,
            outputs,
        }
    }

    fn node(op: VpuOp, inputs: &[u32], out: VpuTensor) -> VpuNode {
        VpuNode {
            origin: 9,
            op,
            inputs: inputs.iter().map(|&i| VpuValue(i)).collect(),
            out,
        }
    }

    /// Every op emits its one opset layer type with the version and attributes the op takes.
    /// Mutation: emit `MatMul` with `transpose_b="true"`; this row fails on the attribute.
    #[test]
    fn each_op_emits_its_opset_layer() {
        let cases = [
            (
                node(VpuOp::Add, &[0, 0], tensor(VpuElem::F16, &[2, 3])),
                r#"type="Add" version="opset1"><data auto_broadcast="numpy"/>"#,
            ),
            (
                node(VpuOp::MatMul, &[0, 1], tensor(VpuElem::F16, &[2, 4])),
                r#"type="MatMul" version="opset1"><data transpose_a="false" transpose_b="false"/>"#,
            ),
            (
                node(VpuOp::Exp, &[0], tensor(VpuElem::F16, &[2, 3])),
                r#"type="Exp" version="opset1">"#,
            ),
            (
                node(VpuOp::Broadcast, &[0], tensor(VpuElem::F16, &[5, 2, 3])),
                r#"type="Broadcast" version="opset3"><data mode="numpy"/>"#,
            ),
            (
                node(
                    VpuOp::Concat { axis: 1 },
                    &[0, 0],
                    tensor(VpuElem::F16, &[2, 6]),
                ),
                r#"type="Concat" version="opset1"><data axis="1"/>"#,
            ),
            (
                node(VpuOp::Convert, &[0], tensor(VpuElem::F32, &[2, 3])),
                r#"type="Convert" version="opset1"><data destination_type="f32"/>"#,
            ),
            (
                node(VpuOp::Subtract, &[0, 0], tensor(VpuElem::F16, &[2, 3])),
                r#"type="Subtract" version="opset1"><data auto_broadcast="numpy"/>"#,
            ),
            (
                node(VpuOp::Divide, &[0, 0], tensor(VpuElem::F16, &[2, 3])),
                r#"type="Divide" version="opset1"><data auto_broadcast="numpy"/>"#,
            ),
            (
                node(
                    VpuOp::ScaledDivide { negative: false },
                    &[0, 0],
                    tensor(VpuElem::F16, &[2, 3]),
                ),
                r#"type="Greater" version="opset1"><data auto_broadcast="numpy"/>"#,
            ),
            (
                node(
                    VpuOp::ScaledDivide { negative: true },
                    &[0, 0],
                    tensor(VpuElem::F16, &[2, 3]),
                ),
                r#"type="Less" version="opset1"><data auto_broadcast="numpy"/>"#,
            ),
            (
                node(VpuOp::Maximum, &[0, 0], tensor(VpuElem::F16, &[2, 3])),
                r#"type="Maximum" version="opset1"><data auto_broadcast="numpy"/>"#,
            ),
            (
                node(VpuOp::Negative, &[0], tensor(VpuElem::F16, &[2, 3])),
                r#"type="Negative" version="opset1">"#,
            ),
            (
                node(VpuOp::Sqrt, &[0], tensor(VpuElem::F16, &[2, 3])),
                r#"type="Sqrt" version="opset1">"#,
            ),
            (
                node(
                    VpuOp::ReduceMax {
                        axis: 1,
                        keepdim: false,
                    },
                    &[0],
                    tensor(VpuElem::F16, &[2]),
                ),
                r#"type="ReduceMax" version="opset1"><data keep_dims="false"/>"#,
            ),
            (
                node(VpuOp::Reshape, &[0], tensor(VpuElem::F16, &[6])),
                r#"type="Reshape" version="opset1"><data special_zero="false"/>"#,
            ),
        ];
        for (node, fragment) in cases {
            let ir = emit_vpu(&region(vec![node], vec![VpuValue(2)])).unwrap();
            assert!(ir.xml.contains(fragment), "{fragment} not in {}", ir.xml);
        }
    }

    /// A malformed region is a typed error, not text the vendor compiler then rejects.
    /// Mutation: drop the defined-before-use check in `lower_node`; the first row indexes an absent port.
    #[test]
    fn a_malformed_region_is_a_typed_error() {
        let add = |inputs: &[u32]| node(VpuOp::Add, inputs, tensor(VpuElem::F16, &[2, 3]));
        let result = |nodes, outputs| emit_vpu(&region(nodes, outputs)).unwrap_err();
        assert_eq!(
            result(vec![add(&[0, 7])], vec![VpuValue(2)]),
            VpuEmitError::UndefinedOperand {
                origin: 9,
                value: 7
            }
        );
        assert_eq!(
            result(vec![add(&[0])], vec![VpuValue(2)]),
            VpuEmitError::OperandCount {
                origin: 9,
                op: VpuOp::Add,
                expected: 2,
                actual: 1
            }
        );
        assert_eq!(
            result(vec![add(&[0, 0])], vec![VpuValue(5)]),
            VpuEmitError::UndefinedResult { value: 5 }
        );
        assert_eq!(result(vec![add(&[0, 0])], vec![]), VpuEmitError::NoResult);
    }

    /// An axis, permutation or slice range outside the operand's shape is refused before any text exists.
    #[test]
    fn op_parameters_must_fit_the_operand() {
        let out = tensor(VpuElem::F16, &[2, 3]);
        for op in [
            VpuOp::ReduceSum {
                axis: 2,
                keepdim: false,
            },
            VpuOp::Transpose { perm: vec![0, 0] },
            VpuOp::Transpose { perm: vec![1] },
            VpuOp::Slice {
                axis: 0,
                start: 1,
                end: 3,
            },
            VpuOp::Slice {
                axis: 0,
                start: 2,
                end: 1,
            },
            VpuOp::Concat { axis: 2 },
            VpuOp::ReduceMax {
                axis: 2,
                keepdim: true,
            },
            VpuOp::DynamicUpdateSlice { axis: 2 },
            // The slot map of these operands is not rank one.
            VpuOp::ScatterUpdate,
            // The edge of these operands is not a scalar.
            VpuOp::GreedyPick,
        ] {
            let operands = vec![0; op.arity().unwrap_or(2)];
            let error = emit_vpu(&region(
                vec![node(op.clone(), &operands, out.clone())],
                vec![VpuValue(2)],
            ));
            assert!(
                matches!(error, Err(VpuEmitError::ParameterOutOfRange { .. })),
                "{op:?}: {error:?}"
            );
        }
    }

    /// Every layer name `layers()` reports is a layer of the emitted text, for a region holding two scalar
    /// literals and a `Ge` (the vendor compiler is asked about exactly these names).
    /// Mutation: filter nothing in `layers()`; three layers are reported, not the `Ge` alone.
    #[test]
    fn every_reported_layer_is_in_the_emitted_text() {
        let r = region(
            vec![
                node(
                    VpuOp::Scalar(VpuScalar::I32(3)),
                    &[],
                    tensor(VpuElem::I32, &[]),
                ),
                node(
                    VpuOp::Scalar(VpuScalar::F16(0x3c00)),
                    &[],
                    tensor(VpuElem::F16, &[]),
                ),
                node(VpuOp::GreaterEqual, &[0, 3], tensor(VpuElem::F16, &[2, 3])),
            ],
            vec![VpuValue(4)],
        );
        let xml = emit_vpu(&r).unwrap().xml;
        let reported: Vec<_> = r.layers().collect();
        assert_eq!(reported.len(), 1, "only the Ge: {reported:?}");
        for (name, _) in reported {
            assert!(
                xml.contains(&format!(r#"name="{name}""#)),
                "{name} in {xml}"
            );
        }
    }

    /// A row write extends the tensor by one scratch row, copied from the tensor itself, selects that row for
    /// every negative slot, scatters, and slices the scratch row off. The blob holds the slice bounds, the zero
    /// a slot is compared with, the scratch row's slot (4 for four rows) and the scatter's axis, and no row of
    /// constants. The tensors are the words an F32 write crosses the device as.
    /// Mutation: pass `rows - 1` as the scratch slot in `lower_scatter_update`; the constant is 3, and a
    /// padding row would land on the tensor's last row.
    #[test]
    fn a_row_write_sends_padding_to_a_scratch_row_and_drops_it() {
        let input = |name: &str, elem, shape: &[usize]| VpuInput {
            name: name.into(),
            tensor: tensor(elem, shape),
        };
        let r = VpuRegion {
            name: "write".into(),
            inputs: vec![
                input("a", VpuElem::I32, &[4, 2]),
                input("b", VpuElem::I32, &[3, 2]),
                input("c", VpuElem::I32, &[3]),
            ],
            nodes: vec![node(
                VpuOp::ScatterUpdate,
                &[0, 1, 2],
                tensor(VpuElem::I32, &[4, 2]),
            )],
            outputs: vec![VpuValue(3)],
        };
        let ir = emit_vpu(&r).unwrap();
        let layers: Vec<_> = ir
            .xml
            .split("<layer ")
            .skip(1)
            .map(|layer| {
                let attribute = |name: &str| {
                    let from = layer.split_once(&format!("{name}=\"")).unwrap().1;
                    from.split_once('"').unwrap().0.to_owned()
                };
                (attribute("type"), attribute("name"))
            })
            .filter(|(kind, _)| !["Parameter", "Const", "Result"].contains(&kind.as_str()))
            .collect();
        let layers: Vec<_> = layers
            .iter()
            .map(|(kind, name)| (kind.as_str(), name.as_str()))
            .collect();
        assert_eq!(
            layers,
            [
                ("Slice", "v9_scratch"),
                ("Concat", "v9_extended"),
                ("GreaterEqual", "v9_is_row"),
                ("Select", "v9_indices"),
                ("ScatterUpdate", "v9_written"),
                ("Slice", "v9"),
            ]
        );
        let i64s =
            |values: &[i64]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        // Each slice's start, end, step and axis; between them the zero, the scratch slot and the scatter's axis.
        let mut blob = i64s(&[0, 1, 1, 0]);
        blob.extend_from_slice(&0i32.to_le_bytes());
        blob.extend_from_slice(&4i32.to_le_bytes());
        blob.extend(i64s(&[0, 0, 4, 1, 0]));
        assert_eq!(ir.weights, blob);
    }

    /// The greedy pick over `[2, 5]` values: the finiteness test against the edge operand, a stable `TopK` over
    /// the values and another over the flags of the values that are not finite, and the two selects that make the
    /// pair, concatenated on the last axis. The blob holds the edge, the 0 and 1 the flags are chosen from, one
    /// `k` for each `TopK`, the 0.5 a row's worst flag is compared with, and the token of a flagged row and the
    /// flag of a clean one.
    /// Mutation: give `top_one` `stable="false"`; the pinned `TopK` text differs. Mutation: take the flag from
    /// the largest value's index (`first_bad` to `largest` in the flag's select); the pinned edges differ.
    #[test]
    fn a_greedy_pick_is_two_stable_top_ones_over_the_values_and_their_non_finite_flags() {
        let r = VpuRegion {
            name: "pick".into(),
            inputs: vec![VpuInput {
                name: "a".into(),
                tensor: tensor(VpuElem::F32, &[2, 5]),
            }],
            nodes: vec![
                node(
                    VpuOp::Scalar(VpuScalar::F32(65504.0f32.to_bits())),
                    &[],
                    tensor(VpuElem::F32, &[]),
                ),
                node(VpuOp::GreedyPick, &[0, 1], tensor(VpuElem::I32, &[2, 2])),
            ],
            outputs: vec![VpuValue(2)],
        };
        let ir = emit_vpu(&r).unwrap();
        let layers: Vec<_> = ir
            .xml
            .split("<layer ")
            .skip(1)
            .map(|layer| {
                let attribute = |name: &str| {
                    let from = layer.split_once(&format!("{name}=\"")).unwrap().1;
                    from.split_once('"').unwrap().0.to_owned()
                };
                (attribute("type"), attribute("name"))
            })
            .filter(|(kind, _)| !["Parameter", "Const", "Result"].contains(&kind.as_str()))
            .collect();
        let layers: Vec<_> = layers
            .iter()
            .map(|(kind, name)| (kind.as_str(), name.as_str()))
            .collect();
        assert_eq!(
            layers,
            [
                ("Abs", "v9_magnitude"),
                ("Less", "v9_finite"),
                ("Select", "v9_bad"),
                ("TopK", "v9_largest"),
                ("TopK", "v9_first_bad"),
                ("Greater", "v9_flagged"),
                ("Select", "v9_token"),
                ("Select", "v9_flag"),
                ("Concat", "v9"),
            ]
        );
        assert_eq!(
            ir.xml
                .matches(r#"type="TopK" version="opset11"><data axis="1" mode="max" sort="value" stable="true" index_element_type="i32"/>"#)
                .count(),
            2,
            "{}",
            ir.xml
        );
        // The edges of the pick's selects: the token is the largest value's index unless flagged, the flag the
        // first flagged index. Layer ids follow emission order.
        let id = |name: &str| {
            let from = ir.xml.split(&format!(r#"name="{name}""#)).next().unwrap();
            let id = from.rsplit_once(r#"<layer id=""#).unwrap().1;
            id.split_once('"').unwrap().0.to_owned()
        };
        let edge = |from: &str, port: usize, to: &str, into: usize| {
            format!(
                r#"<edge from-layer="{}" from-port="{port}" to-layer="{}" to-port="{into}"/>"#,
                id(from),
                id(to)
            )
        };
        for want in [
            edge("v9_largest", 3, "v9_token", 2),
            edge("v9_first_bad", 3, "v9_flag", 1),
            edge("v9_first_bad", 2, "v9_flagged", 0),
        ] {
            assert!(ir.xml.contains(&want), "{want} not in {}", ir.xml);
        }
        let mut blob = 65504.0f32.to_le_bytes().to_vec();
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&1.0f32.to_le_bytes());
        blob.extend_from_slice(&1i64.to_le_bytes());
        blob.extend_from_slice(&1i64.to_le_bytes());
        blob.extend_from_slice(&0.5f32.to_le_bytes());
        blob.extend_from_slice(&0i32.to_le_bytes());
        blob.extend_from_slice(&(-1i32).to_le_bytes());
        assert_eq!(ir.weights, blob);
    }

    /// A `DynamicUpdateSlice` on `axis > 0` flattens the leading axes `0..=axis` of both operands into axis 0
    /// (`[outer * len, ..tail]` and `[outer * extent, ..tail]`), scatters along axis 0 at `o * len + step +
    /// index`, and reshapes back to the output shape.
    /// Mutation: emit `ScatterUpdate` directly on `axis` without flattening; the layer list holds no `Reshape`
    /// and the axis constant is `2` instead of `0`.
    #[test]
    fn a_non_leading_dynamic_update_slice_flattens_into_an_axis_zero_scatter() {
        let input = |name: &str, elem, shape: &[usize]| VpuInput {
            name: name.into(),
            tensor: tensor(elem, shape),
        };
        let r = VpuRegion {
            name: "dus_axis2".into(),
            inputs: vec![
                input("cache", VpuElem::F16, &[1, 2, 5, 4]),
                input("part", VpuElem::F16, &[1, 2, 2, 4]),
                input("pos", VpuElem::I32, &[]),
            ],
            nodes: vec![node(
                VpuOp::DynamicUpdateSlice { axis: 2 },
                &[0, 1, 2],
                tensor(VpuElem::F16, &[1, 2, 5, 4]),
            )],
            outputs: vec![VpuValue(3)],
        };
        let ir = emit_vpu(&r).unwrap();
        let layers: Vec<_> = ir
            .xml
            .split("<layer ")
            .skip(1)
            .map(|layer| {
                let attribute = |name: &str| {
                    let from = layer.split_once(&format!("{name}=\"")).unwrap().1;
                    from.split_once('"').unwrap().0.to_owned()
                };
                (attribute("type"), attribute("name"))
            })
            .filter(|(kind, _)| !["Parameter", "Const", "Result"].contains(&kind.as_str()))
            .collect();
        assert_eq!(
            layers
                .iter()
                .map(|(k, n)| (k.as_str(), n.as_str()))
                .collect::<Vec<_>>(),
            [
                ("Reshape", "v9_data"),
                ("Reshape", "v9_update"),
                ("Add", "v9_indices"),
                ("ScatterUpdate", "v9_scattered"),
                ("Reshape", "v9"),
            ]
        );
        let i64s =
            |values: &[i64]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let i32s =
            |values: &[i32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut want_blob = Vec::new();
        want_blob.extend(i64s(&[10, 4]));
        want_blob.extend(i64s(&[4, 4]));
        want_blob.extend(i32s(&[0, 1, 5, 6]));
        want_blob.extend(i64s(&[0]));
        want_blob.extend(i64s(&[1, 2, 5, 4]));
        assert_eq!(ir.weights, want_blob);
        assert_eq!(r.layers().collect::<Vec<_>>(), [("v9".to_string(), 9)]);
        assert_eq!(r.output_names().collect::<Vec<_>>(), ["v9"]);
    }

    /// An `Add` of two tensors where at least one is narrower than the sum expands each narrower operand with an
    /// explicit `Broadcast` (`opset3`) to the sum's shape and marks the `Add` `auto_broadcast="none"`, sharing one
    /// target-shape constant when both operands expand. A rank-0 scalar operand stays `auto_broadcast="numpy"` so
    /// constant folding does not materialize a full-tensor constant in the weight blob.
    /// Mutation: lower `VpuOp::Add` with `binary(e, &name, "Add")`; the narrower-tensor cases emit no `Broadcast`
    /// and leave `auto_broadcast="numpy"`.
    #[test]
    fn an_add_of_unequal_tensors_expands_the_narrower_operand_before_the_add() {
        let input = |name: &str, elem, shape: &[usize]| VpuInput {
            name: name.into(),
            tensor: tensor(elem, shape),
        };
        let non_aux_layers = |xml: &str| -> Vec<(String, String)> {
            xml.split("<layer ")
                .skip(1)
                .map(|layer| {
                    let attribute = |name: &str| {
                        let from = layer.split_once(&format!("{name}=\"")).unwrap().1;
                        from.split_once('"').unwrap().0.to_owned()
                    };
                    (attribute("type"), attribute("name"))
                })
                .filter(|(kind, _)| !["Parameter", "Const", "Result"].contains(&kind.as_str()))
                .collect()
        };
        let i64s =
            |values: &[i64]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };

        // Masked GQA score add: `[2, 14, 8, 16] + [2, 1, 8, 16] -> [2, 14, 8, 16]`.
        let masked_gqa = VpuRegion {
            name: "mask_add".into(),
            inputs: vec![
                input("scores", VpuElem::F16, &[2, 14, 8, 16]),
                input("mask", VpuElem::F16, &[2, 1, 8, 16]),
            ],
            nodes: vec![node(
                VpuOp::Add,
                &[0, 1],
                tensor(VpuElem::F16, &[2, 14, 8, 16]),
            )],
            outputs: vec![VpuValue(2)],
        };
        let ir = emit_vpu(&masked_gqa).unwrap();
        let kinds: Vec<_> = non_aux_layers(&ir.xml);
        assert_eq!(
            kinds
                .iter()
                .map(|(k, n)| (k.as_str(), n.as_str()))
                .collect::<Vec<_>>(),
            [("Broadcast", "v9_rhs"), ("Add", "v9")]
        );
        assert!(
            ir.xml.contains(
                r#"name="v9_rhs" type="Broadcast" version="opset3"><data mode="numpy"/>"#
            ),
            "{}",
            ir.xml
        );
        assert!(
            ir.xml
                .contains(r#"name="v9" type="Add" version="opset1"><data auto_broadcast="none"/>"#),
            "{}",
            ir.xml
        );
        assert_eq!(ir.weights, i64s(&[2, 14, 8, 16]));
        assert_eq!(
            masked_gqa.layers().collect::<Vec<_>>(),
            [("v9".to_string(), 9)]
        );
        assert_eq!(masked_gqa.output_names().collect::<Vec<_>>(), ["v9"]);

        // Both operands narrower than the sum: one shared target-shape constant.
        let both = VpuRegion {
            name: "both_add".into(),
            inputs: vec![
                input("lhs", VpuElem::F16, &[2, 1, 4]),
                input("rhs", VpuElem::F16, &[1, 3, 4]),
            ],
            nodes: vec![node(VpuOp::Add, &[0, 1], tensor(VpuElem::F16, &[2, 3, 4]))],
            outputs: vec![VpuValue(2)],
        };
        let ir = emit_vpu(&both).unwrap();
        let kinds = non_aux_layers(&ir.xml);
        assert_eq!(
            kinds
                .iter()
                .map(|(k, n)| (k.as_str(), n.as_str()))
                .collect::<Vec<_>>(),
            [
                ("Broadcast", "v9_lhs"),
                ("Broadcast", "v9_rhs"),
                ("Add", "v9"),
            ]
        );
        assert_eq!(ir.weights, i64s(&[2, 3, 4]));

        // Rank-0 scalar operand: keeps `auto_broadcast="numpy"` without materializing a dense constant.
        let scalar = VpuRegion {
            name: "scalar_add".into(),
            inputs: vec![input("x", VpuElem::F16, &[2, 3])],
            nodes: vec![
                node(
                    VpuOp::Scalar(VpuScalar::F16(0x3c00)),
                    &[],
                    tensor(VpuElem::F16, &[]),
                ),
                node(VpuOp::Add, &[0, 1], tensor(VpuElem::F16, &[2, 3])),
            ],
            outputs: vec![VpuValue(2)],
        };
        let ir = emit_vpu(&scalar).unwrap();
        let kinds = non_aux_layers(&ir.xml);
        assert_eq!(
            kinds
                .iter()
                .map(|(k, n)| (k.as_str(), n.as_str()))
                .collect::<Vec<_>>(),
            [("Add", "v9")]
        );
        assert!(
            ir.xml.contains(
                r#"name="v9" type="Add" version="opset1"><data auto_broadcast="numpy"/>"#
            ),
            "{}",
            ir.xml
        );
        assert_eq!(ir.weights, 0x3c00u16.to_le_bytes());
    }

    /// The same region always yields the same text and blob: the vendor blob is cached under it.
    #[test]
    fn emission_is_deterministic() {
        let r = region(
            vec![node(VpuOp::Exp, &[0], tensor(VpuElem::F16, &[2, 3]))],
            vec![VpuValue(2)],
        );
        assert_eq!(emit_vpu(&r), emit_vpu(&r));
    }
}
