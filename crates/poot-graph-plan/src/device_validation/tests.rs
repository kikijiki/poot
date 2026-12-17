use poot_graph_ir::{
    Atom, Builder, Eqn, Scalar, Storage, TensorType, Traced, ValidationId, ValueMeta,
};
use poot_graph_ir::{ElementwiseBinOp, ElementwiseUnOp, OpKind, RedOp};
use poot_tensor::DType;

use super::*;

const MAX: f32 = f32::MAX;

/// `1 - Ge(x, -MAX) * Ge(-x, -MAX)`: one invalid flag per lane, 1 for NaN and both infinities.
fn nonfinite_flags(b: &Builder, x: Traced) -> Traced {
    let not_below = b
        .binary_scalar(ElementwiseBinOp::Ge, x, Scalar::F32(-MAX))
        .unwrap();
    let negated = b.unary(ElementwiseUnOp::Neg, x).unwrap();
    let not_above = b
        .binary_scalar(ElementwiseBinOp::Ge, negated, Scalar::F32(-MAX))
        .unwrap();
    let finite = b
        .binary(ElementwiseBinOp::Mul, not_below, not_above)
        .unwrap();
    let negative = b
        .binary_scalar(ElementwiseBinOp::Mul, finite, Scalar::F32(-1.0))
        .unwrap();
    b.binary_scalar(ElementwiseBinOp::Add, negative, Scalar::F32(1.0))
        .unwrap()
}

fn rejection(result: Result<(), PlanError>) -> (ValidationId, ValueId, DeviceWitnessRejection) {
    match result {
        Err(PlanError::ValidationWitnessNotCanonical { id, value, reason }) => (id, value, reason),
        other => panic!("expected a noncanonical witness, got {other:?}"),
    }
}

#[test]
fn device_witness_admits_spec_recipes() {
    let b = Builder::for_tests();
    let weight = b.constant("weight", TensorType::f32(vec![4, 3])).unwrap();
    let activation = b
        .constant("activation", TensorType::f32(vec![2, 4]))
        .unwrap();
    let logits = b.matmul(activation, weight).unwrap();

    // Nonfinite router logits, reduced to one lane.
    let flags = nonfinite_flags(&b, logits);
    let flat = b.reshape(flags, vec![6]).unwrap();
    let nonfinite = b.reduce(RedOp::Max, flat, 0, true).unwrap();

    // A nonpositive selected-score sum: Ge(-sum, 0).
    let sum = b.reduce(RedOp::Sum, logits, 1, false).unwrap();
    let negated = b.unary(ElementwiseUnOp::Neg, sum).unwrap();
    let nonpositive = b
        .binary_scalar(ElementwiseBinOp::Ge, negated, Scalar::F32(0.0))
        .unwrap();

    // Exact I32 selector bounds for 3 experts, cast to F32 before the count is reduced.
    let raw = b
        .constant("raw", TensorType::new(vec![4], DType::I32))
        .unwrap();
    let at_least_zero = b
        .binary_scalar(ElementwiseBinOp::Ge, raw, Scalar::I32(0))
        .unwrap();
    let too_large = b
        .binary_scalar(ElementwiseBinOp::Ge, raw, Scalar::I32(3))
        .unwrap();
    let flipped = b
        .binary_scalar(ElementwiseBinOp::Mul, at_least_zero, Scalar::I32(-1))
        .unwrap();
    let below_zero = b
        .binary_scalar(ElementwiseBinOp::Add, flipped, Scalar::I32(1))
        .unwrap();
    let either = b.select(at_least_zero, too_large, below_zero).unwrap();
    let as_f32 = b.cast(either, DType::F32).unwrap();
    let bounds = b.reduce(RedOp::Sum, as_f32, 0, true).unwrap();

    let graph = poot_graph_ir::test_support::graph_fixtures::finish_with_validations(
        b,
        logits,
        &[
            (ValidationId(1), "nonfinite", nonfinite),
            (ValidationId(2), "nonpositive", nonpositive),
            (ValidationId(3), "bounds", bounds),
        ],
    )
    .unwrap();

    let packet = crate::device_validation::validation_packet_plan(&graph);
    admit_device_witnesses(&graph).unwrap();
    assert!(!packet.sources.is_empty());
    assert_eq!(
        packet
            .sources
            .iter()
            .map(|source| source.value)
            .collect::<Vec<_>>(),
        vec![nonfinite.id(), nonpositive.id(), bounds.id()]
    );
}

#[test]
fn device_witness_rejects_noncanonical_heads() {
    type Build = fn(&Builder, Traced, Traced) -> Traced;
    type Expect = fn(&DeviceWitnessRejection, ValueId, ValueId) -> bool;
    let cases: [(&str, Build, Expect); 7] = [
        (
            "exact float difference",
            |b, h, _| b.binary(ElementwiseBinOp::Sub, h, h).unwrap(),
            |reason, _, h| matches!(reason, DeviceWitnessRejection::UnsupportedOp { value, .. } if *value == h),
        ),
        (
            "graph input",
            |_, _, input| input,
            |reason, _, input| matches!(reason, DeviceWitnessRejection::GraphInput { value } if *value == input),
        ),
        (
            "fractional literal",
            |b, h, _| {
                let flag = b
                    .binary_scalar(ElementwiseBinOp::Ge, h, Scalar::F32(0.0))
                    .unwrap();
                b.binary_scalar(ElementwiseBinOp::Mul, flag, Scalar::F32(0.5))
                    .unwrap()
            },
            |reason, witness, _| matches!(reason, DeviceWitnessRejection::Literal { value, .. } if *value == witness),
        ),
        (
            "product above the bound",
            |b, h, _| {
                let flag = b
                    .binary_scalar(ElementwiseBinOp::Ge, h, Scalar::F32(0.0))
                    .unwrap();
                let at_bound = b
                    .binary_scalar(ElementwiseBinOp::Mul, flag, Scalar::F32(16_777_216.0))
                    .unwrap();
                b.binary_scalar(ElementwiseBinOp::Mul, at_bound, Scalar::F32(2.0))
                    .unwrap()
            },
            |reason, witness, _| matches!(reason, DeviceWitnessRejection::Bound { value, bound } if *value == witness && *bound == 1 << 25),
        ),
        (
            "sum over an extent above the bound",
            |b, _, _| {
                let wide = b
                    .constant("wide", TensorType::f32(vec![(1 << 24) + 1]))
                    .unwrap();
                let flag = b
                    .binary_scalar(ElementwiseBinOp::Ge, wide, Scalar::F32(0.0))
                    .unwrap();
                b.reduce(RedOp::Sum, flag, 0, true).unwrap()
            },
            |reason, witness, _| matches!(reason, DeviceWitnessRejection::Bound { value, bound } if *value == witness && *bound == (1 << 24) + 1),
        ),
        (
            "narrowing cast",
            |b, h, _| {
                let flag = b
                    .binary_scalar(ElementwiseBinOp::Ge, h, Scalar::F32(0.0))
                    .unwrap();
                let narrow = b.cast(flag, DType::BF16).unwrap();
                b.cast(narrow, DType::F32).unwrap()
            },
            |reason, witness, _| matches!(reason, DeviceWitnessRejection::CastDtype { value, from: DType::BF16, to: DType::F32 } if *value == witness),
        ),
        (
            "division",
            |b, h, _| {
                let flag = b
                    .binary_scalar(ElementwiseBinOp::Ge, h, Scalar::F32(0.0))
                    .unwrap();
                b.binary(ElementwiseBinOp::Div, flag, flag).unwrap()
            },
            |reason, witness, _| matches!(reason, DeviceWitnessRejection::UnsupportedOp { value, .. } if *value == witness),
        ),
    ];
    for (name, build, expect) in cases {
        let b = Builder::for_tests();
        let weight = b.constant("weight", TensorType::f32(vec![1, 1])).unwrap();
        let activation = b
            .constant("activation", TensorType::f32(vec![1, 1]))
            .unwrap();
        let h = b.matmul(activation, weight).unwrap();
        let input = b.constant("input", TensorType::f32(vec![1])).unwrap();
        let witness = build(&b, h, input);
        let graph = poot_graph_ir::test_support::graph_fixtures::finish_with_validations(
            b,
            h,
            &[(ValidationId(9), "witness", witness)],
        )
        .unwrap();
        let (id, value, reason) = rejection(admit_device_witnesses(&graph));
        assert_eq!((id, value), (ValidationId(9), witness.id()), "{name}");
        let blame = if name == "graph input" {
            input.id()
        } else {
            h.id()
        };
        assert!(expect(&reason, witness.id(), blame), "{name}: {reason:?}");
    }
}

/// The count domain is checked per value, not only where a `Cast` names a dtype. The graph is
/// hand-built because no traced graph can reach a narrow intermediate: the packet forces an F32
/// validation value, and `Cast`, the only dtype-changing admitted producer, rejects a narrow source itself.
#[test]
fn device_witness_rejects_a_narrow_intermediate() {
    let narrow = |shape: Vec<usize>| {
        ValueMeta::new(TensorType::new(shape, DType::BF16), Storage::Device, None)
    };
    let (x, mid, out) = (ValueId::new(0), ValueId::new(1), ValueId::new(2));
    let mut draft = poot_graph_ir::GraphEdit::new();
    let x_pushed = draft.push_const_input(ValueMeta::new(
        TensorType::new(vec![4], DType::BF16),
        Storage::Const,
        Some("x".into()),
    ));
    assert_eq!(x_pushed, x);
    draft.push_value(narrow(vec![4]));
    draft.push_value(narrow(vec![4]));
    draft.push_eqn(Eqn {
        op: OpKind::Binary(ElementwiseBinOp::Ge),
        inputs: vec![Atom::Value(x), Atom::Lit(Scalar::F32(0.0))],
        out: mid,
        layer: None,
    });
    draft.push_eqn(Eqn {
        op: OpKind::Binary(ElementwiseBinOp::Mul),
        inputs: vec![Atom::Value(mid), Atom::Value(mid)],
        out,
        layer: None,
    });
    draft.set_result(out);
    let graph = draft.commit().expect("the narrow chain is well formed");
    let mut walk = WitnessWalk::new(&graph);
    assert_eq!(
        walk.bound(out),
        Err(DeviceWitnessRejection::Dtype {
            value: out,
            dtype: DType::BF16
        })
    );
}

#[test]
fn device_witness_reports_the_first_declaration() {
    let b = Builder::for_tests();
    let first = b.constant("first", TensorType::f32(vec![1])).unwrap();
    let second = b.constant("second", TensorType::f32(vec![1])).unwrap();
    let graph = poot_graph_ir::test_support::graph_fixtures::finish_with_validations(
        b,
        first,
        &[
            (ValidationId(5), "second", second),
            (ValidationId(2), "first", first),
        ],
    )
    .unwrap();
    let (id, value, _) = rejection(admit_device_witnesses(&graph));
    assert_eq!((id, value), (ValidationId(5), second.id()));
}

#[test]
fn device_witness_admits_the_selector_bounds_chain() {
    // Card 372c's exact chain, emitted by the builder helper rather than rebuilt here, so this row
    // tracks the shape the authorization admits.
    let b = Builder::for_tests();
    let raw = b
        .constant("raw", TensorType::new(vec![4], DType::I32))
        .unwrap();
    let guard = b.guard_index_bounds(raw, 3).unwrap();
    let graph = poot_graph_ir::test_support::graph_fixtures::finish_with_validations(
        b,
        guard.guarded,
        &[(ValidationId(0), "bounds", guard.witness)],
    )
    .unwrap();

    let packet = crate::device_validation::validation_packet_plan(&graph);
    admit_device_witnesses(&graph).unwrap();
    assert_eq!(packet.layout.lane_count, 1);
    // The walk stops at the unsigned comparison, so the Gather that would produce the raw ids in a real
    // router is never classified. Bound: one flag per lane summed over 4 lanes.
    let mut walk = WitnessWalk::new(&graph);
    assert_eq!(walk.bound(guard.witness.id()).unwrap(), 4);
}

#[test]
fn device_witness_rejects_the_chain_above_the_exact_bound() {
    // The same chain over more lanes than an f32 can count exactly. The reduce is what grows the bound,
    // so this is the row that fails if the axis extent stops multiplying it.
    let lanes = (1usize << 24) + 1;
    let b = Builder::for_tests();
    let raw = b
        .constant("raw", TensorType::new(vec![lanes], DType::I32))
        .unwrap();
    let guard = b.guard_index_bounds(raw, 3).unwrap();
    let graph = poot_graph_ir::test_support::graph_fixtures::finish_with_validations(
        b,
        guard.guarded,
        &[(ValidationId(0), "bounds", guard.witness)],
    )
    .unwrap();

    let (id, value, reason) = rejection(admit_device_witnesses(&graph));
    assert_eq!(id, ValidationId(0));
    assert_eq!(value, guard.witness.id());
    assert_eq!(
        reason,
        DeviceWitnessRejection::Bound {
            value: guard.witness.id(),
            bound: lanes as u64,
        }
    );
}

/// Direct rows for the checks the production planner cannot reach with today's kernels: a body states
/// something no generator or shipped template emits (a zero extent, a matrix fragment, a declared subgroup, a
/// workgroup that is not a whole number of subgroups, an LDS array of an unmeasurable type). They guard the
/// day a generator or an imported asset does; the production-path rows are in `tests/generated_resources.rs`.
mod resources {
    use poot_kernel_ir::WorkgroupLocalDecl;
    use poot_kernel_ir::{
        BasicBlock, Body, Constant, Local, Operand, Place, Rvalue, Statement, Terminator, Ty,
        WmmaDtype, WmmaShape,
    };
    use poot_kernelgen::{FragmentUse, KernelRequirements};
    use poot_target::{DeviceCaps, MatrixUnits, Queried, SubgroupSupport};

    use crate::device_validation::{ResourceRefusal, validate_kernel_resources};

    fn body(workgroup: [u32; 3], statements: Vec<Statement>) -> Body {
        let mut body = Body::new(
            "k",
            0,
            vec![],
            vec![BasicBlock {
                statements,
                terminator: Terminator::Return,
            }],
        );
        body.workgroup_size = workgroup;
        body
    }

    fn fragment_statement() -> Statement {
        fragment_statement_of(WmmaDtype::F16)
    }

    fn fragment_statement_of(dtype: WmmaDtype) -> Statement {
        Statement::WmmaZero {
            dtype,
            shape: WmmaShape::M16N16K16,
            dst: Local { index: 1 },
        }
    }

    fn caps() -> DeviceCaps {
        DeviceCaps::ptx_default()
    }

    #[test]
    fn a_zero_workgroup_extent_is_refused() {
        let refusal = validate_kernel_resources(
            &body([64, 0, 1], vec![]),
            KernelRequirements::default(),
            &caps(),
        );
        assert_eq!(
            refusal,
            Err(ResourceRefusal::WorkgroupExtentZero { axis: 1 })
        );
    }

    /// A body that uses a fragment but declares no subgroup lanes understates its needs: the measured
    /// body, not the declaration, decides. Mutation: drop the `FragmentWithoutSubgroup` return and the
    /// understated body is admitted (`Ok(())`).
    #[test]
    fn a_fragment_without_a_declared_subgroup_is_refused() {
        let refusal = validate_kernel_resources(
            &body([32, 1, 1], vec![fragment_statement()]),
            KernelRequirements::default(),
            &caps(),
        );
        assert_eq!(
            refusal,
            Err(ResourceRefusal::FragmentWithoutSubgroup {
                fragment: FragmentUse {
                    dtype: WmmaDtype::F16,
                    shape: WmmaShape::M16N16K16,
                },
            })
        );
    }

    #[test]
    fn a_workgroup_that_is_not_whole_subgroups_is_refused() {
        let requirements = KernelRequirements {
            subgroup_lanes: Some(32),
        };
        let refusal = validate_kernel_resources(
            &body([48, 1, 1], vec![fragment_statement()]),
            requirements,
            &caps(),
        );
        assert_eq!(
            refusal,
            Err(ResourceRefusal::WorkgroupNotSubgroupMultiple {
                invocations: 48,
                lanes: 32,
            })
        );
    }

    #[test]
    fn a_workgroup_array_of_unmeasurable_type_is_refused_not_guessed() {
        let mut body = body([64, 1, 1], vec![]);
        body.workgroup_locals = vec![WorkgroupLocalDecl {
            elem_ty: Ty::Bool,
            len: 8,
        }];
        let refusal = validate_kernel_resources(&body, KernelRequirements::default(), &caps());
        assert!(
            matches!(refusal, Err(ResourceRefusal::UnmeasurableLds(_))),
            "{refusal:?}"
        );
    }

    /// A subgroup the device reports in a range admits a declared size inside it and nothing outside.
    #[test]
    fn a_declared_subgroup_must_lie_in_the_reported_range() {
        let mut caps = caps();
        caps.subgroup = Queried::Known(SubgroupSupport::Present {
            min_size: 16,
            max_size: 32,
        });
        let fits = KernelRequirements {
            subgroup_lanes: Some(32),
        };
        let outside = KernelRequirements {
            subgroup_lanes: Some(64),
        };
        let launch = body([64, 1, 1], vec![]);
        assert_eq!(validate_kernel_resources(&launch, fits, &caps), Ok(()));
        assert_eq!(
            validate_kernel_resources(&launch, outside, &caps),
            Err(ResourceRefusal::SubgroupSize {
                lanes: 64,
                min_size: 16,
                max_size: 32,
            })
        );
    }

    fn shuffle_statement() -> Statement {
        Statement::Assign(
            Place::local(Local { index: 1 }),
            Rvalue::SubgroupShuffleXor {
                value: Operand::Const(Constant::U32(1)),
                mask: 1,
            },
        )
    }

    /// A subgroup shuffle exchanges within an aligned run of 32 lanes, so it needs a device whose every
    /// subgroup has at least 32 lanes, and a workgroup of whole runs.
    /// Mutation: drop the `uses_shuffle` branch of `validate_kernel_resources`; every refusal row goes red.
    #[test]
    fn a_shuffle_needs_subgroups_of_at_least_32_lanes_and_whole_runs() {
        let declared = KernelRequirements {
            subgroup_lanes: None,
        };
        let launch = body([64, 1, 1], vec![shuffle_statement()]);
        let with_subgroup = |subgroup| {
            let mut caps = caps();
            caps.subgroup = subgroup;
            validate_kernel_resources(&launch, declared, &caps)
        };
        assert_eq!(
            with_subgroup(Queried::Known(SubgroupSupport::Present {
                min_size: 32,
                max_size: 64,
            })),
            Ok(())
        );
        assert_eq!(
            with_subgroup(Queried::Known(SubgroupSupport::Absent)),
            Err(ResourceRefusal::SubgroupAbsent { lanes: 32 })
        );
        assert_eq!(
            with_subgroup(Queried::Unknown),
            Err(ResourceRefusal::SubgroupUnknown { lanes: 32 })
        );
        assert_eq!(
            with_subgroup(Queried::Known(SubgroupSupport::Present {
                min_size: 16,
                max_size: 64,
            })),
            Err(ResourceRefusal::ShuffleSubgroupTooNarrow { min_size: 16 })
        );
        let ragged = body([48, 1, 1], vec![shuffle_statement()]);
        assert_eq!(
            validate_kernel_resources(&ragged, declared, &caps()),
            Err(ResourceRefusal::ShuffleWorkgroupExtent { extent: 48 })
        );
    }

    /// The shuffle scan is a property of the body: a body without one is admitted on a device with no
    /// subgroup support.
    #[test]
    fn a_body_without_a_shuffle_needs_no_subgroup() {
        let mut caps = caps();
        caps.subgroup = Queried::Known(SubgroupSupport::Absent);
        let declared = KernelRequirements {
            subgroup_lanes: None,
        };
        let launch = body([48, 1, 1], vec![]);
        assert_eq!(validate_kernel_resources(&launch, declared, &caps), Ok(()));
    }

    /// POOT-1431: matrix units are per operand dtype. A bf16 fragment is refused by a device whose units are f16
    /// only (RADV: no `VK_KHR_shader_bfloat16`) and admitted by one that has bf16 (PTX sm_80+, ROCm gfx11); the
    /// f16 fragment runs on both. The old one-family flag admitted the bf16 fragment on RADV.
    /// Mutation: in `check_fragment`, look the config up by `FragmentDtype::F16` whatever the fragment's dtype;
    /// the bf16-on-RADV row is admitted and goes red.
    #[test]
    fn a_fragment_needs_a_matrix_unit_of_its_own_dtype() {
        let declared = KernelRequirements {
            subgroup_lanes: Some(32),
        };
        let radv = poot_test_util::device_caps::wgpu_rdna3_igpu();
        let radv_subgroup = Queried::Known(SubgroupSupport::Present {
            min_size: 32,
            max_size: 32,
        });
        let radv = DeviceCaps {
            subgroup: radv_subgroup,
            ..radv
        };
        let bf16 = body([32, 1, 1], vec![fragment_statement_of(WmmaDtype::Bf16)]);
        let f16 = body([32, 1, 1], vec![fragment_statement_of(WmmaDtype::F16)]);
        let refusal = validate_kernel_resources(&bf16, declared, &radv);
        assert!(
            matches!(
                refusal,
                Err(ResourceRefusal::FragmentUnsupported {
                    fragment: FragmentUse {
                        dtype: WmmaDtype::Bf16,
                        ..
                    },
                    ..
                })
            ),
            "{refusal:?}"
        );
        assert_eq!(validate_kernel_resources(&f16, declared, &radv), Ok(()));
        assert_eq!(validate_kernel_resources(&bf16, declared, &caps()), Ok(()));
        assert_eq!(validate_kernel_resources(&f16, declared, &caps()), Ok(()));
    }

    /// A fragment kernel that declares its 32-lane subgroup is refused, with the matching typed reason, by a
    /// device that reports no subgroups, does not expose them, has subgroups of another size, has no matrix
    /// hardware, or has matrix hardware its API does not expose; `Unknown` is never read as "present". The
    /// device that reports 32-lane subgroups and matrix hardware admits it. Mutation: in
    /// `validate_kernel_resources`, answer `Ok` for `Queried::Unknown` subgroups; the "not exposed" row is
    /// admitted and goes red.
    #[test]
    fn a_fragment_kernel_needs_the_subgroup_and_matrix_hardware_the_device_reports() {
        let declared = KernelRequirements {
            subgroup_lanes: Some(32),
        };
        let fragment = FragmentUse {
            dtype: WmmaDtype::F16,
            shape: WmmaShape::M16N16K16,
        };
        let kernel = body([32, 1, 1], vec![fragment_statement()]);
        assert_eq!(
            validate_kernel_resources(&kernel, declared, &caps()),
            Ok(())
        );
        type Degrade = fn(&mut DeviceCaps);
        let rows: [(&str, Degrade, ResourceRefusal); 5] = [
            (
                "no subgroup support",
                |caps| caps.subgroup = Queried::Known(SubgroupSupport::Absent),
                ResourceRefusal::SubgroupAbsent { lanes: 32 },
            ),
            (
                "subgroup support not exposed",
                |caps| caps.subgroup = Queried::Unknown,
                ResourceRefusal::SubgroupUnknown { lanes: 32 },
            ),
            (
                "64-lane subgroups only",
                |caps| {
                    caps.subgroup = Queried::Known(SubgroupSupport::Present {
                        min_size: 64,
                        max_size: 64,
                    });
                },
                ResourceRefusal::SubgroupSize {
                    lanes: 32,
                    min_size: 64,
                    max_size: 64,
                },
            ),
            (
                "no matrix hardware",
                |caps| caps.matrix_units = Queried::Known(MatrixUnits::NONE),
                ResourceRefusal::FragmentUnsupported {
                    fragment,
                    matrix_units: Box::new(MatrixUnits::NONE),
                },
            ),
            (
                "matrix hardware not exposed",
                |caps| caps.matrix_units = Queried::Unknown,
                ResourceRefusal::FragmentCapabilityUnknown { fragment },
            ),
        ];
        for (what, degrade, expected) in rows {
            let mut degraded = caps();
            degrade(&mut degraded);
            assert_eq!(
                validate_kernel_resources(&kernel, declared, &degraded),
                Err(expected),
                "{what}"
            );
        }
    }

    /// W3 (POOT-1553): the subgroup each runtime reports is the one the planner sizes a collective kernel
    /// against. For PTX (warp 32), ROCm wave32 and wave64 parts and a Vulkan range of 32 to 64, a kernel that
    /// declares the device's largest subgroup in a workgroup of two of them is admitted, a workgroup that
    /// is not a whole number of them is refused as such, and a size outside the reported range is refused
    /// with it. Mutation: skip the `is_multiple_of` check in `validate_kernel_resources`; the 3 / 2
    /// subgroup row is admitted and goes red.
    #[test]
    fn each_runtimes_reported_subgroup_bounds_a_collective_kernel() {
        use poot_target::AmdArch;
        let rocm = |isa, wave| {
            let arch = AmdArch::from_isa_name(isa, wave).expect("a known gfx code");
            poot_test_util::device_caps::default_caps_for(poot_target::Backend::AmdGcn(arch))
        };
        let runtimes = [
            ("ptx", DeviceCaps::ptx_default()),
            ("rocm gfx1151", rocm("amdgcn-amd-amdhsa--gfx1151", 32)),
            ("rocm gfx90a", rocm("amdgcn-amd-amdhsa--gfx90a", 64)),
            (
                "vulkan radv",
                poot_test_util::device_caps::wgpu_rdna3_igpu(),
            ),
        ];
        for (what, caps) in runtimes {
            let Queried::Known(SubgroupSupport::Present { min_size, max_size }) = caps.subgroup
            else {
                panic!("{what} reports its subgroup: {:?}", caps.subgroup);
            };
            let declared = KernelRequirements {
                subgroup_lanes: Some(max_size),
            };
            let whole = body([2 * max_size, 1, 1], vec![]);
            assert_eq!(
                validate_kernel_resources(&whole, declared, &caps),
                Ok(()),
                "{what}"
            );
            let partial = body([max_size + max_size / 2, 1, 1], vec![]);
            assert_eq!(
                validate_kernel_resources(&partial, declared, &caps),
                Err(ResourceRefusal::WorkgroupNotSubgroupMultiple {
                    invocations: u64::from(max_size + max_size / 2),
                    lanes: max_size,
                }),
                "{what}"
            );
            let too_wide = KernelRequirements {
                subgroup_lanes: Some(2 * max_size),
            };
            assert_eq!(
                validate_kernel_resources(&whole, too_wide, &caps),
                Err(ResourceRefusal::SubgroupSize {
                    lanes: 2 * max_size,
                    min_size,
                    max_size,
                }),
                "{what}"
            );
        }
    }

    /// POOT-1762 Part 1a: `Rvalue::Dot4I8Signed` is refused with `IntegerDotUnavailable` whenever
    /// `caps.shader_features.integer_dot_product` is false, and admitted when true; `WmmaDtype::S8`
    /// (including `Statement::WmmaPackS8`) is refused with `FragmentUnsupported` whenever
    /// `caps.matrix_units.int8_m16n16k16()` is `None` (e.g. RADV coopmat or GFX12), and admitted
    /// on NVPTX sm_80+ and AMD GFX11 wave32.
    #[test]
    fn integer_dot_and_s8_matrix_fragments_are_gated_by_device_caps() {
        use poot_kernel_ir::{
            Constant, LaneMap, Local, Operand, Place, Rvalue, Statement, WmmaMat,
        };

        let dot_stmt = Statement::Assign(
            Place::local(Local { index: 0 }),
            Rvalue::Dot4I8Signed {
                a: Operand::Const(Constant::U32(0x0102_0304)),
                b: Operand::Const(Constant::U32(0x0506_0708)),
                acc: Operand::Const(Constant::I32(0)),
            },
        );
        let dot_body = body([32, 1, 1], vec![dot_stmt]);
        let mut no_dot = caps();
        no_dot.shader_features.integer_dot_product = false;
        assert_eq!(
            validate_kernel_resources(&dot_body, KernelRequirements::default(), &no_dot),
            Err(ResourceRefusal::IntegerDotUnavailable)
        );
        let mut with_dot = caps();
        with_dot.shader_features.integer_dot_product = true;
        assert_eq!(
            validate_kernel_resources(&dot_body, KernelRequirements::default(), &with_dot),
            Ok(())
        );

        let declared = KernelRequirements {
            subgroup_lanes: Some(32),
        };
        let s8_zero = body([32, 1, 1], vec![fragment_statement_of(WmmaDtype::S8)]);
        let s8_pack = body(
            [32, 1, 1],
            vec![Statement::WmmaPackS8 {
                which: WmmaMat::B,
                layout: LaneMap::NvptxM16N8K16,
                words: vec![
                    Operand::Const(Constant::U32(1)),
                    Operand::Const(Constant::U32(2)),
                ]
                .into_boxed_slice(),
                dst: Local { index: 0 },
            }],
        );
        // Vulkan / RADV cooperative matrix reports no int8_m16n16k16 unit.
        let mut radv = poot_test_util::device_caps::wgpu_rdna3_igpu();
        radv.subgroup = Queried::Known(SubgroupSupport::Present {
            min_size: 32,
            max_size: 32,
        });
        assert!(matches!(
            radv.matrix_units,
            Queried::Known(units) if units.int8_m16n16k16().is_none()
        ));
        for (label, s8_body) in [("WmmaZero::S8", &s8_zero), ("WmmaPackS8", &s8_pack)] {
            let refusal = validate_kernel_resources(s8_body, declared, &radv);
            assert!(
                matches!(
                    refusal,
                    Err(ResourceRefusal::FragmentUnsupported {
                        fragment: FragmentUse {
                            dtype: WmmaDtype::S8,
                            shape: WmmaShape::M16N16K16,
                        },
                        ..
                    })
                ),
                "{label}: expected FragmentUnsupported on RADV, got {refusal:?}"
            );
            assert_eq!(
                validate_kernel_resources(s8_body, declared, &DeviceCaps::ptx_default()),
                Ok(()),
                "{label}: expected admission on NVPTX sm_80+"
            );
            let gfx1151 = poot_test_util::device_caps::default_caps_for(
                poot_target::Backend::AmdGcn(poot_target::AmdArch::gfx1151()),
            );
            assert_eq!(
                validate_kernel_resources(s8_body, declared, &gfx1151),
                Ok(()),
                "{label}: expected admission on AMD gfx1151 wave32"
            );
        }
    }
}
