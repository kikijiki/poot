use super::*;

/// Build `add(a: Slice<f32>, b: Slice<f32>, c: SliceMut<f32>)` by hand and check its structure.
fn add_body() -> Body {
    // locals: _0 unit (ret), _1 a &[f32], _2 b &[f32], _3 c &mut [f32], _4 i usize, _5 len usize,
    // _6 cmp bool, _7 sum f32.
    let slice_f32 = Ty::Ref {
        mutable: false,
        pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
    };
    let slice_mut_f32 = Ty::Ref {
        mutable: true,
        pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
    };
    let locals = vec![
        LocalDecl {
            ty: Ty::Unit,
            mutable: false,
        },
        LocalDecl {
            ty: slice_f32.clone(),
            mutable: false,
        },
        LocalDecl {
            ty: slice_f32,
            mutable: false,
        },
        LocalDecl {
            ty: slice_mut_f32,
            mutable: true,
        },
        LocalDecl {
            ty: Ty::Usize,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::Usize,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::Bool,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::F32,
            mutable: false,
        },
    ];
    let i = Local { index: 4 };
    let len = Local { index: 5 };
    // bb0: i = thread_index(X) -> bb1
    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(i),
            dim: IndexAxis::X,
            target: BlockId { index: 1 },
        },
    };
    // bb1: len = Len(c); switch (i < len) -> bb2 else bb3
    let cmp = Local { index: 6 };
    let bb1 = BasicBlock {
        statements: vec![
            Statement::Assign(
                Place::local(len),
                Rvalue::Len(Place::local(Local { index: 3 })),
            ),
            Statement::Assign(
                Place::local(cmp),
                Rvalue::BinaryOp(
                    BinOp::Lt,
                    Operand::Copy(Place::local(i)),
                    Operand::Copy(Place::local(len)),
                ),
            ),
        ],
        terminator: Terminator::SwitchInt {
            discr: Operand::Copy(Place::local(cmp)),
            targets: SwitchTargets {
                branches: vec![(0, BlockId { index: 3 })],
                otherwise: BlockId { index: 2 },
            },
        },
    };
    // bb2: c[i] = a[i] + b[i]; return
    let idx = |l: u32| Place {
        local: Local { index: l },
        projection: vec![ProjectionElem::Deref, ProjectionElem::Index(i)],
    };
    let sum = Local { index: 7 };
    let bb2 = BasicBlock {
        statements: vec![
            Statement::Assign(
                Place::local(sum),
                Rvalue::BinaryOp(BinOp::Add, Operand::Copy(idx(1)), Operand::Copy(idx(2))),
            ),
            Statement::Assign(idx(3), Rvalue::Use(Operand::Copy(Place::local(sum)))),
        ],
        terminator: Terminator::Return,
    };
    // bb3: return
    let bb3 = BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    };
    Body::new("add", 3, locals, vec![bb0, bb1, bb2, bb3])
}

#[test]
fn add_body_structure() {
    let b = add_body();
    assert_eq!(b.name, "add");
    assert_eq!(b.param_count, 3);
    assert_eq!(b.params().count(), 3);
    assert_eq!(b.workgroup_size, [64, 1, 1]);
    assert!(b.workgroup_locals.is_empty());
    assert_eq!(b.blocks.len(), 4);
    // the slice-element access pattern (*c)[i].
    if let Statement::Assign(place, _) = &b.blocks[2].statements[1] {
        assert_eq!(
            place.projection,
            vec![
                ProjectionElem::Deref,
                ProjectionElem::Index(Local { index: 4 })
            ]
        );
    } else {
        panic!("expected an assign");
    }
}

#[test]
fn ty_helpers() {
    assert!(Ty::F32.is_float());
    assert!(!Ty::U32.is_float());
    assert!(Ty::I32.is_signed_int());
}

/// `Ty::Vec` delegates `is_float`/`is_signed_int` to its element type, so `emit_binop` (which picks
/// `fadd` vs `add` from them) works unchanged on vector operands (spec 134).
#[test]
fn vec_ty_delegates_to_elem() {
    let f32x4 = Ty::Vec {
        elem: Box::new(Ty::F32),
        lanes: 4,
    };
    assert!(f32x4.is_float());
    assert!(!f32x4.is_signed_int());
    let i32x2 = Ty::Vec {
        elem: Box::new(Ty::I32),
        lanes: 2,
    };
    assert!(!i32x2.is_float());
    assert!(i32x2.is_signed_int());
}

// --- Body::verify ---

fn l(index: u32) -> Local {
    Local { index }
}

fn buffer(elem: Ty, mutable: bool) -> Ty {
    Ty::Ref {
        mutable,
        pointee: Box::new(Ty::Slice(Box::new(elem))),
    }
}

fn element(param: u32, index: u32) -> Place {
    Place {
        local: l(param),
        projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(index))],
    }
}

fn constant(c: Constant) -> Rvalue {
    Rvalue::Use(Operand::Const(c))
}

fn copy(local: u32) -> Operand {
    Operand::Copy(Place::local(l(local)))
}

fn goto(index: u32) -> Terminator {
    Terminator::Goto {
        target: BlockId { index },
    }
}

fn block(statements: Vec<Statement>, terminator: Terminator) -> BasicBlock {
    BasicBlock {
        statements,
        terminator,
    }
}

/// `_0: ()` and the given locals (`_1..=param_count` are the params), over the given blocks.
fn body_of(param_count: u32, local_tys: Vec<Ty>, blocks: Vec<BasicBlock>) -> Body {
    let locals = std::iter::once(Ty::Unit)
        .chain(local_tys)
        .map(|ty| LocalDecl { ty, mutable: true })
        .collect();
    Body::new("k", param_count, locals, blocks)
}

/// One block of `statements` then `Return`, over `_1: &mut [f32]` and the extra locals.
fn straight_line(extra: Vec<Ty>, statements: Vec<Statement>) -> Body {
    let mut tys = vec![buffer(Ty::F32, true)];
    tys.extend(extra);
    body_of(1, tys, vec![block(statements, Terminator::Return)])
}

fn rejection(body: &Body) -> (Site, VerifyErrorKind) {
    let err = body.verify().expect_err("the body must be rejected");
    (err.site, err.kind)
}

fn at_statement(block: u32, index: usize) -> Site {
    Site::Statement {
        block: BlockId { index: block },
        index,
    }
}

/// An exact narrowing reads an f32 and writes a two-byte float: a narrowing to f32 and one of a u32 are
/// rejected at their statement, and the f32-to-bf16 one passes. Mutation: accept any target in
/// `rvalue_ty`'s `Narrow` arm; the f32 target passes and this row goes red.
#[test]
fn an_exact_narrowing_reads_an_f32_and_writes_a_two_byte_float() {
    let narrow = |operand: Constant, to: Ty| {
        let operand_ty = match operand {
            Constant::F32(_) => Ty::F32,
            _ => Ty::U32,
        };
        straight_line(
            vec![operand_ty, to.clone()],
            vec![
                Statement::Assign(Place::local(l(2)), constant(operand)),
                Statement::Assign(
                    Place::local(l(3)),
                    Rvalue::Narrow {
                        to,
                        operand: copy(2),
                    },
                ),
            ],
        )
    };
    narrow(Constant::F32(1.0), Ty::BF16)
        .verify()
        .expect("an f32 narrowed to bf16 verifies");
    let (site, kind) = rejection(&narrow(Constant::F32(1.0), Ty::F32));
    assert_eq!(site, at_statement(0, 1));
    assert!(
        matches!(
            kind,
            VerifyErrorKind::InvalidOperandType {
                what: "narrow target",
                ..
            }
        ),
        "{kind:?}"
    );
    let (_, kind) = rejection(&narrow(Constant::U32(1), Ty::F16));
    assert!(
        matches!(
            kind,
            VerifyErrorKind::TypeMismatch {
                what: "narrow operand",
                ..
            }
        ),
        "{kind:?}"
    );
}

fn at_terminator(block: u32) -> Site {
    Site::Terminator {
        block: BlockId { index: block },
    }
}

#[test]
fn well_formed_bodies_verify() {
    // The shared fixture bodies (vadd, gemv, square, matmul, e4m3fn) live in `test_support` and are
    // verified by `test_support::tests::fixture_bodies_verify` (card 671).
    add_body().verify().unwrap();
    let body = fixtures::add_kernel();
    body.verify()
        .unwrap_or_else(|e| panic!("fixture {} rejected: {e}", body.name));
}

/// POOT-1664: a one-core fragment belongs to the one thread of a core with no lanes. A body of more threads is
/// refused at the first op over it, and a one-thread body's op is not collective: it has no participants, so a
/// branch before it on the thread index (whose only value is 0) splits nothing.
///
/// Mutation: drop the `OneCoreFragmentLanes` arm of `check_wmma_shape`; or make `is_collective_op` count every
/// `Wmma*` statement, which refuses the branch as `DivergentCollectiveParticipation`.
#[test]
fn a_one_core_fragment_belongs_to_a_body_with_no_lanes() {
    let tile = crate::test_support::wmma_tile_of("core", WmmaDtype::Bf16, WmmaShape::M4N8K8);
    assert_eq!(tile.workgroup_size, [1, 1, 1]);
    tile.verify().unwrap();

    for workgroup in [[32, 1, 1], [1, 2, 1], [1, 1, 4]] {
        let mut lanes = tile.clone();
        lanes.workgroup_size = workgroup;
        // Statement 1 is the first fragment op: the accumulator's zero.
        assert_eq!(
            rejection(&lanes),
            (
                at_statement(0, 1),
                VerifyErrorKind::OneCoreFragmentLanes {
                    shape: WmmaShape::M4N8K8,
                    workgroup,
                }
            ),
            "{workgroup:?}"
        );
    }

    // 8: the thread index; 9: whether it is 0. The tile's statements run under the branch on it.
    let mut branched = tile.clone();
    for ty in [Ty::Usize, Ty::Bool] {
        branched.locals.push(LocalDecl { ty, mutable: true });
    }
    let work = std::mem::take(&mut branched.blocks[0].statements);
    let zero = Operand::Const(Constant::Usize(0));
    branched.blocks = vec![
        block(
            vec![],
            Terminator::ThreadIndexCall {
                destination: Place::local(l(8)),
                dim: IndexAxis::LocalX,
                target: BlockId { index: 1 },
            },
        ),
        block(
            vec![Statement::Assign(
                Place::local(l(9)),
                Rvalue::BinaryOp(BinOp::Eq, Operand::Copy(Place::local(l(8))), zero),
            )],
            Terminator::SwitchInt {
                discr: Operand::Copy(Place::local(l(9))),
                targets: SwitchTargets {
                    branches: vec![(0, BlockId { index: 3 })],
                    otherwise: BlockId { index: 2 },
                },
            },
        ),
        block(
            work,
            Terminator::Goto {
                target: BlockId { index: 3 },
            },
        ),
        block(vec![], Terminator::Return),
    ];
    branched.verify().unwrap();
}

/// POOT-1664: only the 16x16 accumulator has a per-lane element map. An element access on the one-core
/// fragment's accumulator, whose registers have no lanes to name, is a typed refusal.
///
/// Mutation: drop the shape check in `check_accumulator_element`; both bodies verify.
#[test]
fn a_one_core_fragments_elements_cannot_be_addressed() {
    let mut tile = crate::test_support::wmma_tile_of("core", WmmaDtype::Bf16, WmmaShape::M4N8K8);
    tile.locals.push(LocalDecl {
        ty: Ty::F32,
        mutable: true,
    });
    let at = tile.blocks[0].statements.len();
    for access in [
        Statement::WmmaElemRead {
            src: l(7),
            idx: 0,
            dst: l(8),
        },
        Statement::WmmaElemWrite {
            dst: l(7),
            idx: 0,
            value: Operand::Const(Constant::F32(1.0)),
        },
    ] {
        let mut body = tile.clone();
        body.blocks[0].statements.push(access.clone());
        assert_eq!(
            rejection(&body),
            (
                at_statement(0, at),
                VerifyErrorKind::OpaqueFragmentElement {
                    shape: WmmaShape::M4N8K8
                }
            ),
            "{access:?}"
        );
    }
}

/// POOT-1664: the accumulator is f32 on every matrix unit, so a fragment store to a two-byte buffer is
/// malformed, never a reinterpreting store.
///
/// Mutation: drop the `fragment store tile` type check of `WmmaStore`.
#[test]
fn a_fragment_store_to_a_buffer_that_is_not_f32_is_rejected() {
    let mut body = crate::test_support::wmma_tile_of("store", WmmaDtype::Bf16, WmmaShape::M4N8K8);
    body.locals[3].ty = buffer(Ty::BF16, true);
    assert_eq!(
        rejection(&body).1,
        VerifyErrorKind::TypeMismatch {
            what: "fragment store tile",
            expected: Ty::F32,
            found: Ty::BF16,
        }
    );
}

/// Card 530: a matrix-fragment op's `shape` must be one a matrix unit has, or `verify()` rejects it before
/// any codegen sees it.
#[test]
fn wmma_shape_no_matrix_unit_has_is_rejected() {
    let bad_shape = WmmaShape {
        m: 32,
        n: 16,
        k: 16,
    };
    let body = straight_line(
        vec![],
        vec![Statement::WmmaZero {
            dtype: WmmaDtype::F16,
            shape: bad_shape,
            dst: l(1),
        }],
    );
    let (site, kind) = rejection(&body);
    assert_eq!(site, at_statement(0, 0));
    assert_eq!(
        kind,
        VerifyErrorKind::UnsupportedWmmaShape { shape: bad_shape }
    );
}

/// POOT-1041: a `Select` moves one of two same-typed scalars on a `Bool` condition. A condition of any other
/// type, or branches of two types, is rejected with the offending operand named.
#[test]
fn a_select_needs_a_bool_condition_and_two_branches_of_one_type() {
    let cast_of = |to| Rvalue::Cast {
        to,
        operand: Operand::Const(Constant::F32(1.0)),
    };
    let select = |condition: u32, if_true: u32, if_false: u32| {
        straight_line(
            vec![Ty::Bool, Ty::BF16, Ty::BF16, Ty::F16, Ty::I32, Ty::BF16],
            // _2 bool, _3/_4 BF16, _5 F16, _6 I32 and _7 the result, every one defined before the select.
            vec![
                Statement::Assign(Place::local(l(2)), constant(Constant::Bool(true))),
                Statement::Assign(Place::local(l(3)), cast_of(Ty::BF16)),
                Statement::Assign(Place::local(l(4)), cast_of(Ty::BF16)),
                Statement::Assign(Place::local(l(5)), cast_of(Ty::F16)),
                Statement::Assign(Place::local(l(6)), constant(Constant::I32(1))),
                Statement::Assign(
                    Place::local(l(7)),
                    Rvalue::Select {
                        condition: copy(condition),
                        if_true: copy(if_true),
                        if_false: copy(if_false),
                    },
                ),
            ],
        )
    };
    select(2, 3, 4)
        .verify()
        .expect("a bool picks between two BF16 values");
    let (site, kind) = rejection(&select(2, 3, 5));
    assert_eq!(site, at_statement(0, 5));
    assert_eq!(
        kind,
        VerifyErrorKind::TypeMismatch {
            what: "select branch",
            expected: Ty::BF16,
            found: Ty::F16,
        }
    );
    let (_, kind) = rejection(&select(6, 3, 4));
    assert_eq!(
        kind,
        VerifyErrorKind::TypeMismatch {
            what: "select condition",
            expected: Ty::Bool,
            found: Ty::I32,
        }
    );
}

/// R468-005: a local outside `locals` is rejected by `Body::verify` instead of indexing out of bounds in codegen.
#[test]
fn undeclared_local_is_rejected() {
    let body = straight_line(
        vec![],
        vec![Statement::Assign(
            Place::local(l(9)),
            constant(Constant::F32(1.0)),
        )],
    );
    let (site, kind) = rejection(&body);
    assert_eq!(site, at_statement(0, 0));
    assert_eq!(kind, VerifyErrorKind::UndeclaredLocal(l(9)));
    assert_eq!(
        body.verify().unwrap_err().to_string(),
        "invalid kernel body at bb0 statement 0: local _9 is not declared"
    );
}

#[test]
fn read_before_any_assignment_is_rejected() {
    // _2 and _3 are declared temporaries; _3 = _2 reads _2 before anything assigned it.
    let body = straight_line(
        vec![Ty::F32, Ty::F32],
        vec![Statement::Assign(Place::local(l(3)), Rvalue::Use(copy(2)))],
    );
    let (site, kind) = rejection(&body);
    assert_eq!(site, at_statement(0, 0));
    assert_eq!(kind, VerifyErrorKind::UseBeforeDefinition(l(2)));
}

/// Branch on a constant, define `_2` in the `then` arm (and in the `else` arm when `both_arms`), then read
/// `_2` at the merge. Blocks: bb0 branch, bb1 then, bb2 else, bb3 merge.
fn diamond_reading_at_merge(both_arms: bool) -> Body {
    let define = || {
        vec![Statement::Assign(
            Place::local(l(2)),
            constant(Constant::F32(1.0)),
        )]
    };
    body_of(
        1,
        vec![buffer(Ty::F32, true), Ty::F32, Ty::F32],
        vec![
            block(
                vec![],
                Terminator::SwitchInt {
                    discr: Operand::Const(Constant::Bool(true)),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 2 })],
                        otherwise: BlockId { index: 1 },
                    },
                },
            ),
            block(define(), goto(3)),
            block(if both_arms { define() } else { vec![] }, goto(3)),
            block(
                vec![Statement::Assign(Place::local(l(3)), Rvalue::Use(copy(2)))],
                Terminator::Return,
            ),
        ],
    )
}

#[test]
fn a_definition_on_only_one_path_does_not_reach_the_merge() {
    let (site, kind) = rejection(&diamond_reading_at_merge(false));
    assert_eq!(site, at_statement(3, 0));
    assert_eq!(kind, VerifyErrorKind::UseBeforeDefinition(l(2)));
    diamond_reading_at_merge(true).verify().unwrap();
}

#[test]
fn a_loop_carried_definition_verifies() {
    // bb0: _2 = 0.0 -> bb1; bb1: _2 = _2 + 1.0; switch back to bb1 or exit to bb2.
    let body = body_of(
        1,
        vec![buffer(Ty::F32, true), Ty::F32],
        vec![
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    constant(Constant::F32(0.0)),
                )],
                goto(1),
            ),
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Add, copy(2), Operand::Const(Constant::F32(1.0))),
                )],
                Terminator::SwitchInt {
                    discr: Operand::Const(Constant::Bool(false)),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 2 })],
                        otherwise: BlockId { index: 1 },
                    },
                },
            ),
            block(vec![], Terminator::Return),
        ],
    );
    body.verify().unwrap();
}

/// R468-005: an f32 stored into a usize local crashed llc (SPIR-V) and compiled silently (NVPTX).
#[test]
fn f32_stored_into_a_usize_local_is_rejected() {
    let body = straight_line(
        vec![Ty::Usize],
        vec![Statement::Assign(
            Place::local(l(2)),
            constant(Constant::F32(1.0)),
        )],
    );
    let (site, kind) = rejection(&body);
    assert_eq!(site, at_statement(0, 0));
    assert_eq!(
        kind,
        VerifyErrorKind::TypeMismatch {
            what: "assigned value",
            expected: Ty::Usize,
            found: Ty::F32,
        }
    );
}

#[test]
fn a_buffer_element_store_checks_the_element_type() {
    // (*_1)[_2] = _3 with _3: usize into an f32 buffer.
    let body = straight_line(
        vec![Ty::Usize, Ty::Usize],
        vec![
            Statement::Assign(Place::local(l(2)), constant(Constant::Usize(0))),
            Statement::Assign(Place::local(l(3)), constant(Constant::Usize(1))),
            Statement::Assign(element(1, 2), Rvalue::Use(copy(3))),
        ],
    );
    let (site, kind) = rejection(&body);
    assert_eq!(site, at_statement(0, 2));
    assert_eq!(
        kind,
        VerifyErrorKind::TypeMismatch {
            what: "assigned value",
            expected: Ty::F32,
            found: Ty::Usize,
        }
    );
}

#[test]
fn binary_operands_and_comparison_results_are_typed() {
    // _2: usize = _2 + 1.0 mixes types; _3: f32 = _4 < _4 yields bool.
    let mixed = straight_line(
        vec![Ty::Usize],
        vec![
            Statement::Assign(Place::local(l(2)), constant(Constant::Usize(0))),
            Statement::Assign(
                Place::local(l(2)),
                Rvalue::BinaryOp(BinOp::Add, copy(2), Operand::Const(Constant::F32(1.0))),
            ),
        ],
    );
    assert_eq!(
        rejection(&mixed),
        (
            at_statement(0, 1),
            VerifyErrorKind::TypeMismatch {
                what: "binary operands",
                expected: Ty::Usize,
                found: Ty::F32,
            }
        )
    );
    let compare = straight_line(
        vec![Ty::F32],
        vec![
            Statement::Assign(Place::local(l(2)), constant(Constant::F32(0.0))),
            Statement::Assign(
                Place::local(l(2)),
                Rvalue::BinaryOp(BinOp::Lt, copy(2), copy(2)),
            ),
        ],
    );
    assert_eq!(
        rejection(&compare),
        (
            at_statement(0, 1),
            VerifyErrorKind::TypeMismatch {
                what: "assigned value",
                expected: Ty::F32,
                found: Ty::Bool,
            }
        )
    );
}

#[test]
fn a_store_through_a_shared_buffer_is_rejected() {
    let body = body_of(
        1,
        vec![buffer(Ty::F32, false), Ty::Usize],
        vec![block(
            vec![
                Statement::Assign(Place::local(l(2)), constant(Constant::Usize(0))),
                Statement::Assign(element(1, 2), constant(Constant::F32(1.0))),
            ],
            Terminator::Return,
        )],
    );
    assert_eq!(
        rejection(&body),
        (
            at_statement(0, 1),
            VerifyErrorKind::WriteThroughSharedBuffer { param: l(1) }
        )
    );
    // An atomic is a write too.
    let atomic = body_of(
        1,
        vec![buffer(Ty::U32, false), Ty::Usize, Ty::U32],
        vec![block(
            vec![
                Statement::Assign(Place::local(l(2)), constant(Constant::Usize(0))),
                Statement::Assign(
                    Place::local(l(3)),
                    Rvalue::GlobalAtomic {
                        place: element(1, 2),
                        value: Operand::Const(Constant::U32(1)),
                        op: AtomicOp::Add,
                    },
                ),
            ],
            Terminator::Return,
        )],
    );
    assert_eq!(
        rejection(&atomic),
        (
            at_statement(0, 1),
            VerifyErrorKind::WriteThroughSharedBuffer { param: l(1) }
        )
    );
}

#[test]
fn branch_targets_and_workgroup_arrays_must_exist() {
    let goto_missing = body_of(0, vec![], vec![block(vec![], goto(7))]);
    assert_eq!(
        rejection(&goto_missing),
        (
            Site::Terminator {
                block: BlockId { index: 0 }
            },
            VerifyErrorKind::UndefinedBlock(BlockId { index: 7 })
        )
    );
    let barrier_missing = body_of(
        0,
        vec![],
        vec![block(
            vec![],
            Terminator::Barrier {
                target: BlockId { index: 1 },
            },
        )],
    );
    assert_eq!(
        rejection(&barrier_missing).1,
        VerifyErrorKind::UndefinedBlock(BlockId { index: 1 })
    );
    let barrier_ok = body_of(
        0,
        vec![],
        vec![
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 1 },
                },
            ),
            block(vec![], Terminator::Return),
        ],
    );
    barrier_ok.verify().unwrap();

    let lds_missing = straight_line(
        vec![Ty::F32],
        vec![Statement::Assign(
            Place::local(l(2)),
            Rvalue::WorkgroupLocalRead {
                idx: Operand::Const(Constant::Usize(0)),
                array: 3,
            },
        )],
    );
    assert_eq!(
        rejection(&lds_missing),
        (
            at_statement(0, 0),
            VerifyErrorKind::UndeclaredWorkgroupArray(3)
        )
    );
}

#[test]
fn workgroup_array_accesses_are_typed_by_the_declaration() {
    let mut body = straight_line(
        vec![],
        vec![Statement::WorkgroupLocalWrite {
            idx: Operand::Const(Constant::Usize(0)),
            value: Operand::Const(Constant::U32(1)),
            array: 0,
        }],
    );
    body.workgroup_locals.push(WorkgroupLocalDecl {
        elem_ty: Ty::F32,
        len: 8,
    });
    assert_eq!(
        rejection(&body),
        (
            at_statement(0, 0),
            VerifyErrorKind::TypeMismatch {
                what: "workgroup array store",
                expected: Ty::F32,
                found: Ty::U32,
            }
        )
    );
}

#[test]
fn constant_table_reads_are_checked_against_the_declaration() {
    let read = |idx: Operand, table: u8| {
        straight_line(
            vec![Ty::U32],
            vec![Statement::Assign(
                Place::local(l(2)),
                Rvalue::ConstantTableRead { idx, table },
            )],
        )
    };
    let declared = |mut body: Body| {
        body.constant_tables.push(ConstantTableDecl {
            words: vec![1, 2, 3],
        });
        body
    };
    // No table declared.
    assert_eq!(
        rejection(&read(Operand::Const(Constant::Usize(0)), 0)),
        (
            at_statement(0, 0),
            VerifyErrorKind::UndeclaredConstantTable(0)
        )
    );
    // A constant index past the declared words.
    assert_eq!(
        rejection(&declared(read(Operand::Const(Constant::Usize(3)), 0))),
        (
            at_statement(0, 0),
            VerifyErrorKind::ConstantTableIndex {
                table: 0,
                len: 3,
                index: 3,
            }
        )
    );
    // The index is a `Usize`.
    assert_eq!(
        rejection(&declared(read(Operand::Const(Constant::U32(0)), 0))),
        (
            at_statement(0, 0),
            VerifyErrorKind::TypeMismatch {
                what: "constant table index",
                expected: Ty::Usize,
                found: Ty::U32,
            }
        )
    );
    declared(read(Operand::Const(Constant::Usize(2)), 0))
        .verify()
        .unwrap();
}

#[test]
fn params_must_be_buffers_and_fit_in_the_locals() {
    let scalar_param = body_of(1, vec![Ty::F32], vec![block(vec![], Terminator::Return)]);
    assert_eq!(
        rejection(&scalar_param),
        (
            Site::Signature,
            VerifyErrorKind::ParamNotBuffer {
                local: l(1),
                ty: Ty::F32
            }
        )
    );
    let too_few_locals = body_of(3, vec![], vec![block(vec![], Terminator::Return)]);
    assert_eq!(
        rejection(&too_few_locals),
        (
            Site::Signature,
            VerifyErrorKind::ParamsExceedLocals {
                param_count: 3,
                locals: 1
            }
        )
    );
    let no_blocks = body_of(0, vec![], vec![]);
    assert_eq!(
        rejection(&no_blocks),
        (Site::Signature, VerifyErrorKind::NoBlocks)
    );
    let mut flat = body_of(0, vec![], vec![block(vec![], Terminator::Return)]);
    flat.workgroup_size = [64, 0, 1];
    assert_eq!(
        rejection(&flat),
        (
            Site::Signature,
            VerifyErrorKind::ZeroWorkgroupDim { size: [64, 0, 1] }
        )
    );
}

#[test]
fn places_outside_the_lowered_shapes_are_rejected() {
    // `*_1` alone is not a place codegen lowers.
    let deref_only = Place {
        local: l(1),
        projection: vec![ProjectionElem::Deref],
    };
    let body = straight_line(
        vec![Ty::F32],
        vec![Statement::Assign(
            Place::local(l(2)),
            Rvalue::Use(Operand::Copy(deref_only.clone())),
        )],
    );
    assert_eq!(
        rejection(&body),
        (
            at_statement(0, 0),
            VerifyErrorKind::MalformedPlace {
                place: deref_only,
                reason: "only [], [Index] and [Deref, Index] are places",
            }
        )
    );
    // `_2[_3]` indexes a local that is not a private array.
    let scalar_indexed = Place {
        local: l(2),
        projection: vec![ProjectionElem::Index(l(3))],
    };
    let body = straight_line(
        vec![Ty::F32, Ty::Usize],
        vec![
            Statement::Assign(Place::local(l(3)), constant(Constant::Usize(0))),
            Statement::Assign(
                Place::local(l(2)),
                Rvalue::Use(Operand::Copy(scalar_indexed.clone())),
            ),
        ],
    );
    assert_eq!(
        rejection(&body),
        (
            at_statement(0, 1),
            VerifyErrorKind::MalformedPlace {
                place: scalar_indexed,
                reason: "[Index] needs a private array local",
            }
        )
    );
}

#[test]
fn a_thread_index_lands_in_a_usize_local() {
    let body = body_of(
        0,
        vec![Ty::U32],
        vec![
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::X,
                    target: BlockId { index: 1 },
                },
            ),
            block(vec![], Terminator::Return),
        ],
    );
    assert_eq!(
        rejection(&body),
        (
            Site::Terminator {
                block: BlockId { index: 0 }
            },
            VerifyErrorKind::TypeMismatch {
                what: "thread index destination",
                expected: Ty::Usize,
                found: Ty::U32,
            }
        )
    );
}

// --- barrier uniformity (card 618) ---

/// bb0: `lane = ThreadIndexCall(dim)` -> bb1; bb1: `cmp = (lane == 0)`, `SwitchInt(cmp)` with `0 ->
/// bb3`, otherwise `-> bb2`; bb2/bb3 each barrier into their own dead-end block (bb4/bb5). Shared by
/// the divergent- and uniform-condition tests below; only `dim` differs.
fn lane_split_to_two_barriers(dim: IndexAxis) -> Body {
    body_of(
        0,
        vec![Ty::Usize, Ty::Bool],
        vec![
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim,
                    target: BlockId { index: 1 },
                },
            ),
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Eq, copy(1), Operand::Const(Constant::Usize(0))),
                )],
                Terminator::SwitchInt {
                    discr: copy(2),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 3 })],
                        otherwise: BlockId { index: 2 },
                    },
                },
            ),
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 4 },
                },
            ),
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 5 },
                },
            ),
            block(vec![], Terminator::Return),
            block(vec![], Terminator::Return),
        ],
    )
}

/// SC-001: `LocalX` (a per-lane id) feeds the branch, so lane 0 would park at the barrier in bb2 and
/// every other lane at the barrier in bb3 - real lockstep hardware cannot honor both, the static
/// counterpart to `interp`'s `lanes_parked_at_different_barriers_diverge`.
#[test]
fn thread_varying_branch_to_different_barriers_is_rejected() {
    let body = lane_split_to_two_barriers(IndexAxis::LocalX);
    assert_eq!(
        rejection(&body),
        (
            at_terminator(1),
            VerifyErrorKind::DivergentBarrierReachability {
                branch: BlockId { index: 1 },
                barrier: BlockId { index: 2 },
                reconverge: None,
            }
        )
    );
}

/// SC-002: same shape as `thread_varying_branch_to_different_barriers_is_rejected`, but the branch
/// reads `GroupX` (the workgroup index - Scope's "tile index every lane computes identically"):
/// every lane of one workgroup agrees on which arm it takes, so there is no lockstep hazard.
#[test]
fn thread_uniform_branch_to_different_barriers_passes() {
    lane_split_to_two_barriers(IndexAxis::GroupX)
        .verify()
        .unwrap();
}

/// Mirrors kernelgen's LDS-tree-reduction guard (`emit_lds_tree_blocks`): the discriminant is still
/// thread-varying (`LocalX`-derived), but the "skip" arm goes straight to the barrier block and the
/// "combine" arm does extra work first, then `Goto`s into that very same block - both arms reach the
/// identical `Terminator::Barrier`, so every lane still syncs together (Scope: "arms rejoin before
/// any barrier").
#[test]
fn thread_varying_branch_that_rejoins_before_the_barrier_passes() {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Bool],
        vec![
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Lt, copy(1), Operand::Const(Constant::Usize(4))),
                )],
                Terminator::SwitchInt {
                    discr: copy(2),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 3 })],
                        otherwise: BlockId { index: 2 },
                    },
                },
            ),
            // combine (lane < 4): extra work, then into the same barrier block as the skip arm.
            block(vec![], goto(3)),
            // merge: one barrier, reached by every lane no matter which arm it took.
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 4 },
                },
            ),
            block(vec![], Terminator::Return),
        ],
    );
    body.verify().unwrap();
}

/// SC-004: `n` is read per-lane from a buffer, so lanes can disagree on the loop's trip count and
/// reach the barrier in bb3 a different number of times - unlike a compile-time-bound loop whose
/// barrier sits after the loop, not inside it (e.g. kernelgen's `j < K` accumulate loops).
#[test]
fn barrier_inside_a_loop_with_a_thread_varying_trip_count_is_rejected() {
    let body = body_of(
        1,
        vec![buffer(Ty::Usize, false), Ty::Usize, Ty::Usize, Ty::Bool],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(2)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1: i = 0 -> bb2
            block(
                vec![Statement::Assign(
                    Place::local(l(3)),
                    constant(Constant::Usize(0)),
                )],
                goto(2),
            ),
            // bb2 (header): cond = i < n[lane]; false -> exit (bb4), true -> body (bb3)
            block(
                vec![Statement::Assign(
                    Place::local(l(4)),
                    Rvalue::BinaryOp(BinOp::Lt, copy(3), Operand::Copy(element(1, 2))),
                )],
                Terminator::SwitchInt {
                    discr: copy(4),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 4 })],
                        otherwise: BlockId { index: 3 },
                    },
                },
            ),
            // bb3 (body): i += 1; barrier back to the header, inside the loop.
            block(
                vec![Statement::Assign(
                    Place::local(l(3)),
                    Rvalue::BinaryOp(BinOp::Add, copy(3), Operand::Const(Constant::Usize(1))),
                )],
                Terminator::Barrier {
                    target: BlockId { index: 2 },
                },
            ),
            // bb4: exit.
            block(vec![], Terminator::Return),
        ],
    );
    assert_eq!(
        rejection(&body),
        (
            at_terminator(2),
            VerifyErrorKind::DivergentBarrierReachability {
                branch: BlockId { index: 2 },
                barrier: BlockId { index: 3 },
                reconverge: Some(BlockId { index: 4 }),
            }
        )
    );
}

// --- card 618 review regression probes ---

fn branch_of(kind: &VerifyErrorKind) -> BlockId {
    let VerifyErrorKind::DivergentBarrierReachability { branch, .. } = kind else {
        panic!("expected DivergentBarrierReachability, got {kind:?}");
    };
    *branch
}

/// Probe a: `lane == 0` (thread-varying) is nested inside a uniform `i < 10` loop;
/// one arm barriers, the other skips straight to the rejoin block that feeds the loop back edge. The
/// old may-reach check found the barrier arm's own block in the skip arm's reach set (reachable via
/// the loop's back edge next iteration) and wrongly accepted this; a loop back-edge must never
/// manufacture a rendezvous the arms are not actually guaranteed to share.
#[test]
fn barrier_under_a_varying_branch_nested_in_a_uniform_loop_is_rejected() {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Usize, Ty::Bool, Ty::Bool],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1: i = 0 -> bb2
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    constant(Constant::Usize(0)),
                )],
                goto(2),
            ),
            // bb2 (loop header, uniform): cond_loop = i < 10; false -> exit (bb7), true -> body (bb3)
            block(
                vec![Statement::Assign(
                    Place::local(l(3)),
                    Rvalue::BinaryOp(BinOp::Lt, copy(2), Operand::Const(Constant::Usize(10))),
                )],
                Terminator::SwitchInt {
                    discr: copy(3),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 7 })],
                        otherwise: BlockId { index: 3 },
                    },
                },
            ),
            // bb3 (varying): cond_lane = lane == 0; false -> skip (bb5), true -> barrier arm (bb4)
            block(
                vec![Statement::Assign(
                    Place::local(l(4)),
                    Rvalue::BinaryOp(BinOp::Eq, copy(1), Operand::Const(Constant::Usize(0))),
                )],
                Terminator::SwitchInt {
                    discr: copy(4),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 5 })],
                        otherwise: BlockId { index: 4 },
                    },
                },
            ),
            // bb4: barrier -> rejoin (bb6)
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 6 },
                },
            ),
            // bb5: skip -> rejoin (bb6)
            block(vec![], goto(6)),
            // bb6 (rejoin): i += 1 -> loop header (bb2)
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Add, copy(2), Operand::Const(Constant::Usize(1))),
                )],
                goto(2),
            ),
            // bb7: exit
            block(vec![], Terminator::Return),
        ],
    );
    assert_eq!(branch_of(&rejection(&body).1), BlockId { index: 3 });
}

/// Probe b: a `LocalX` branch splits
/// into an arm gated by a uniform `GroupX` value between two *different* barriers, and a second arm
/// that joins the first of those two barrier blocks directly. Neither the immediate post-dominator
/// (there is none short of the body's exit) nor a pairwise-only comparison would catch every arm.
#[test]
fn varying_branch_whose_uniform_gated_arm_reaches_two_different_barriers_is_rejected() {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Usize, Ty::Bool, Ty::Bool],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1: g = GroupX -> bb2
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(2)),
                    dim: IndexAxis::GroupX,
                    target: BlockId { index: 2 },
                },
            ),
            // bb2 (varying): cond_lane = lane == 0; false -> armB (bb5), true -> armA (bb3)
            block(
                vec![Statement::Assign(
                    Place::local(l(3)),
                    Rvalue::BinaryOp(BinOp::Eq, copy(1), Operand::Const(Constant::Usize(0))),
                )],
                Terminator::SwitchInt {
                    discr: copy(3),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 5 })],
                        otherwise: BlockId { index: 3 },
                    },
                },
            ),
            // bb3 (armA hdr, uniform): cond_g = g == 0; false -> barrierY (bb6), true -> barrierX (bb4)
            block(
                vec![Statement::Assign(
                    Place::local(l(4)),
                    Rvalue::BinaryOp(BinOp::Eq, copy(2), Operand::Const(Constant::Usize(0))),
                )],
                Terminator::SwitchInt {
                    discr: copy(4),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 6 })],
                        otherwise: BlockId { index: 4 },
                    },
                },
            ),
            // bb4 (barrierX)
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 7 },
                },
            ),
            // bb5 (armB): joins barrierX (bb4) directly
            block(vec![], goto(4)),
            // bb6 (barrierY)
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 7 },
                },
            ),
            // bb7: return
            block(vec![], Terminator::Return),
        ],
    );
    assert_eq!(branch_of(&rejection(&body).1), BlockId { index: 2 });
}

/// without the old exit-collapse refinement, this body is already rejected by the
/// must-reach check (dropping that refinement, not re-adding it under must-reach, is what the fix
/// requires). A `LocalX` branch splits into an arm that always returns (armB) and an arm gated by a
/// uniform value that *either* returns or barriers (armA): every lane taking armB never barriers, but
/// a lane taking armA might, so the two arms are not provably safe together.
#[test]
fn varying_branch_where_one_arm_may_barrier_behind_a_uniform_gate_and_the_other_never_does_is_rejected()
 {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Usize, Ty::Bool, Ty::Bool],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1: g = GroupX -> bb2
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(2)),
                    dim: IndexAxis::GroupX,
                    target: BlockId { index: 2 },
                },
            ),
            // bb2 (varying): cond_lane = lane == 0; false -> armB (bb5, always returns), true -> armA (bb3)
            block(
                vec![Statement::Assign(
                    Place::local(l(3)),
                    Rvalue::BinaryOp(BinOp::Eq, copy(1), Operand::Const(Constant::Usize(0))),
                )],
                Terminator::SwitchInt {
                    discr: copy(3),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 5 })],
                        otherwise: BlockId { index: 3 },
                    },
                },
            ),
            // bb3 (armA hdr, uniform): cond_g = g == 0; false -> return (bb6), true -> barrier (bb4)
            block(
                vec![Statement::Assign(
                    Place::local(l(4)),
                    Rvalue::BinaryOp(BinOp::Eq, copy(2), Operand::Const(Constant::Usize(0))),
                )],
                Terminator::SwitchInt {
                    discr: copy(4),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 6 })],
                        otherwise: BlockId { index: 4 },
                    },
                },
            ),
            // bb4: barrier -> bb7
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 7 },
                },
            ),
            // bb5 (armB): return, no barrier ever
            block(vec![], Terminator::Return),
            // bb6 (armA's own return sub-path)
            block(vec![], Terminator::Return),
            // bb7
            block(vec![], Terminator::Return),
        ],
    );
    assert_eq!(branch_of(&rejection(&body).1), BlockId { index: 2 });
}

/// lanes split on `lane == 0` (thread-varying), rejoin, one arm stores `buf[0] =
/// 42`, both then read `buf[0]` at the same (uniform, constant) index and branch on it. Without
/// this precondition, the scalar-load refinement calls that read uniform (the index is
/// uniform) and this reconverged branch passes; the store is reachable from the entry to the read
/// without an intervening barrier, so the read is actually racy - some lanes can see the write, others
/// the pre-write value - and the branch must be treated as thread-varying.
#[test]
fn a_uniform_index_load_racing_an_unsynchronized_store_is_treated_as_varying() {
    let body = body_of(
        1,
        vec![
            buffer(Ty::U32, true),
            Ty::Usize,
            Ty::Usize,
            Ty::Bool,
            Ty::U32,
            Ty::Bool,
        ],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(2)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1: zero = 0; store_cond = lane == 0; false -> skip (bb3), true -> store (bb2)
            block(
                vec![
                    Statement::Assign(Place::local(l(3)), constant(Constant::Usize(0))),
                    Statement::Assign(
                        Place::local(l(4)),
                        Rvalue::BinaryOp(BinOp::Eq, copy(2), Operand::Const(Constant::Usize(0))),
                    ),
                ],
                Terminator::SwitchInt {
                    discr: copy(4),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 3 })],
                        otherwise: BlockId { index: 2 },
                    },
                },
            ),
            // bb2 (store arm): buf[zero] = 42 -> rejoin (bb4)
            block(
                vec![Statement::Assign(
                    element(1, 3),
                    Rvalue::Use(Operand::Const(Constant::U32(42))),
                )],
                goto(4),
            ),
            // bb3 (skip arm): -> rejoin (bb4)
            block(vec![], goto(4)),
            // bb4 (rejoin): v = buf[zero]; cond = v == 42; false -> barrier (bb5), true -> return (bb6)
            block(
                vec![
                    Statement::Assign(
                        Place::local(l(5)),
                        Rvalue::Use(Operand::Copy(element(1, 3))),
                    ),
                    Statement::Assign(
                        Place::local(l(6)),
                        Rvalue::BinaryOp(BinOp::Eq, copy(5), Operand::Const(Constant::U32(42))),
                    ),
                ],
                Terminator::SwitchInt {
                    discr: copy(6),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 6 })],
                        otherwise: BlockId { index: 5 },
                    },
                },
            ),
            // bb5: barrier -> bb7
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 7 },
                },
            ),
            // bb6: return
            block(vec![], Terminator::Return),
            // bb7: return
            block(vec![], Terminator::Return),
        ],
    );
    assert_eq!(branch_of(&rejection(&body).1), BlockId { index: 4 });
}

/// A fragment local is never a branch condition: its declared type is `Ty::Fragment`, which the verifier
/// refuses as a switch discriminant, so the divergence analysis never has to classify one. (Before cards
/// 530/663 a fragment local was declared with a plain scalar marker type and could be read this way.)
#[test]
fn a_fragment_cannot_be_a_switch_discriminant() {
    let mut body = body_of(
        0,
        vec![Ty::Fragment(FragmentTy::accumulator(
            WmmaDtype::F16,
            WmmaShape::M16N16K16,
        ))],
        vec![
            block(
                vec![Statement::WmmaZero {
                    dtype: WmmaDtype::F16,
                    shape: WmmaShape::M16N16K16,
                    dst: l(1),
                }],
                Terminator::SwitchInt {
                    discr: copy(1),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 1 })],
                        otherwise: BlockId { index: 1 },
                    },
                },
            ),
            block(vec![], Terminator::Return),
        ],
    );
    body.workgroup_size = [32, 1, 1];
    let error = body.verify().expect_err("a fragment cannot be branched on");
    assert!(matches!(
        error.kind,
        VerifyErrorKind::InvalidOperandType {
            what: "switch discriminant",
            ..
        }
    ));
}

/// Positive counterpart to the loop probe above: a barrier inside a loop whose trip count is
/// thread-uniform (a compile-time-like bound, like kernelgen's top-k/top-p bisection loops) is not
/// even a candidate for this check - the loop header's own condition is uniform, so every lane agrees
/// on how many times to go around and hits the same barrier the same number of times.
#[test]
fn a_barrier_inside_a_thread_uniform_loop_passes() {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Bool],
        vec![
            // bb0: i = 0 -> bb1
            block(
                vec![Statement::Assign(
                    Place::local(l(1)),
                    constant(Constant::Usize(0)),
                )],
                goto(1),
            ),
            // bb1 (header, uniform): cond = i < 10; false -> exit (bb4), true -> body (bb2)
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Lt, copy(1), Operand::Const(Constant::Usize(10))),
                )],
                Terminator::SwitchInt {
                    discr: copy(2),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 4 })],
                        otherwise: BlockId { index: 2 },
                    },
                },
            ),
            // bb2: barrier -> bb3
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 3 },
                },
            ),
            // bb3: i += 1 -> loop header
            block(
                vec![Statement::Assign(
                    Place::local(l(1)),
                    Rvalue::BinaryOp(BinOp::Add, copy(1), Operand::Const(Constant::Usize(1))),
                )],
                goto(1),
            ),
            // bb4: exit
            block(vec![], Terminator::Return),
        ],
    );
    body.verify().unwrap();
}

/// Positive counterpart to the multi-barrier probes above: a `LocalX` branch's two arms reconverge at
/// a plain (non-barrier) block, which then runs more code before eventually reaching a barrier. The
/// barrier sits strictly *after* the reconvergence point, so every lane is already back at the same
/// program point long before it, and is unaffected by it.
#[test]
fn a_reconverged_varying_branch_with_the_barrier_after_the_post_dominator_passes() {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Bool, Ty::Usize],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1 (varying): cond = lane == 0; false -> armB (bb3), true -> armA (bb2)
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Eq, copy(1), Operand::Const(Constant::Usize(0))),
                )],
                Terminator::SwitchInt {
                    discr: copy(2),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 3 })],
                        otherwise: BlockId { index: 2 },
                    },
                },
            ),
            // bb2 (armA): -> rejoin (bb4)
            block(vec![], goto(4)),
            // bb3 (armB): -> rejoin (bb4)
            block(vec![], goto(4)),
            // bb4 (reconvergence, plain block): x = 1 -> bb5
            block(
                vec![Statement::Assign(
                    Place::local(l(3)),
                    constant(Constant::Usize(1)),
                )],
                goto(5),
            ),
            // bb5: barrier, strictly after the reconvergence point -> bb6
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 6 },
                },
            ),
            // bb6: return
            block(vec![], Terminator::Return),
        ],
    );
    body.verify().unwrap();
}

// --- card 618 re-review (round 2) adversarial probes ---

/// Round-2 probe 1: a locally-safe inner varying branch (its own two sub-arms rejoin cleanly at
/// bb5, no barrier) sits inside one arm (bb2) of an outer varying branch (bb1); a barrier (bb6)
/// follows the inner join but precedes the outer join (bb8), and the outer branch's other arm
/// (bb7) skips straight to bb8, bypassing the barrier entirely. The outer branch's own
/// post-dominator (bb8, not the inner branch's bb5) must catch this, undisturbed by the inner
/// branch's independent, passing check.
#[test]
fn nested_varying_branches_with_a_barrier_between_the_inner_and_outer_reconvergence_is_rejected() {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Bool, Ty::Bool],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1 (outer varying): cond = lane == 0; false -> armB (bb7), true -> armA (bb2)
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Eq, copy(1), Operand::Const(Constant::Usize(0))),
                )],
                Terminator::SwitchInt {
                    discr: copy(2),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 7 })],
                        otherwise: BlockId { index: 2 },
                    },
                },
            ),
            // bb2 (armA, inner varying, locally safe): cond2 = lane == 0; false -> bb4, true -> bb3
            block(
                vec![Statement::Assign(
                    Place::local(l(3)),
                    Rvalue::BinaryOp(BinOp::Eq, copy(1), Operand::Const(Constant::Usize(0))),
                )],
                Terminator::SwitchInt {
                    discr: copy(3),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 4 })],
                        otherwise: BlockId { index: 3 },
                    },
                },
            ),
            // bb3 (inner true arm): -> inner join (bb5)
            block(vec![], goto(5)),
            // bb4 (inner false arm): -> inner join (bb5)
            block(vec![], goto(5)),
            // bb5 (inner join, no barrier yet): -> bb6
            block(vec![], goto(6)),
            // bb6: barrier, after the inner join but before the outer join -> bb8
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 8 },
                },
            ),
            // bb7 (armB): skips the barrier entirely -> outer join (bb8)
            block(vec![], goto(8)),
            // bb8 (outer join): return
            block(vec![], Terminator::Return),
        ],
    );
    assert_eq!(branch_of(&rejection(&body).1), BlockId { index: 1 });
}

/// Round-2 probe 2: one arm returns immediately, the other barriers then returns - no shared real
/// block before the body's exit, so the branch's immediate post-dominator is the virtual exit
/// itself (`reconverge: None`), exercising `block_before`'s unbounded search path.
#[test]
fn varying_branch_whose_post_dominator_is_the_virtual_exit_is_rejected() {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Bool],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1 (varying): cond = lane == 0; false -> bb2 (return), true -> bb3 (barrier)
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Eq, copy(1), Operand::Const(Constant::Usize(0))),
                )],
                Terminator::SwitchInt {
                    discr: copy(2),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 2 })],
                        otherwise: BlockId { index: 3 },
                    },
                },
            ),
            // bb2: immediate return, no barrier
            block(vec![], Terminator::Return),
            // bb3: barrier -> bb4
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 4 },
                },
            ),
            // bb4: return
            block(vec![], Terminator::Return),
        ],
    );
    let (site, kind) = rejection(&body);
    assert_eq!(site, at_terminator(1));
    assert!(
        matches!(
            &kind,
            VerifyErrorKind::DivergentBarrierReachability {
                branch,
                reconverge: None,
                ..
            } if *branch == BlockId { index: 1 }
        ),
        "{kind:?}"
    );
}

/// Round-2 probe 3: a do-while loop - the body (and its barrier) always runs at least once, and
/// the exit check `i < lane` (thread-varying, unlike the usual entry-gated loop) sits *after* the
/// barrier, not before it. The post-dominator computation must still find the block after the loop
/// as the exit check's immediate post-dominator despite the back edge, the same must-reach
/// reasoning as the entry-gated loop probe above, applied to the opposite loop shape.
#[test]
fn a_do_while_loop_with_a_thread_varying_exit_check_is_rejected() {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Usize, Ty::Usize, Ty::Bool],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1: i = 0 -> bb2
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    constant(Constant::Usize(0)),
                )],
                goto(2),
            ),
            // bb2 (loop body): barrier, unconditionally every iteration -> bb3
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 3 },
                },
            ),
            // bb3 (exit check, varying): cond = i < lane; false -> exit (bb5), true -> continue (bb4)
            block(
                vec![Statement::Assign(
                    Place::local(l(4)),
                    Rvalue::BinaryOp(BinOp::Lt, copy(2), copy(1)),
                )],
                Terminator::SwitchInt {
                    discr: copy(4),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 5 })],
                        otherwise: BlockId { index: 4 },
                    },
                },
            ),
            // bb4: i += 1 -> loop body (back edge)
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Add, copy(2), Operand::Const(Constant::Usize(1))),
                )],
                goto(2),
            ),
            // bb5 (after the loop): return
            block(vec![], Terminator::Return),
        ],
    );
    let (site, kind) = rejection(&body);
    assert_eq!(site, at_terminator(3));
    assert!(
        matches!(
            &kind,
            VerifyErrorKind::DivergentBarrierReachability {
                branch,
                barrier,
                reconverge: Some(reconverge),
            } if *branch == BlockId { index: 3 }
                && *barrier == BlockId { index: 2 }
                && *reconverge == BlockId { index: 5 }
        ),
        "{kind:?}"
    );
}

/// Round-2 probe 4: `buf[lane] = 7` is an *unconditional*, thread-varying-*indexed* store (always
/// executed - the store itself is not gated by any branch, only its target index varies); a later
/// uniform-indexed read `buf[0]` in the same straight-line block, with no intervening barrier,
/// feeds a branch to two different barriers. `racy` is a per-buffer flag, not per-index, so the
/// varying-indexed write still taints the uniform-indexed read of the same buffer.
#[test]
fn a_varying_indexed_store_taints_a_later_uniform_indexed_read_of_the_same_buffer() {
    let body = body_of(
        1,
        vec![
            buffer(Ty::U32, true),
            Ty::Usize,
            Ty::Usize,
            Ty::U32,
            Ty::Bool,
        ],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(2)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1: buf[lane] = 7 (unconditional); zero = 0; v = buf[zero]; cond = v == 7
            block(
                vec![
                    Statement::Assign(element(1, 2), Rvalue::Use(Operand::Const(Constant::U32(7)))),
                    Statement::Assign(Place::local(l(3)), constant(Constant::Usize(0))),
                    Statement::Assign(
                        Place::local(l(4)),
                        Rvalue::Use(Operand::Copy(element(1, 3))),
                    ),
                    Statement::Assign(
                        Place::local(l(5)),
                        Rvalue::BinaryOp(BinOp::Eq, copy(4), Operand::Const(Constant::U32(7))),
                    ),
                ],
                Terminator::SwitchInt {
                    discr: copy(5),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 3 })],
                        otherwise: BlockId { index: 2 },
                    },
                },
            ),
            // bb2: barrier -> bb4
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 4 },
                },
            ),
            // bb3: barrier -> bb5
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 5 },
                },
            ),
            // bb4: return
            block(vec![], Terminator::Return),
            // bb5: return
            block(vec![], Terminator::Return),
        ],
    );
    assert_eq!(branch_of(&rejection(&body).1), BlockId { index: 1 });
}

/// Round-2 probe 5: the same uniform-loop-with-a-barrier shape as
/// `a_barrier_inside_a_thread_uniform_loop_passes`, but the trip bound is derived from `GroupX`
/// through an arithmetic statement (`bound = g + 4`) instead of being read directly - confirms
/// uniformity propagates through `Rvalue::BinaryOp`, not just a bare copy of a `ThreadIndexCall`
/// destination.
#[test]
fn a_barrier_inside_a_loop_bound_by_an_arithmetic_expression_of_groupx_passes() {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Usize, Ty::Usize, Ty::Bool],
        vec![
            // bb0: g = GroupX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::GroupX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1: bound = g + 4 -> bb2
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Add, copy(1), Operand::Const(Constant::Usize(4))),
                )],
                goto(2),
            ),
            // bb2: i = 0 -> bb3
            block(
                vec![Statement::Assign(
                    Place::local(l(3)),
                    constant(Constant::Usize(0)),
                )],
                goto(3),
            ),
            // bb3 (header, uniform): cond = i < bound; false -> exit (bb6), true -> body (bb4)
            block(
                vec![Statement::Assign(
                    Place::local(l(4)),
                    Rvalue::BinaryOp(BinOp::Lt, copy(3), copy(2)),
                )],
                Terminator::SwitchInt {
                    discr: copy(4),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 6 })],
                        otherwise: BlockId { index: 4 },
                    },
                },
            ),
            // bb4: barrier -> bb5
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 5 },
                },
            ),
            // bb5: i += 1 -> loop header
            block(
                vec![Statement::Assign(
                    Place::local(l(3)),
                    Rvalue::BinaryOp(BinOp::Add, copy(3), Operand::Const(Constant::Usize(1))),
                )],
                goto(3),
            ),
            // bb6: exit
            block(vec![], Terminator::Return),
        ],
    );
    body.verify().unwrap();
}

/// Round-2 probe 6: a three-way `SwitchInt` (two explicit branch values plus `otherwise`) whose
/// every arm rejoins at one block before the barrier - confirms the all-arm fix (round-1 finding
/// 2) generalizes past a two-arm diamond to a genuine multi-way branch.
#[test]
fn a_three_way_switch_that_fully_rejoins_before_the_barrier_passes() {
    let body = body_of(
        0,
        vec![Ty::Usize, Ty::Usize],
        vec![
            // bb0: lane = LocalX -> bb1
            block(
                vec![],
                Terminator::ThreadIndexCall {
                    destination: Place::local(l(1)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            ),
            // bb1 (3-way varying): val = lane % 3; 0 -> bb2, 1 -> bb3, otherwise -> bb4
            block(
                vec![Statement::Assign(
                    Place::local(l(2)),
                    Rvalue::BinaryOp(BinOp::Rem, copy(1), Operand::Const(Constant::Usize(3))),
                )],
                Terminator::SwitchInt {
                    discr: copy(2),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 2 }), (1, BlockId { index: 3 })],
                        otherwise: BlockId { index: 4 },
                    },
                },
            ),
            // bb2: -> join (bb5)
            block(vec![], goto(5)),
            // bb3: -> join (bb5)
            block(vec![], goto(5)),
            // bb4: -> join (bb5)
            block(vec![], goto(5)),
            // bb5 (join): barrier -> bb6
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 6 },
                },
            ),
            // bb6: return
            block(vec![], Terminator::Return),
        ],
    );
    body.verify().unwrap();
}

/// Round-2 probe 7 (structural): a block unreachable from the entry block, itself containing a
/// divergent-looking `SwitchInt` to two different barriers. `post_dominators` computes over every
/// block that can reach the virtual exit regardless of forward reachability from the entry (no
/// indexing panic), and `verify_divergent_control`'s `state_in[b] == None` skip (the same pattern
/// `verify_definitions` already uses) excludes a block no lane ever executes from the check, so
/// `verify()` neither panics nor flags it.
#[test]
fn an_unreachable_block_with_a_divergent_switch_is_neither_flagged_nor_a_panic() {
    let body = body_of(
        0,
        vec![Ty::Bool],
        vec![
            // bb0 (the only block reachable from the entry): return.
            block(vec![], Terminator::Return),
            // bb1 (unreachable): a switch on a declared-but-never-assigned local, to two barriers.
            block(
                vec![],
                Terminator::SwitchInt {
                    discr: copy(1),
                    targets: SwitchTargets {
                        branches: vec![(0, BlockId { index: 2 })],
                        otherwise: BlockId { index: 3 },
                    },
                },
            ),
            // bb2: barrier -> bb4
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 4 },
                },
            ),
            // bb3: barrier -> bb5
            block(
                vec![],
                Terminator::Barrier {
                    target: BlockId { index: 5 },
                },
            ),
            // bb4: return
            block(vec![], Terminator::Return),
            // bb5: return
            block(vec![], Terminator::Return),
        ],
    );
    body.verify().unwrap();
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip() {
    let b = add_body();
    let json = serde_json::to_string(&b).unwrap();
    let back: Body = serde_json::from_str(&json).unwrap();
    assert_eq!(b, back);
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_dot4_and_s8_wmma_pack() {
    let shape = WmmaShape::M16N16K16;
    let body = Body::new(
        "q8_1_ir_round_trip",
        0,
        vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::I32,
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::matrix(WmmaMat::A, WmmaDtype::S8, shape)),
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::matrix(WmmaMat::B, WmmaDtype::S8, shape)),
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::accumulator(WmmaDtype::S8, shape)),
                mutable: true,
            },
        ],
        vec![BasicBlock {
            statements: vec![
                Statement::Assign(
                    Place::local(l(1)),
                    Rvalue::Dot4I8Signed {
                        a: Operand::Const(Constant::U32(0x0102_0304)),
                        b: Operand::Const(Constant::U32(0xFF01_FE02)),
                        acc: Operand::Const(Constant::I32(10)),
                    },
                ),
                Statement::WmmaZero {
                    dtype: WmmaDtype::S8,
                    shape,
                    dst: l(4),
                },
                Statement::WmmaPackS8 {
                    which: WmmaMat::A,
                    layout: LaneMap::NvptxM16N8K16,
                    words: vec![
                        Operand::Const(Constant::U32(1)),
                        Operand::Const(Constant::U32(2)),
                    ]
                    .into_boxed_slice(),
                    dst: l(2),
                },
                Statement::WmmaPackS8 {
                    which: WmmaMat::B,
                    layout: LaneMap::Rdna3,
                    words: vec![
                        Operand::Const(Constant::U32(1)),
                        Operand::Const(Constant::U32(2)),
                        Operand::Const(Constant::U32(3)),
                        Operand::Const(Constant::U32(4)),
                    ]
                    .into_boxed_slice(),
                    dst: l(3),
                },
                Statement::WmmaMma {
                    dtype: WmmaDtype::S8,
                    shape,
                    a: l(2),
                    b: l(3),
                    c: l(4),
                    dst: l(4),
                },
            ],
            terminator: Terminator::Return,
        }],
    );
    body.verify().unwrap();
    let json = serde_json::to_string(&body).unwrap();
    let back: Body = serde_json::from_str(&json).unwrap();
    assert_eq!(body, back);
}

// --- card 628: BinaryOpNoContract ------------------------------------------------------------

// card 671: no_contract_probe_kernel lives in `test_support` (see well_formed_bodies_verify's
// comment); `test_support::tests::fixture_bodies_verify` covers
// no_contract_probe_kernel(true/false).verify().

/// `Body::verify` must reject a `BinaryOpNoContract` whose `op` is not `Add`/`Sub`/`Mul` (`Div` here),
/// so a future producer cannot mark an op no backend's `emit_binop_no_contract` lowering handles.
/// Mutation: this row is a positive test of that rejection, not itself mutated - dropping the check in
/// `rvalue_ty`'s `BinaryOpNoContract` arm turns it green on the wrong body (accepted instead of
/// rejected), which is exactly what this test exists to catch.
#[test]
fn binary_op_no_contract_rejects_a_non_add_sub_mul_op() {
    let body = body_of(
        0,
        vec![Ty::F32, Ty::F32],
        vec![block(
            vec![Statement::Assign(
                Place::local(l(0)),
                Rvalue::BinaryOpNoContract(BinOp::Div, copy(1), copy(2)),
            )],
            Terminator::Return,
        )],
    );
    assert_eq!(
        rejection(&body),
        (
            at_statement(0, 0),
            VerifyErrorKind::UnsupportedNoContractOp { op: BinOp::Div }
        )
    );
}

/// `Body::verify` rejects a `BinaryOpNoContract` on a non-float (integer) operand: the marker exists to
/// keep a float multiply-add/-sub decode formula unfused, and every backend's `emit_binop_no_contract`
/// lowering (a constrained float intrinsic, an `fadd`/`fsub`/`fmul` mnemonic) assumes a float operand.
#[test]
fn binary_op_no_contract_rejects_a_non_float_operand() {
    let body = body_of(
        0,
        vec![Ty::I32, Ty::I32],
        vec![block(
            vec![Statement::Assign(
                Place::local(l(0)),
                Rvalue::BinaryOpNoContract(BinOp::Add, copy(1), copy(2)),
            )],
            Terminator::Return,
        )],
    );
    let (site, kind) = rejection(&body);
    assert_eq!(site, at_statement(0, 0));
    assert!(matches!(
        kind,
        VerifyErrorKind::InvalidOperandType {
            what: "no-contract binary operand",
            ..
        }
    ));
}

/// A multiply-add takes three `F32` operands: the probe verifies, and the same body with its addend replaced
/// by the `Usize` thread index is rejected naming the operand. Mutation: drop the operand check in the
/// verifier's `MulAdd` arm (return `F32` unconditionally); the ill-typed body verifies and this row goes red.
#[test]
fn a_mul_add_reads_three_f32_operands() {
    let good = crate::test_support::mul_add_probe_kernel(true);
    good.verify().expect("three f32 operands");
    let mut bad = good.clone();
    let Statement::Assign(_, Rvalue::MulAdd(_, _, addend)) = &mut bad.blocks[2].statements[0]
    else {
        panic!("the fused probe's first compute statement is the multiply-add");
    };
    *addend = Operand::Copy(Place::local(Local { index: 5 }));
    let (site, kind) = rejection(&bad);
    assert_eq!(site, at_statement(2, 0));
    assert!(
        matches!(kind, VerifyErrorKind::TypeMismatch { .. }),
        "{kind:?}"
    );
}

#[test]
fn pack_halves_verifies_operand_types_and_packs_bits_in_interpreter() {
    use crate::interp::{Buffer, run};
    use crate::{FragmentMajor, FragmentRole, WmmaDtype, WmmaShape};

    let slice_f32_ro = Ty::Ref {
        mutable: false,
        pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
    };
    let slice_u32_rw = Ty::Ref {
        mutable: true,
        pointee: Box::new(Ty::Slice(Box::new(Ty::U32))),
    };

    for (half_ty, enc_low, enc_high, vals) in [
        (
            Ty::F16,
            poot_tensor::float::f32_to_f16(1.5),
            poot_tensor::float::f32_to_f16(-2.25),
            [1.5f32, -2.25f32],
        ),
        (
            Ty::BF16,
            poot_tensor::float::f32_to_bf16(3.5),
            poot_tensor::float::f32_to_bf16(-0.5),
            [3.5f32, -0.5f32],
        ),
    ] {
        let body = Body::new(
            "pack_halves_probe",
            2,
            vec![
                LocalDecl {
                    ty: Ty::Unit,
                    mutable: false,
                },
                LocalDecl {
                    ty: slice_f32_ro.clone(),
                    mutable: false,
                },
                LocalDecl {
                    ty: slice_u32_rw.clone(),
                    mutable: true,
                },
                LocalDecl {
                    ty: Ty::F32,
                    mutable: false,
                },
                LocalDecl {
                    ty: Ty::F32,
                    mutable: false,
                },
                LocalDecl {
                    ty: half_ty.clone(),
                    mutable: false,
                },
                LocalDecl {
                    ty: half_ty.clone(),
                    mutable: false,
                },
                LocalDecl {
                    ty: Ty::U32,
                    mutable: false,
                },
                LocalDecl {
                    ty: Ty::Usize,
                    mutable: false,
                },
                LocalDecl {
                    ty: Ty::Usize,
                    mutable: false,
                },
            ],
            vec![block(
                vec![
                    Statement::Assign(
                        Place::local(l(8)),
                        Rvalue::Use(Operand::Const(Constant::Usize(0))),
                    ),
                    Statement::Assign(
                        Place::local(l(9)),
                        Rvalue::Use(Operand::Const(Constant::Usize(1))),
                    ),
                    Statement::Assign(
                        Place::local(l(3)),
                        Rvalue::Use(Operand::Copy(Place {
                            local: l(1),
                            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(8))],
                        })),
                    ),
                    Statement::Assign(
                        Place::local(l(4)),
                        Rvalue::Use(Operand::Copy(Place {
                            local: l(1),
                            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(9))],
                        })),
                    ),
                    Statement::Assign(
                        Place::local(l(5)),
                        Rvalue::Cast {
                            to: half_ty.clone(),
                            operand: copy(3),
                        },
                    ),
                    Statement::Assign(
                        Place::local(l(6)),
                        Rvalue::Cast {
                            to: half_ty.clone(),
                            operand: copy(4),
                        },
                    ),
                    Statement::Assign(
                        Place::local(l(7)),
                        Rvalue::PackHalves {
                            low: copy(5),
                            high: copy(6),
                        },
                    ),
                    Statement::Assign(
                        Place {
                            local: l(2),
                            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(8))],
                        },
                        Rvalue::Use(copy(7)),
                    ),
                ],
                Terminator::Return,
            )],
        );
        body.verify().expect("valid PackHalves body");
        let mut buffers = [Buffer::from_f32s(&vals), Buffer::from_u32s(&[0u32])];
        run(&body, [1, 1, 1], &mut buffers).expect("interpreter runs PackHalves");
        let got = buffers[1].to_u32s().unwrap()[0];
        let want = u32::from(enc_low) | (u32::from(enc_high) << 16);
        assert_eq!(got, want, "{half_ty:?}: bits {got:#010x} vs {want:#010x}");

        // Reject F32 operand to PackHalves.
        let mut bad_low = body.clone();
        bad_low.blocks[0].statements[6] = Statement::Assign(
            Place::local(l(7)),
            Rvalue::PackHalves {
                low: copy(3),
                high: copy(6),
            },
        );
        assert!(matches!(
            rejection(&bad_low).1,
            VerifyErrorKind::InvalidOperandType {
                what: "pack-halves operand",
                ..
            }
        ));

        // Reject mismatched high operand type (`low: F16|BF16`, `high: opposite` or `F32`).
        let mut bad_high = body.clone();
        bad_high.blocks[0].statements[6] = Statement::Assign(
            Place::local(l(7)),
            Rvalue::PackHalves {
                low: copy(5),
                high: copy(3),
            },
        );
        assert!(matches!(
            rejection(&bad_high).1,
            VerifyErrorKind::TypeMismatch {
                what: "pack-halves high",
                ..
            }
        ));
    }

    // Verify `WmmaLoadLds` and `WmmaStoreLds` reject incompatible LDS element types and odd U32 strides.
    let mut bad_load_ty = straight_line(
        vec![Ty::Fragment(FragmentTy::matrix(
            crate::WmmaMat::A,
            WmmaDtype::F16,
            WmmaShape::M16N16K16,
        ))],
        vec![Statement::WmmaLoadLds {
            role: FragmentRole::Matrix(crate::WmmaMat::A),
            dtype: WmmaDtype::F16,
            shape: WmmaShape::M16N16K16,
            array: 0,
            base: Operand::Const(Constant::Usize(0)),
            major: FragmentMajor::Row,
            stride: 24,
            dst: l(2),
        }],
    );
    bad_load_ty.workgroup_size = [32, 1, 1];
    bad_load_ty.workgroup_locals.push(WorkgroupLocalDecl {
        elem_ty: Ty::F32,
        len: 512,
    });
    assert_eq!(
        rejection(&bad_load_ty).1,
        VerifyErrorKind::TypeMismatch {
            what: "fragment matrix LDS array element",
            expected: Ty::F16,
            found: Ty::F32,
        }
    );

    let mut odd_u32_stride = bad_load_ty.clone();
    odd_u32_stride.workgroup_locals[0].elem_ty = Ty::U32;
    if let Statement::WmmaLoadLds { stride, .. } = &mut odd_u32_stride.blocks[0].statements[0] {
        *stride = 25;
    }
    assert_eq!(
        rejection(&odd_u32_stride).1,
        VerifyErrorKind::InvalidOperandType {
            what: "packed U32 fragment LDS load requires an even stride",
            found: Ty::U32,
        }
    );

    // Even stride with Ty::U32 verifies cleanly.
    if let Statement::WmmaLoadLds { stride, .. } = &mut odd_u32_stride.blocks[0].statements[0] {
        *stride = 24;
    }
    odd_u32_stride
        .verify()
        .expect("even stride on U32 pool verifies");

    let acc_frag = FragmentTy::accumulator(WmmaDtype::F16, WmmaShape::M16N16K16);
    let mut bad_store_ty = straight_line(
        vec![Ty::Fragment(acc_frag)],
        vec![
            Statement::WmmaZero {
                dtype: WmmaDtype::F16,
                shape: WmmaShape::M16N16K16,
                dst: l(2),
            },
            Statement::WmmaStoreLds {
                dtype: WmmaDtype::F16,
                shape: WmmaShape::M16N16K16,
                array: 0,
                base: Operand::Const(Constant::Usize(0)),
                major: FragmentMajor::Row,
                stride: 16,
                src: l(2),
            },
        ],
    );
    bad_store_ty.workgroup_size = [32, 1, 1];
    bad_store_ty.workgroup_locals.push(WorkgroupLocalDecl {
        elem_ty: Ty::F16,
        len: 256,
    });
    assert_eq!(
        rejection(&bad_store_ty).1,
        VerifyErrorKind::TypeMismatch {
            what: "fragment accumulator LDS array element",
            expected: Ty::F32,
            found: Ty::F16,
        }
    );
}
