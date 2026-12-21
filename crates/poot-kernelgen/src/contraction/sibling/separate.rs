//! Separate (grid-partitioned) multi-output horizontal sibling GEMV emission.

use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, Operand, Place, Rvalue,
    Statement, Terminator, Ty, WorkgroupLocalDecl,
};
use poot_target::RoundingConversions;

use super::super::GemvActivation;
use super::super::epilogue::{BoundEpilogue, Epilogue, emit_epilogue};
use super::super::gemv::{
    ActivationSource, GemvLaunch, RunAt, RunRead, column_tree_rounds, emit_activation_groups,
    row_of, zero,
};
use super::super::prologue::{GemvPrologue, emit_gemv_prologue};
use super::{
    ArmBlocks, ArmLane, ColumnTree, GENERATOR, WeightPlan, emit_arm_lane_setup,
    emit_shared_column_tree,
};
use crate::KernelGenError;
use crate::emit::{Emit, bin, copy, cu};
use crate::helpers::{Alloc, WeightLane, elem, guard, ld, local, slice_dtype, slice_f32};

#[derive(Default)]
struct CarriedSingleRuns {
    slots: Vec<Vec<Vec<Local>>>,
}

impl CarriedSingleRuns {
    fn declare(&mut self, al: &mut Alloc, depth: usize, loaded: &[Vec<Local>]) {
        if self.slots.is_empty() {
            self.slots = (0..depth)
                .map(|_| {
                    loaded
                        .iter()
                        .map(|state| {
                            state
                                .iter()
                                .map(|l| {
                                    let ty = al.locals[l.index as usize].ty.clone();
                                    al.add(ty, true)
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
        }
    }

    fn zeroes(&self, al: &Alloc) -> Vec<Statement> {
        self.slots
            .iter()
            .flatten()
            .flatten()
            .map(|state| {
                let ty = al.locals[state.index as usize].ty.clone();
                Statement::Assign(Place::local(*state), Rvalue::Use(Operand::Const(zero(&ty))))
            })
            .collect()
    }
}

fn store_single_slot(e: &mut Emit, slot: &[Vec<Local>], loaded: &[Vec<Local>]) {
    for (dst_row, src_row) in slot.iter().zip(loaded) {
        for (&dst, &src) in dst_row.iter().zip(src_row) {
            e.assign(Place::local(dst), Rvalue::Use(copy(src)));
        }
    }
}

struct SingleArmLoop<'a> {
    frame: &'a ArmLane,
    launch: GemvLaunch,
    activation: ActivationSource,
    partials: Vec<Local>,
    k0: Local,
}

impl<'a> SingleArmLoop<'a> {
    fn new(
        al: &mut Alloc,
        frame: &'a ArmLane,
        launch: GemvLaunch,
        activation: ActivationSource,
        init_stmts: &mut Vec<Statement>,
    ) -> Self {
        let partials: Vec<Local> = (0..launch.rows).map(|_| al.add(Ty::F32, true)).collect();
        let k0 = al.add(Ty::Usize, true);
        for &partial in &partials {
            init_stmts.push(Statement::Assign(
                Place::local(partial),
                Rvalue::Use(Operand::Const(Constant::F32(0.0))),
            ));
        }
        init_stmts.push(Statement::Assign(
            Place::local(k0),
            Rvalue::Use(copy(frame.first_k)),
        ));
        Self {
            frame,
            launch,
            activation,
            partials,
            k0,
        }
    }

    fn trip_stride(&self) -> usize {
        self.launch.lanes_per_col() * self.launch.unroll
    }

    fn at(&self, row_index: usize, row: Local, k0: Local, count: usize) -> RunAt {
        RunAt {
            row_index,
            row,
            k0,
            count,
            k: self.frame.k,
            out_total: self.frame.out_total,
        }
    }

    fn fits(&self, e: &mut Emit, run_k0: Local) -> Local {
        let run_end = bin(
            e,
            Ty::Usize,
            BinOp::Add,
            copy(run_k0),
            cu(self.launch.unroll),
        );
        bin(e, Ty::Bool, BinOp::Le, copy(run_end), copy(self.frame.k))
    }

    fn load<R: RunRead>(
        &self,
        e: &mut Emit,
        read: &mut R,
        k0: Local,
        count: usize,
    ) -> Vec<Vec<Local>> {
        self.frame
            .weight_rows
            .iter()
            .enumerate()
            .map(|(row_index, &row)| read.load(e, self.at(row_index, row, k0, count)))
            .collect()
    }

    fn accumulate<R: RunRead>(
        &self,
        e: &mut Emit,
        read: &mut R,
        count: usize,
        loaded: &[Vec<Local>],
    ) {
        let values: Vec<Vec<Local>> = self
            .frame
            .weight_rows
            .iter()
            .enumerate()
            .zip(loaded)
            .map(|((row_index, &row), state)| {
                read.decode(e, self.at(row_index, row, self.k0, count), state)
            })
            .collect();
        // M == 1, Blocks(1): act_row_base is 0, so act_base is k0 directly.
        let grouped: Option<Vec<Local>> = match self.activation {
            ActivationSource::Global(act_local)
                if self.launch.activation == GemvActivation::Vec4
                    && count == self.launch.unroll =>
            {
                Some(emit_activation_groups(e, act_local, self.k0, count))
            }
            _ => None,
        };
        let mut sums = self.partials.clone();
        for j in 0..count {
            let act = match (&grouped, self.activation) {
                (Some(acts), _) => acts[j],
                (None, ActivationSource::Global(act_local)) => {
                    let act_idx = if j == 0 {
                        self.k0
                    } else {
                        bin(e, Ty::Usize, BinOp::Add, copy(self.k0), cu(j))
                    };
                    e.let_(
                        Ty::F32,
                        Rvalue::Use(Operand::Copy(elem(act_local, act_idx))),
                    )
                }
                (None, ActivationSource::Lds(array)) => {
                    let act_idx = if j == 0 {
                        self.k0
                    } else {
                        bin(e, Ty::Usize, BinOp::Add, copy(self.k0), cu(j))
                    };
                    e.read_lds(Ty::F32, array, copy(act_idx))
                }
            };
            for (sum, row_values) in sums.iter_mut().zip(&values) {
                let product = bin(e, Ty::F32, BinOp::Mul, copy(act), copy(row_values[j]));
                *sum = bin(e, Ty::F32, BinOp::Add, copy(*sum), copy(product));
            }
        }
        for (&partial, &sum) in self.partials.iter().zip(&sums) {
            e.assign(Place::local(partial), Rvalue::Use(copy(sum)));
        }
    }

    fn advance(&self, e: &mut Emit, by: usize) {
        let next_k0 = bin(e, Ty::Usize, BinOp::Add, copy(self.k0), cu(by));
        e.assign(Place::local(self.k0), Rvalue::Use(copy(next_k0)));
    }
}

struct SeparateArmSpec<'a> {
    group: Local,
    wg_offset: usize,
    lane: Local,
    launch: GemvLaunch,
    activation: ActivationSource,
    metadata: Local,
    out: Local,
    conversions: RoundingConversions,
    epilogue: Option<BoundEpilogue<'a>>,
}

fn emit_separate_arm<R: RunRead>(
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    arm: SeparateArmSpec<'_>,
    read: &mut R,
) -> usize {
    let ahead = arm.launch.depth - 1;
    let setup_idx = blocks.len() as u32;
    let layout = ArmBlocks::at(setup_idx + 1, ahead, arm.launch.partial_tail);
    let (frame, mut init_stmts) = emit_arm_lane_setup(
        al,
        arm.group,
        arm.wg_offset,
        arm.lane,
        arm.launch,
        arm.metadata,
        arm.out,
    );
    let run = SingleArmLoop::new(al, &frame, arm.launch, arm.activation, &mut init_stmts);
    let mut carried = CarriedSingleRuns::default();

    let (k0, unroll, trip_stride) = (run.k0, run.launch.unroll, run.trip_stride());
    let mut prologue_blocks = Vec::with_capacity(2 * ahead);
    for step in 0..ahead {
        let guard_idx = layout.prologue_start + 2 * step as u32;
        let next = if step + 1 < ahead {
            guard_idx + 2
        } else {
            layout.head
        };
        let mut check = Emit::new(al);
        let run_k0 = if step == 0 {
            k0
        } else {
            bin(
                &mut check,
                Ty::Usize,
                BinOp::Add,
                copy(k0),
                cu(step * trip_stride),
            )
        };
        let run_fits = run.fits(&mut check, run_k0);
        prologue_blocks.push(BasicBlock {
            statements: check.take(),
            terminator: guard(run_fits, next, guard_idx + 1),
        });
        let mut issue = Emit::new(al);
        let loaded = run.load(&mut issue, read, run_k0, unroll);
        carried.declare(issue.parts().0, run.launch.depth, &loaded);
        store_single_slot(&mut issue, &carried.slots[step], &loaded);
        prologue_blocks.push(BasicBlock {
            statements: issue.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: next },
            },
        });
    }
    init_stmts.extend(carried.zeroes(al));

    blocks.push(BasicBlock {
        statements: init_stmts,
        terminator: Terminator::Goto {
            target: BlockId {
                index: if ahead == 0 {
                    layout.head
                } else {
                    layout.prologue_start
                },
            },
        },
    });
    blocks.extend(prologue_blocks);

    let mut guard_e = Emit::new(al);
    let run_fits = run.fits(&mut guard_e, k0);
    blocks.push(BasicBlock {
        statements: guard_e.take(),
        terminator: guard(
            run_fits,
            layout.tail_guard,
            layout.prefetch.map_or(layout.body, |(g_idx, _)| g_idx),
        ),
    });
    if let Some((guard_idx, load_idx)) = layout.prefetch {
        let mut check = Emit::new(al);
        let far_k0 = bin(
            &mut check,
            Ty::Usize,
            BinOp::Add,
            copy(k0),
            cu(ahead * trip_stride),
        );
        let far_fits = run.fits(&mut check, far_k0);
        blocks.push(BasicBlock {
            statements: check.take(),
            terminator: guard(far_fits, layout.body, load_idx),
        });
        let mut issue = Emit::new(al);
        let loaded = run.load(&mut issue, read, far_k0, unroll);
        store_single_slot(&mut issue, &carried.slots[ahead], &loaded);
        debug_assert_eq!(guard_idx + 1, load_idx);
        blocks.push(BasicBlock {
            statements: issue.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: layout.body },
            },
        });
    }
    let mut body_e = Emit::new(al);
    if ahead == 0 {
        let loaded = run.load(&mut body_e, read, k0, unroll);
        run.accumulate(&mut body_e, read, unroll, &loaded);
    } else {
        run.accumulate(&mut body_e, read, unroll, &carried.slots[0]);
        for slot in 0..ahead {
            store_single_slot(&mut body_e, &carried.slots[slot], &carried.slots[slot + 1]);
        }
    }
    run.advance(&mut body_e, trip_stride);
    blocks.push(BasicBlock {
        statements: body_e.take(),
        terminator: Terminator::Goto {
            target: BlockId { index: layout.head },
        },
    });

    if arm.launch.partial_tail {
        let mut tail_check = Emit::new(al);
        let in_k = bin(
            &mut tail_check,
            Ty::Bool,
            BinOp::Lt,
            copy(k0),
            copy(frame.k),
        );
        blocks.push(BasicBlock {
            statements: tail_check.take(),
            terminator: guard(in_k, layout.lds_write, layout.tail_block),
        });
        let mut tail = Emit::new(al);
        let loaded = run.load(&mut tail, read, k0, 1);
        run.accumulate(&mut tail, read, 1, &loaded);
        run.advance(&mut tail, 1);
        blocks.push(BasicBlock {
            statements: tail.take(),
            terminator: Terminator::Goto {
                target: BlockId {
                    index: layout.tail_guard,
                },
            },
        });
    }

    let mut publish = Emit::new(al);
    for (r, &partial) in run.partials.iter().enumerate() {
        publish.write_lds(r as u8, copy(frame.lds_slot), copy(partial));
    }
    blocks.push(BasicBlock {
        statements: publish.take(),
        terminator: Terminator::Barrier {
            target: BlockId {
                index: layout.round_start,
            },
        },
    });

    let round_start = layout.round_start;
    debug_assert_eq!(blocks.len() as u32, round_start);
    let rounds = column_tree_rounds(arm.launch.lanes_per_col());
    let final_branch = round_start + 3 * rounds.len() as u32;
    emit_shared_column_tree(
        al,
        blocks,
        ColumnTree {
            lane: frame.lane,
            cols: arm.launch.cols,
            array_count: arm.launch.rows as u8,
            rounds: &rounds,
            round_start,
            final_branch,
        },
    );

    let rows = arm.launch.rows;
    let cols = arm.launch.cols;
    let returns = final_branch + 2 * rows as u32;
    for r in 0..rows {
        let guard_idx = final_branch + 2 * r as u32;
        let mut store_guard = Emit::new(al);
        let column = bin(
            &mut store_guard,
            Ty::Usize,
            BinOp::Add,
            copy(frame.group_base),
            copy(frame.lane),
        );
        let store_col = row_of(&mut store_guard, column, rows, r);
        let is_column_lane = bin(
            &mut store_guard,
            Ty::Bool,
            BinOp::Lt,
            copy(frame.lane),
            cu(cols),
        );
        let in_out = bin(
            &mut store_guard,
            Ty::Bool,
            BinOp::Lt,
            copy(store_col),
            copy(frame.out_total),
        );
        let stores = bin(
            &mut store_guard,
            Ty::Bool,
            BinOp::BitAnd,
            copy(is_column_lane),
            copy(in_out),
        );
        let after = if r + 1 < rows { guard_idx + 2 } else { returns };
        blocks.push(BasicBlock {
            statements: store_guard.take(),
            terminator: guard(stores, after, guard_idx + 1),
        });
        let mut store = Emit::new(al);
        let sum = store.read_lds(Ty::F32, r as u8, copy(frame.lane));
        let value = match arm.epilogue {
            Some(BoundEpilogue {
                epilogue,
                leaves,
                lanes,
            }) => emit_epilogue(
                &mut store,
                epilogue,
                arm.conversions,
                store_col,
                leaves,
                lanes,
                sum,
            ),
            None => sum,
        };
        store.assign(elem(arm.out, store_col), Rvalue::Use(copy(value)));
        blocks.push(BasicBlock {
            statements: store.take(),
            terminator: Terminator::Goto {
                target: BlockId { index: after },
            },
        });
    }
    debug_assert_eq!(blocks.len() as u32, returns);
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return,
    });
    returns as usize
}

#[expect(
    clippy::too_many_arguments,
    reason = "separate sibling body takes name, weight plan, launch, k, per-sibling widths/epilogues, optional prologue, conversions, and LDS cap"
)]
pub(super) fn emit_separate_body(
    name: &str,
    weight_plan: &WeightPlan,
    launch: GemvLaunch,
    k: usize,
    ns: &[usize],
    epilogues: &[Option<Epilogue>],
    prologue: Option<&GemvPrologue>,
    conversions: RoundingConversions,
    lds_bytes_cap: u32,
) -> Result<Body, KernelGenError> {
    let siblings = ns.len();
    let sources_per_sibling = weight_plan.sources_per_sibling();
    let mut per_sibling_lanes: Vec<Vec<Option<WeightLane>>> = Vec::with_capacity(siblings);
    for epilogue in epilogues {
        per_sibling_lanes.push(match epilogue {
            Some(ep) => ep.lanes(GENERATOR)?,
            None => Vec::new(),
        });
    }

    // Params: [Unit, (prologue leaves.. | activation), W_0.., ..., W_{S-1}.., extras_0.., ..., extras_{S-1}.., metadata, side_out_1.., out_0]
    let mut params = vec![ld(Ty::Unit, false)];
    let (pro_lanes, pro_lds, activation) = match prologue {
        Some(pro) => {
            let p_lanes = pro.validate(k, launch.width, GENERATOR)?;
            let lds = pro.plan_lds(launch.rows, launch.width, lds_bytes_cap, GENERATOR)?;
            GemvPrologue::push_leaf_params(&p_lanes, &mut params);
            let act = ActivationSource::Lds(lds.act_array);
            (Some(p_lanes), Some(lds), act)
        }
        None => {
            params.push(ld(slice_f32(false), false));
            (None, None, ActivationSource::Global(local(1)))
        }
    };
    let weights_start = params.len() as u32;
    for _ in 0..siblings {
        weight_plan.push_sibling_params(&mut params);
    }
    let mut sibling_leaf_locals: Vec<Vec<Local>> = Vec::with_capacity(siblings);
    for (epilogue, lanes) in epilogues.iter().zip(&per_sibling_lanes) {
        let start = params.len() as u32;
        if let Some(ep) = epilogue {
            params.extend(lanes.iter().map(|&lane| ep.leaf_param(lane)));
        }
        let end = params.len() as u32;
        sibling_leaf_locals.push((start..end).map(local).collect());
    }
    let metadata = local(params.len() as u32);
    params.push(ld(slice_dtype(Ty::U32, false), false));
    let side_outs_start = params.len() as u32;
    for _ in 1..siblings {
        params.push(ld(slice_f32(true), true));
    }
    let out_0 = local(params.len() as u32);
    params.push(ld(slice_f32(true), true));
    let param_count = (params.len() - 1) as u32;

    let mut al = Alloc::new(params);
    let group = al.add(Ty::Usize, false);
    let lane = al.add(Ty::Usize, false);

    let mut blocks = vec![
        BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::ThreadIndexCall {
                destination: Place::local(group),
                dim: IndexAxis::GroupX,
                target: BlockId { index: 1 },
            },
        },
        BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::ThreadIndexCall {
                destination: Place::local(lane),
                dim: IndexAxis::LocalX,
                target: BlockId { index: 2 },
            },
        },
    ];

    let extra_lds_decls = match (prologue, &pro_lanes, pro_lds) {
        (Some(pro), Some(p_lanes), Some(lds)) => {
            emit_gemv_prologue(
                pro,
                p_lanes,
                &mut al,
                &mut blocks,
                lane,
                launch.width,
                &lds,
                conversions,
            )?;
            lds.extra_decls
        }
        _ => Vec::new(),
    };

    let cols_per_wg = launch.cols * launch.rows;
    let mut cum_wgs = 0usize;
    let mut arm_exits = Vec::with_capacity(siblings);
    for s in 0..siblings {
        let wg_offset = cum_wgs;
        let g_s = ns[s].div_ceil(cols_per_wg);
        cum_wgs += g_s;

        let dispatch_idx = (s + 1 < siblings).then(|| {
            let idx = blocks.len() as u32;
            let mut check = Emit::new(&mut al);
            let in_arm = bin(&mut check, Ty::Bool, BinOp::Lt, copy(group), cu(cum_wgs));
            blocks.push(BasicBlock {
                statements: check.take(),
                terminator: guard(in_arm, 0, idx + 1),
            });
            idx as usize
        });

        let first_weight_param = weights_start + (s * sources_per_sibling) as u32;
        let mut reader = weight_plan.reader(first_weight_param);
        let out_s = if s == 0 {
            out_0
        } else {
            local(side_outs_start + (s - 1) as u32)
        };
        let bound_epilogue = epilogues[s].as_ref().map(|epilogue| BoundEpilogue {
            epilogue,
            leaves: &sibling_leaf_locals[s],
            lanes: &per_sibling_lanes[s],
        });
        let arm_exit = emit_separate_arm(
            &mut al,
            &mut blocks,
            SeparateArmSpec {
                group,
                wg_offset,
                lane,
                launch,
                activation,
                metadata,
                out: out_s,
                conversions,
                epilogue: bound_epilogue,
            },
            &mut reader,
        );
        arm_exits.push(arm_exit);

        if let Some(idx) = dispatch_idx {
            let next_arm = blocks.len() as u32;
            if let Terminator::SwitchInt { targets, .. } = &mut blocks[idx].terminator {
                targets.branches[0].1 = BlockId { index: next_arm };
            }
        }
    }

    // Route all sibling arms to one shared Return block so every dispatch SwitchInt has a real
    // post-dominator (< blocks.len()), allowing poot-codegen::structurize to insert private merge
    // blocks for nested selections and pass spirv-val (VUID-VkShaderModuleCreateInfo-pCode-08737).
    let exit_block = blocks.len() as u32;
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return,
    });
    for arm_exit in arm_exits {
        blocks[arm_exit].terminator = Terminator::Goto {
            target: BlockId { index: exit_block },
        };
    }

    let mut body = Body::new(name, param_count, al.locals, blocks);
    body.workgroup_size = [launch.width as u32, 1, 1];
    let mut workgroup_locals: Vec<WorkgroupLocalDecl> = (0..launch.rows)
        .map(|_| WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: launch.width as u32,
        })
        .collect();
    workgroup_locals.extend(extra_lds_decls);
    body.workgroup_locals = workgroup_locals;
    body.constant_tables = weight_plan.constant_tables();
    Ok(body)
}
