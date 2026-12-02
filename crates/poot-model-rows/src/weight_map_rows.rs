//! Card 564's device rows over the mapped qwen2 model of [`poot_models::test_support::weight_map`]: a backend's
//! tests run [`run_steps`] on their own `Executor` and compare with the caller's oracle; nothing here depends on
//! `poot-eval`.

use std::collections::HashMap;
use std::sync::Arc;

use crate::exact_options;
use poot_executor::{ExecError, Executor, NoSync, StepInputs};
use poot_executor_parity::token_step::{TokenStep, chunked_steps, decode_steps};
use poot_graph_ir::analysis::Tier2Class;
use poot_graph_ir::{Graph, Slot, SlotKey};
use poot_graph_plan::{CompileOptions, Target, test_support::compile_single};
use poot_models::model::Model;
use poot_models::registry::{RawConfig, Registry};
use poot_models::test_support::dense::{Dense, Family};
use poot_models::test_support::weight_map::{
    CAPACITY, DIMS, MappedModel, Projections, Qwen2Dims, dense_entry, fused, qwen2, random, trace,
};
use poot_quant::format::WeightFormat;
use poot_quant::weights::{WeightEntry, WeightKey, WeightStore};
use poot_tensor::{DType, HostTensor, HostView};
use poot_test_util::assert_close_scaled;
use poot_weights::{WeightMap, WeightRole, WeightView};

/// What [`run_steps`] returns: each step's logits, and the numerics class they are compared within.
pub struct Run {
    /// Each step's logits.
    pub logits: Vec<Vec<f32>>,
    /// The loosest class among the programs the steps ran: the class the run's logits are compared with an
    /// oracle within, or with another run's (`a.class.max(b.class)`).
    pub class: Tier2Class,
}

/// Load `store` bound through `map` on `exec`, then run `steps` in order over carried state (zero at
/// the start), one entry per distinct token count, each traced over [`CAPACITY`].
/// `options` is what every entry compiles under (a fixture states a buffer limit through it). Returns each
/// step's logits and the class of the programs it ran.
pub fn run_steps(
    exec: &mut dyn Executor,
    target: Target,
    model: &dyn Model,
    store: Arc<WeightStore>,
    map: Arc<WeightMap>,
    steps: &[TokenStep],
    options: &CompileOptions,
) -> Result<Run, ExecError> {
    let exe = exec.load_weights(store, Arc::clone(&map), None)?;
    let mut entries = HashMap::new();
    let mut logits = Vec::with_capacity(steps.len());
    let mut class = Tier2Class::BitExact;
    for step in steps {
        let key = step.ids.len();
        let entry = match entries.get(&key) {
            Some(&entry) => entry,
            None => {
                let g = trace(model, &map, step.ids.len(), CAPACITY);
                let program = compile_single(&g, target, options).expect("the step compiles");
                class = class.max(program.numerics_class());
                let entry = exec.add_entry(exe, &program)?;
                entries.insert(key, entry);
                entry
            }
        };
        let out = exec
            .step(exe, entry, &step.inputs(), &mut NoSync)?
            .to_host()?;
        logits.push(out.as_f32().expect("f32 logits").to_vec());
    }
    exec.unload(exe)?;
    Ok(Run { logits, class })
}

/// The caller's CPU oracle for one step of a mapped graph (`poot_eval::test_support::weight_map_oracle::
/// eval_mapped`): the graph, the store and map its weights bind through, the step's slots and the
/// carried state; returns the output and the state outputs.
pub type MappedOracle<'a> = dyn Fn(
        &Graph,
        &WeightStore,
        &WeightMap,
        &[(SlotKey, HostTensor)],
        &[HostTensor],
    ) -> (HostTensor, Vec<HostTensor>)
    + 'a;

/// SC-001: qwen2's one body over a `projections` store, bound through the weight map: a
/// prefill of three tokens and the decode after it each equal the oracle on the same graph, state
/// carried. `bind` is the map the device binds through (the model's own; a mutation swaps views).
pub fn check_matches_oracle(
    exec: &mut dyn Executor,
    target: Target,
    projections: Projections,
    oracle: &MappedOracle<'_>,
    bind: &dyn Fn(&WeightMap, &WeightStore) -> WeightMap,
) {
    let m = qwen2(DIMS, projections, DType::BF16);
    let steps = [TokenStep::new(&[3, 1, 4], 0), TokenStep::new(&[1], 3)];
    assert_run_matches_oracle(
        exec,
        target,
        &m,
        &steps,
        oracle,
        bind,
        &format!("{projections:?}"),
    );
}

/// POOT-1423: a model with an F32 embedding table (a hosted gather's rows are an F32 slot, a different lane
/// from the BF16 one [`check_matches_oracle`] covers) on a vocabulary wide enough to name ids past the first
/// rows: every step's logits equal the oracle's. The sole-reader table is hosted, so it is bound host-side
/// here, never as a device gather.
pub fn check_f32_embed_matches_oracle(
    exec: &mut dyn Executor,
    target: Target,
    oracle: &MappedOracle<'_>,
) {
    let m = qwen2(
        Qwen2Dims { vocab: 256, ..DIMS },
        Projections::Bf16,
        DType::F32,
    );
    let steps = [TokenStep::new(&[200, 1, 77], 0), TokenStep::new(&[255], 3)];
    assert_run_matches_oracle(
        exec,
        target,
        &m,
        &steps,
        oracle,
        &|map, _| map.clone(),
        "f32 embed",
    );
}

/// `steps` through the driver over `m` (its map rebound by `bind`), each step's logits equal to the oracle's
/// on the same graph, state carried.
fn assert_run_matches_oracle(
    exec: &mut dyn Executor,
    target: Target,
    m: &MappedModel,
    steps: &[TokenStep],
    oracle: &MappedOracle<'_>,
    bind: &dyn Fn(&WeightMap, &WeightStore) -> WeightMap,
    label: &str,
) {
    let got = run_steps(
        exec,
        target,
        m.model.as_ref(),
        Arc::clone(&m.store),
        Arc::new(bind(&m.map, &m.store)),
        steps,
        &exact_options(),
    )
    .unwrap_or_else(|e| panic!("{label}: {e}"));
    let got_class = got.class;
    let mut state: Vec<HostTensor> = Vec::new();
    for (step, got) in steps.iter().zip(&got.logits) {
        let g = trace(m.model.as_ref(), &m.map, step.ids.len(), CAPACITY);
        if state.is_empty() {
            state = g
                .state()
                .map(|(input, _)| {
                    HostTensor::zeros_of(g.aval(input).dtype, g.aval(input).shape.clone())
                })
                .collect();
        }
        let (want, next) = oracle(&g, &m.store, &m.map, &step.slots(), &state);
        state = next;
        assert_close_scaled(
            got,
            want.as_f32().expect("f32 logits"),
            got_class.tolerance(),
            &format!("{label} at {}", step.start),
        );
    }
}

/// Every logits row of `logits` (one `[1, tokens, vocab]` block per step), in token order.
fn token_rows(logits: &[Vec<f32>], vocab: usize) -> Vec<Vec<f32>> {
    logits
        .iter()
        .flat_map(|step| step.chunks(vocab).map(<[f32]>::to_vec))
        .collect()
}

/// SC-001 (R-562-6, Card 732's device half): a prompt prefilled in chunks of 1, of 3 and whole,
/// then decoded, gives every token's logits equal to token-by-token decode of the same sequence.
pub fn check_chunked_prefill(exec: &mut dyn Executor, target: Target) {
    let m = qwen2(DIMS, Projections::Bf16, DType::BF16);
    let (prompt, decode) = ([3, 1, 4, 1, 5, 9], [2, 6]);
    let run = |exec: &mut dyn Executor, steps: &[TokenStep]| {
        let logits = run_steps(
            exec,
            target,
            m.model.as_ref(),
            Arc::clone(&m.store),
            Arc::clone(&m.map),
            steps,
            &exact_options(),
        )
        .unwrap();
        (token_rows(&logits.logits, DIMS.vocab), logits.class)
    };
    let sequence: Vec<i32> = prompt.iter().chain(&decode).copied().collect();
    let (reference, reference_class) = run(exec, &decode_steps(&sequence));
    for chunk in [1, 3, prompt.len()] {
        let (got, class) = run(exec, &chunked_steps(&prompt, chunk, &decode));
        assert_eq!(got.len(), reference.len());
        for (position, (got, want)) in got.iter().zip(&reference).enumerate() {
            assert_close_scaled(
                got,
                want,
                class.max(reference_class).tolerance(),
                &format!("chunk {chunk}, position {position}"),
            );
        }
    }
}

/// SC-004: the fused store (Q/K/V by `RowRange` over one `[q + 2 kv, hidden]` entry) gives bit-identical
/// logits to the separately stored one: the same graph over
/// the same bytes.
pub fn check_fused_views(exec: &mut dyn Executor, target: Target, projections: Projections) {
    let m = qwen2(DIMS, projections, DType::BF16);
    let (store, map) = fused(&m);
    let steps = [TokenStep::new(&[3, 1, 4], 0), TokenStep::new(&[1], 3)];
    let run = |exec: &mut dyn Executor, store, map| {
        run_steps(
            exec,
            target,
            m.model.as_ref(),
            store,
            map,
            &steps,
            &exact_options(),
        )
        .unwrap_or_else(|e| panic!("{projections:?}: {e}"))
    };
    let separate = run(exec, Arc::clone(&m.store), Arc::clone(&m.map));
    let viewed = run(exec, store, map);
    for (step, (got, want)) in viewed.logits.iter().zip(&separate.logits).enumerate() {
        let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        let want: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
        assert!(
            got == want,
            "{projections:?} step {step}: the viewed store's logits differ from separate storage"
        );
    }
}

/// POOT-1423 SC-005: the hosted gathers on a real device. A dense F32 table and a packed Q8_0 table, each gathered
/// by the step's token (rows copied at bind time) and by an index the device computes (`token + 1`, rows copied at
/// a host sync), run through the production `load_weights`/`add_entry`/`step` path and give the CPU oracle's output
/// on the same unhosted graph. Every case must really be hosted: one hosted site, and one host sync exactly for the
/// device-indexed ones.
pub fn check_hosted_gathers(exec: &mut dyn Executor, target: Target, oracle: &MappedOracle<'_>) {
    use poot_graph_ir::{
        Builder, ElementwiseBinOp, Scalar, TensorType, Traced, WeightRef, packed_source_type,
    };
    use poot_quant::PackedWeight;

    const ROWS: usize = 40;
    const WIDTH: usize = 64;
    const IDS: [i32; 4] = [37, 0, 5, 12];
    let embed = poot_weights::WeightId::model(WeightRole::Embed);
    let head = poot_weights::WeightId::model(WeightRole::Head);
    let mut store = WeightStore::builder();
    store
        .insert(
            "dense",
            dense_entry(DType::F32, vec![ROWS, WIDTH], &random(ROWS * WIDTH, 11)),
        )
        .unwrap();
    store
        .insert(
            "packed",
            WeightEntry::Packed(Arc::new(poot_quant::test_support::packed::random_payload(
                WeightFormat::Q8_0,
                [ROWS, WIDTH],
                12,
            ))),
        )
        .unwrap();
    let store = Arc::new(store.build());
    let mut map = WeightMap::builder(&store);
    map.map(embed, WeightView::Stored(WeightKey::from("dense")))
        .unwrap();
    map.map(head, WeightView::Stored(WeightKey::from("packed")))
        .unwrap();
    let map = Arc::new(map.build());

    let mut tolerance = None;
    for (label, packed, device_indexed) in [
        ("dense, bind time", false, false),
        ("packed, bind time", true, false),
        ("dense, sync time", false, true),
        ("packed, sync time", true, true),
    ] {
        let b = Builder::for_tests();
        let token = b
            .slot(Slot::Token, TensorType::new(vec![IDS.len()], DType::I32))
            .unwrap();
        let ids = if device_indexed {
            b.binary_scalar(ElementwiseBinOp::Add, token, Scalar::I32(1))
                .unwrap()
        } else {
            token
        };
        let table: Traced = if packed {
            let descriptor = PackedWeight::try_new(WeightFormat::Q8_0, [ROWS, WIDTH]).unwrap();
            let sources: Vec<Traced> = descriptor
                .sources()
                .into_iter()
                .map(|role| {
                    b.weight(
                        WeightRef::whole(head).with_source(role),
                        packed_source_type(descriptor, role),
                    )
                    .unwrap()
                })
                .collect();
            b.packed_dequant(&sources, descriptor).unwrap()
        } else {
            b.weight(WeightRef::whole(embed), TensorType::f32(vec![ROWS, WIDTH]))
                .unwrap()
        };
        let rows = b.gather(table, 0, ids).unwrap();
        let out = b
            .binary_scalar(ElementwiseBinOp::Mul, rows, Scalar::F32(2.0))
            .unwrap();
        let g = b.finish(out).unwrap();

        let program = compile_single(&g, target, &exact_options()).expect("the graph compiles");
        assert_eq!(program.hosted().len(), 1, "{label}: the table is hosted");
        assert_eq!(
            program.sync_points().len(),
            usize::from(device_indexed),
            "{label}: one host sync exactly when the device computes the ids"
        );
        tolerance = Some(
            tolerance
                .unwrap_or(Tier2Class::BitExact)
                .max(program.numerics_class()),
        );
        let exe = exec
            .load_weights(Arc::clone(&store), Arc::clone(&map), None)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let entry = exec
            .add_entry(exe, &program)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let bytes: Vec<u8> = IDS.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape = [IDS.len()];
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Token, None),
            &shape,
            HostView::new(DType::I32, IDS.len(), &bytes).unwrap(),
        );
        let before = exec.stats();
        let got = exec
            .step(exe, entry, &inputs, &mut NoSync)
            .unwrap_or_else(|e| panic!("{label}: {e}"))
            .to_host()
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let after = exec.stats();
        assert_eq!(
            after.hosted_rows - before.hosted_rows,
            IDS.len() as u64,
            "{label}: rows copied"
        );
        assert_eq!(
            after.syncs - before.syncs,
            u64::from(device_indexed),
            "{label}: host syncs run"
        );
        let slots = [(
            SlotKey::new(Slot::Token, None),
            HostTensor::i32(vec![IDS.len()], IDS.to_vec()),
        )];
        let (want, _) = oracle(&g, &store, &map, &slots, &[]);
        assert_close_scaled(
            got.as_f32().expect("f32 rows"),
            want.as_f32().expect("f32 rows"),
            tolerance.expect("set above").tolerance(),
            label,
        );
        exec.unload(exe).unwrap();
    }
}

/// POOT-1017: the buffer limit of [`check_split_head`]: under the BF16 head (`[48, 64]`, 6144 bytes),
/// the embed table, and every projection (64 x 64 BF16 is 8192 bytes), so legalize splits the head (and the rest) into
/// row chunks and hosts the embed gather.
pub const SPLIT_LIMIT: u64 = 4096;

/// POOT-1017: the tiny qwen2's lm_head exceeds the target's single-buffer limit, so legalize splits it
/// (and every other weight over the limit) into `<name>.chunkN` consts the binder binds as row ranges of
/// the stored weight. A real driver load of that graph - prefill then decode through the production
/// `load_weights`/`add_entry`/`step` path - gives the unsplit run's logits and greedy tokens.
pub fn check_split_head(exec: &mut dyn Executor, target: Target) {
    // An F32 embedding: its hosted rows are an F32 slot, so no kernel computes in bf16 on the embed path.
    let m = qwen2(DIMS, Projections::Bf16, DType::F32);
    let steps = [TokenStep::new(&[3, 1, 4], 0), TokenStep::new(&[1], 3)];
    let capped = CompileOptions {
        buffer_limit: std::num::NonZeroU64::new(SPLIT_LIMIT),
        ..exact_options()
    };
    // The program the limit makes: the head split into chunks that each fit, the embed table hosted.
    let program = compile_single(
        &trace(m.model.as_ref(), &m.map, 1, CAPACITY),
        target,
        &capped,
    )
    .expect("the capped graph compiles");
    let (_, _, stage) = program.stages().next().expect("one stage");
    let g = stage.graph();
    let head_chunks = g
        .consts()
        .iter()
        .filter(|&&id| {
            g.meta(id)
                .name()
                .as_deref()
                .is_some_and(|n| n.starts_with("w.head.chunk"))
        })
        .count();
    assert!(head_chunks >= 2, "the head splits ({head_chunks} chunks)");
    for &id in g.consts() {
        let bytes = g.aval(id).numel() * g.aval(id).dtype.byte_size();
        assert!(
            bytes as u64 <= SPLIT_LIMIT,
            "{:?} ({bytes} bytes) fits the limit",
            g.meta(id).name()
        );
    }
    assert_eq!(program.hosted().len(), 1, "the embed table is hosted");
    let run = |exec: &mut dyn Executor, options: &CompileOptions| {
        run_steps(
            exec,
            target,
            m.model.as_ref(),
            Arc::clone(&m.store),
            Arc::clone(&m.map),
            &steps,
            options,
        )
        .unwrap_or_else(|e| panic!("{e}"))
    };
    let whole = run(exec, &exact_options());
    let chunked = run(exec, &capped);
    let greedy = |logits: &[f32]| {
        logits
            .chunks(DIMS.vocab)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(token, _)| token)
                    .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let tolerance = whole.class.max(chunked.class).tolerance();
    for (step, (got, want)) in chunked.logits.iter().zip(&whole.logits).enumerate() {
        assert_close_scaled(got, want, tolerance, &format!("split head, step {step}"));
        assert_eq!(
            greedy(got),
            greedy(want),
            "split head, step {step}: greedy tokens"
        );
    }
}

/// POOT-651: a qwen2.5-0.5B-shaped BF16 checkpoint whose head is tied to the embedding (two layers; vocab,
/// hidden, heads and intermediate width are the real ones) decodes through the weight map. Every step's
/// logits equal `oracle` within its program's numerics class, and the executable's `Weight` residency is exactly the stored tensors
/// at two bytes per element: the tied head and the embedding share one packed BF16 buffer and no F32 copy of the
/// head exists.
pub fn check_tied_head(exec: &mut dyn Executor, target: Target, oracle: &MappedOracle<'_>) {
    let dense = Dense::new(Family::Qwen2)
        .vocab(151936)
        .dims(896, 4864, 2)
        .heads(14, 2)
        .head_dim(64)
        .max_positions(64)
        .with("tie_word_embeddings", true);
    let full = dense.store(Projections::Bf16, DType::BF16, None);
    let mut builder = WeightStore::builder();
    let mut stored_bytes = 0u64;
    for (key, shape) in dense.tensors() {
        if key == "lm_head.weight" {
            continue;
        }
        stored_bytes += 2 * shape.iter().product::<usize>() as u64;
        builder
            .insert(key.clone(), full.get(&key).unwrap().clone())
            .unwrap();
    }
    let store = Arc::new(builder.build());
    let config = dense.config();
    let model = Registry::builtin()
        .unwrap()
        .build(
            &RawConfig::HfJson {
                config: &config,
                generation: None,
                preprocessor: None,
            },
            &store,
        )
        .unwrap()
        .model;
    let map = Arc::new(model.weights().clone());

    let g = trace(model.as_ref(), &map, 1, CAPACITY);
    let exe = exec
        .load_weights(Arc::clone(&store), Arc::clone(&map), None)
        .unwrap();
    let program = compile_single(&g, target, &exact_options()).expect("the graph compiles");
    let entry = exec.add_entry(exe, &program).unwrap();
    let mut state: Vec<HostTensor> = g
        .state()
        .map(|(input, _)| HostTensor::zeros_of(g.aval(input).dtype, g.aval(input).shape.clone()))
        .collect();
    for step in [TokenStep::new(&[3], 0), TokenStep::new(&[1], 1)] {
        let got = exec
            .step(exe, entry, &step.inputs(), &mut NoSync)
            .unwrap()
            .to_host()
            .unwrap();
        let (want, next) = oracle(&g, &store, &map, &step.slots(), &state);
        state = next;
        assert_close_scaled(
            got.as_f32().unwrap(),
            want.as_f32().unwrap(),
            program.numerics_class().tolerance(),
            &format!("tied head, decode at {}", step.start),
        );
    }
    let weight_bytes = exec
        .stats()
        .memory
        .iter()
        .find(|&&(role, _)| role == poot_runtime_common::BufferRole::Weight)
        .map_or(0, |&(_, snapshot)| snapshot.live_bytes);
    assert_eq!(
        weight_bytes, stored_bytes,
        "the tied head and the embedding are one BF16 buffer: stored bytes, no F32 copy"
    );
    exec.unload(exe).unwrap();
}
