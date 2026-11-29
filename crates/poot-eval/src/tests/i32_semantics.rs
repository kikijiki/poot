//! Card 554d: one I32 pointwise semantics through the one walk (R480-014).
//!
//! SC-004 drives a literal-word table through the one `eval`, its I32 inputs bound as `HostTensor::i32`
//! (the one I32 carrier). The expectations are hand-written literals: a mutation of the shared
//! `ops::elementwise` word function turns them red. The second test is the reproduction: an I32 `Add`
//! published as the graph output (card 383's deleted gather-address pattern admission no longer applies
//! to anything).

use std::collections::HashMap;

use poot_graph_ir::{Builder, ElementwiseBinOp, Traced, ValueId};

use crate::{EvalOptions, Value, eval};
use poot_graph_ir::test_support::graph_fixtures;
use poot_tensor::HostTensor;

/// The words the graph `build(inputs)` over one `[n]` I32 constant per entry of `inputs` evaluates to.
fn evaluated_words(inputs: &[&[i32]], build: impl Fn(&Builder, &[Traced]) -> Traced) -> Vec<i32> {
    let builder = Builder::for_tests();
    let constants: Vec<Traced> = inputs
        .iter()
        .enumerate()
        .map(|(position, words)| {
            graph_fixtures::i32_constant(&builder, &format!("operand{position}"), vec![words.len()])
                .unwrap()
        })
        .collect();
    let out = build(&builder, &constants);
    let graph = builder.finish(out).unwrap();
    let bound: HashMap<ValueId, Value> = constants
        .iter()
        .zip(inputs)
        .map(|(constant, words)| {
            (
                constant.id(),
                Value::from(HostTensor::i32(vec![words.len()], words.to_vec())),
            )
        })
        .collect();
    let out = eval(&graph, &bound, EvalOptions::default())
        .expect("the one walk evaluates the I32 table")
        .output;
    out.into_host()
        .expect("an I32 result publishes as a dense value")
        .as_i32()
        .expect("an I32 result carries authoritative words")
        .to_vec()
}

fn assert_words(row: &str, words: Vec<i32>, expected: &[i32]) {
    assert_eq!(words, expected, "{row}");
}

#[test]
fn i32_literal_word_table_is_one_semantics() {
    let binary =
        |op: ElementwiseBinOp| move |b: &Builder, x: &[Traced]| b.binary(op, x[0], x[1]).unwrap();

    // Modulo-2^32: i32::MAX + 1 wraps to i32::MIN; -1 + 1 is 0.
    assert_words(
        "Add wraps",
        evaluated_words(&[&[i32::MAX, -1], &[1, 1]], binary(ElementwiseBinOp::Add)),
        &[i32::MIN, 0],
    );
    // i32::MAX * 2 = 2^32 - 2 wraps to -2; 2^16 * 2^16 = 2^32 wraps to 0 (saturating would give
    // i32::MAX for both).
    assert_words(
        "Mul wraps",
        evaluated_words(
            &[&[i32::MAX, 65_536], &[2, 65_536]],
            binary(ElementwiseBinOp::Mul),
        ),
        &[-2, 0],
    );
    // i32::MIN - 1 wraps to i32::MAX; 0 - i32::MIN wraps back to i32::MIN.
    assert_words(
        "Sub wraps",
        evaluated_words(
            &[&[i32::MIN, 0], &[1, i32::MIN]],
            binary(ElementwiseBinOp::Sub),
        ),
        &[i32::MAX, i32::MIN],
    );
    // Unsigned order: -1 is u32::MAX, so GeU(-1, 1) == 1 and GeU(1, -1) == 0.
    assert_words(
        "GeU is unsigned",
        evaluated_words(&[&[-1, 1], &[1, -1]], binary(ElementwiseBinOp::GeU)),
        &[1, 0],
    );
    // Signed order: Ge(-1, 1) == 0 and Ge(1, -1) == 1.
    assert_words(
        "Ge is signed",
        evaluated_words(&[&[-1, 1], &[1, -1]], binary(ElementwiseBinOp::Ge)),
        &[0, 1],
    );
    // Select by the condition word: any nonzero word picks if_true, zero picks if_false. A condition of 2
    // or -1 is not a 0/1 flag and still selects if_true; the branch words pass through untouched even where
    // `if_true - if_false` would wrap.
    assert_words(
        "Select by word",
        evaluated_words(
            &[
                &[1, 0, 2, -1],
                &[10, 10, 10, i32::MAX],
                &[20, 20, 20, i32::MIN],
            ],
            |b: &Builder, x: &[Traced]| b.select(x[0], x[1], x[2]).unwrap(),
        ),
        &[10, 20, 10, i32::MAX],
    );
}

/// the exact lane no longer admits I32 `Add`/`Mul`/`Reshape` only as a gather address. An
/// `Add` whose result is the graph output (card 383 refused it as `NonIndexArithmetic::Observable`)
/// evaluates to the wrapped words.
#[test]
fn exact_i32_add_published_as_the_output_evaluates_to_wrapped_words() {
    let builder = Builder::for_tests();
    let left = graph_fixtures::i32_constant(&builder, "left", vec![2]).unwrap();
    let right = graph_fixtures::i32_constant(&builder, "right", vec![2]).unwrap();
    let sum = builder.binary(ElementwiseBinOp::Add, left, right).unwrap();
    let graph = builder.finish(sum).unwrap();
    let view = |words: [i32; 2]| Value::Host(HostTensor::i32(vec![2], words.to_vec()));
    let inputs = HashMap::from([
        (left.id(), view([i32::MAX, -5])),
        (right.id(), view([1, 2])),
    ]);
    let out = eval(&graph, &inputs, EvalOptions::default())
        .expect("an observable I32 Add is ordinary I32 arithmetic through the one walk")
        .output;
    let host = out
        .into_host()
        .expect("an I32 result publishes as a dense value");
    let words = host
        .as_i32()
        .expect("an I32 result carries authoritative words");
    assert_eq!(words, [i32::MIN, -3]);
}
