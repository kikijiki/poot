//! A `Gather` over an I32 table whose words need all 32 bits: the rows an I32 const table (a hash
//! table of ids) hands out must come back word for word. Each backend's device row compiles
//! [`graph`], binds [`table`] as the `"table"` const and [`tokens`] as the `Slot::Token` input,
//! runs it, and hands the output words to [`check`].
//!
//! Every table word is odd and above 2^24 (or an I32 extreme), so a read through an F32 lane rounds
//! it to a different integer.

use std::collections::HashMap;

use poot_eval::{EvalOptions, Value};
use poot_graph_ir::{Builder, Graph, Slot, Storage, TensorType, ValueId};
use poot_tensor::{DType, HostTensor};

const ROWS: usize = 6;
const WIDTH: usize = 4;
const TOKENS: [i32; 5] = [4, 0, 5, 2, 4];

/// `gather(table[ROWS, WIDTH] : I32, token[N] : I32)`, an I32 `[N, WIDTH]` output.
pub fn graph() -> Graph {
    let b = Builder::for_tests();
    let tokens = b
        .slot(Slot::Token, TensorType::new(vec![TOKENS.len()], DType::I32))
        .unwrap();
    let table = b
        .constant("table", TensorType::new(vec![ROWS, WIDTH], DType::I32))
        .unwrap();
    let rows = b.gather(table, 0, tokens).unwrap();
    b.finish(rows).unwrap()
}

/// The table's words, row-major: odd integers from 2^24 + 1 up, then the I32 extremes at the corners.
pub fn table() -> Vec<i32> {
    let mut words: Vec<i32> = (0..ROWS * WIDTH)
        .map(|i| (1 << 24) + 1 + 2 * i as i32)
        .collect();
    words[0] = i32::MIN;
    words[ROWS * WIDTH - 1] = i32::MAX;
    words
}

/// The step's token ids, the gather's rows (repeats included).
pub fn tokens() -> Vec<i32> {
    TOKENS.to_vec()
}

/// The output shape.
pub fn out_shape() -> Vec<usize> {
    vec![TOKENS.len(), WIDTH]
}

/// `graph`'s inputs bound by what they are: the token slot and the `"table"` const.
pub fn inputs(graph: &Graph) -> HashMap<ValueId, Value> {
    graph
        .inputs()
        .iter()
        .map(|&id| {
            let tensor = match &graph.meta(id).storage {
                Storage::Slot(Slot::Token) => HostTensor::i32(vec![TOKENS.len()], tokens()),
                Storage::Const => HostTensor::i32(vec![ROWS, WIDTH], table()),
                other => panic!("unexpected input v{id}: {other:?}"),
            };
            (id, Value::from(tensor))
        })
        .collect()
}

/// Typed difference reported by [`check`].
#[derive(Debug, thiserror::Error)]
pub enum TableGatherError<'a> {
    /// CPU reference evaluation failed.
    #[error("CPU oracle")]
    OracleEval(#[source] poot_eval::EvalError),
    /// Converting the CPU reference output to a host tensor failed.
    #[error("CPU oracle")]
    OracleHost(#[source] poot_eval::EvalError),
    /// Output length disagreed with the expected table slice.
    #[error("{label} has {got} words, want {want}")]
    LengthMismatch {
        /// Side being checked (`"CPU oracle"` or the backend name).
        label: &'a str,
        /// Observed word count.
        got: usize,
        /// Expected word count.
        want: usize,
    },
    /// First differing `i32` word.
    #[error("{label} word {index}: {got} vs table {want}")]
    WordMismatch {
        /// Side being checked (`"CPU oracle"` or the backend name).
        label: &'a str,
        /// Element index of the mismatch.
        index: usize,
        /// Observed word.
        got: i32,
        /// Expected table word.
        want: i32,
    },
}

/// Compare `got` (a `backend` run of [`graph`]) with the rows of the table the tokens name, and the CPU
/// oracle with the same; the first differing word is the error.
pub fn check<'a>(backend: &'a str, got: &[i32]) -> Result<(), TableGatherError<'a>> {
    let table = table();
    let truth: Vec<i32> = TOKENS
        .iter()
        .flat_map(|&t| {
            table[t as usize * WIDTH..(t as usize + 1) * WIDTH]
                .iter()
                .copied()
        })
        .collect();
    let g = graph();
    let inputs = inputs(&g);
    let oracle = poot_eval::eval(&g, &inputs, EvalOptions::default())
        .map_err(TableGatherError::OracleEval)?
        .output
        .into_host()
        .map_err(TableGatherError::OracleHost)?;
    let first_difference = |label: &'a str, words: &[i32]| -> Result<(), TableGatherError<'a>> {
        if words.len() != truth.len() {
            return Err(TableGatherError::LengthMismatch {
                label,
                got: words.len(),
                want: truth.len(),
            });
        }
        match words
            .iter()
            .zip(&truth)
            .enumerate()
            .find(|(_, (g, t))| g != t)
        {
            Some((index, (&got, &want))) => Err(TableGatherError::WordMismatch {
                label,
                index,
                got,
                want,
            }),
            None => Ok(()),
        }
    };
    first_difference("CPU oracle", oracle.as_i32().expect("an I32 gather output"))?;
    first_difference(backend, got)
}
