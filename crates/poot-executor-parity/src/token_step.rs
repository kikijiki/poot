//! The token and position rows of one decode or prefill step, as a device binds them and as an oracle reads them.

use poot_executor::StepInputs;
use poot_graph_ir::{Slot, SlotKey};
use poot_tensor::{DType, HostTensor, HostView};

/// One step of `tokens` new tokens from absolute position `start`.
#[derive(Clone, Debug)]
pub struct TokenStep {
    /// The new token ids.
    pub ids: Vec<i32>,
    /// The absolute position of the first new token.
    pub start: usize,
    shape: [usize; 2],
    ids_bytes: Vec<u8>,
    pos_bytes: Vec<u8>,
}

impl TokenStep {
    /// A single-row step of `ids` from absolute position `start`, with its token and position inputs
    /// encoded once.
    pub fn new(ids: &[i32], start: usize) -> Self {
        let pos: Vec<i32> = (start..start + ids.len()).map(|p| p as i32).collect();
        Self {
            ids: ids.to_vec(),
            start,
            shape: [1, ids.len()],
            ids_bytes: ids.iter().flat_map(|v| v.to_le_bytes()).collect(),
            pos_bytes: pos.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    /// The step's bound token and position inputs.
    pub fn inputs(&self) -> StepInputs<'_> {
        let n = self.ids.len();
        let mut inputs = StepInputs::new();
        for (slot, bytes) in [(Slot::Token, &self.ids_bytes), (Slot::Pos, &self.pos_bytes)] {
            inputs.push(
                SlotKey::new(slot, None),
                &self.shape,
                HostView::new(DType::I32, n, bytes).unwrap(),
            );
        }
        inputs
    }

    /// The step's slots as host tensors, for an oracle.
    pub fn slots(&self) -> Vec<(SlotKey, HostTensor)> {
        let pos = (self.start..self.start + self.ids.len())
            .map(|p| p as i32)
            .collect();
        vec![
            (
                SlotKey::new(Slot::Token, None),
                HostTensor::i32(self.shape.to_vec(), self.ids.clone()),
            ),
            (
                SlotKey::new(Slot::Pos, None),
                HostTensor::i32(self.shape.to_vec(), pos),
            ),
        ]
    }
}

/// Token-by-token decode of `ids` from position 0.
pub fn decode_steps(ids: &[i32]) -> Vec<TokenStep> {
    ids.iter()
        .enumerate()
        .map(|(pos, &id)| TokenStep::new(&[id], pos))
        .collect()
}

/// `prompt` prefilled in chunks of `chunk` tokens, then `decode` decoded one at a time.
pub fn chunked_steps(prompt: &[i32], chunk: usize, decode: &[i32]) -> Vec<TokenStep> {
    let mut steps: Vec<TokenStep> = prompt
        .chunks(chunk)
        .scan(0, |start, ids| {
            let step = TokenStep::new(ids, *start);
            *start += ids.len();
            Some(step)
        })
        .collect();
    steps.extend(
        decode
            .iter()
            .enumerate()
            .map(|(i, &id)| TokenStep::new(&[id], prompt.len() + i)),
    );
    steps
}
