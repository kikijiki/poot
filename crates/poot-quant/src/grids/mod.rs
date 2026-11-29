//! ggml's lattice grids for `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS` and `IQ3_S`, as ggml writes them.
//!
//! Source: `ggml/src/ggml-common.h` of llama.cpp (`GGML_TABLE_BEGIN(uint64_t, iq2xxs_grid, 256)`,
//! `iq2xs_grid` (512), `iq2s_grid` (1024), `GGML_TABLE_BEGIN(uint32_t, iq3xxs_grid, 256)` and `iq3s_grid`
//! (512)), the tables `dequantize_row_iq2_xxs`, `dequantize_row_iq2_xs`, `dequantize_row_iq2_s`,
//! `dequantize_row_iq3_xxs` and `dequantize_row_iq3_s` in `ggml/src/ggml-quants.c` index. An entry is a
//! little-endian run of magnitude bytes: byte `j` of `iq2xs_grid[g]` is lane `j` of grid point `g`. `gguf-py`
//! (`gguf/quants.py`, the `grid_hex` of each class, the same points with each byte packed in 2 or 3 bits)
//! carries the identical tables; the generator compared every entry of all five against it, and
//! `blocks::tests` pins each table's digest to gguf-py's.

mod iq1;
mod iq2;
mod iq3;

pub(crate) use iq1::IQ1S_GRID;
pub(crate) use iq2::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID};
pub(crate) use iq3::{IQ3S_GRID, IQ3XXS_GRID};
