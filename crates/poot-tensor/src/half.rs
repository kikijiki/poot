//! The half-width payload: the 16-bit words of an `F16` or `BF16` tensor, row-major or a strided view of
//! words shared with the tensor it was transposed from.

use std::sync::{Arc, OnceLock};

/// The words of a half-width [`HostTensor`](crate::HostTensor), read by row-major logical index.
///
/// A transposed tensor (`HostTensor::transposed_half`, the CPU oracle's `Transpose`) is a strided view: it shares the source's words and permutes the strides, so a
/// transpose of a large weight copies nothing and a read by index ([`Self::word`]) never does. A consumer
/// that needs the words contiguous ([`Self::row_major`]) gets a row-major copy, made once per view.
#[derive(Clone, Debug)]
pub struct HalfWords {
    /// The stored words: the logical elements themselves, or a permutation of them under `strided`.
    words: Arc<[u16]>,
    strided: Option<Arc<Strided>>,
}

#[derive(Debug)]
struct Strided {
    /// The logical shape the strides are over.
    shape: Vec<usize>,
    /// The stored-word stride of each logical axis.
    strides: Vec<usize>,
    row_major: OnceLock<Arc<[u16]>>,
}

/// The strides of a row-major `shape` whose element count a payload already holds.
#[cfg(any(test, feature = "test-support"))]
fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for axis in (1..shape.len()).rev() {
        strides[axis - 1] = strides[axis] * shape[axis];
    }
    strides
}

impl HalfWords {
    /// The element count.
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Whether the payload holds no element.
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// The word of row-major logical element `index`.
    ///
    /// # Panics
    /// `index` is not below [`Self::len`].
    pub fn word(&self, index: usize) -> u16 {
        let Some(strided) = &self.strided else {
            return self.words[index];
        };
        assert!(index < self.len(), "element {index} of {}", self.len());
        let mut rest = index;
        let mut stored = 0;
        for (&extent, &stride) in strided.shape.iter().zip(&strided.strides).rev() {
            stored += (rest % extent) * stride;
            rest /= extent;
        }
        self.words[stored]
    }

    /// The words in row-major logical order, one per element, without copying a row-major payload.
    pub fn iter(&self) -> impl Iterator<Item = u16> + '_ {
        (0..self.len()).map(|index| self.word(index))
    }

    /// The words contiguous in row-major logical order: the payload itself, or a strided view's copy,
    /// made on the first call and shared by every clone of the view.
    pub fn row_major(&self) -> &[u16] {
        match &self.strided {
            None => &self.words,
            Some(strided) => strided.row_major.get_or_init(|| self.iter().collect()),
        }
    }

    /// The logical shape of a strided view.
    pub(crate) fn view_shape(&self) -> Option<&[usize]> {
        self.strided
            .as_ref()
            .map(|strided| strided.shape.as_slice())
    }

    /// The row-major payload of the same elements.
    pub(crate) fn flattened(&self) -> Self {
        match &self.strided {
            None => self.clone(),
            Some(_) => Self::from(Arc::<[u16]>::from(self.row_major())),
        }
    }

    /// The view of these words, held at `shape`, with its axes permuted by `perm`: no word is copied. A
    /// permutation that leaves the elements in row-major order (it only moves axes of extent 1) is a
    /// row-major payload again.
    ///
    /// # Panics
    /// `perm` is not a permutation of `shape`'s axes.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn permuted(&self, shape: &[usize], perm: &[usize]) -> Self {
        let mut seen = vec![false; shape.len()];
        assert_eq!(
            perm.len(),
            shape.len(),
            "{perm:?} does not permute {shape:?}"
        );
        for &axis in perm {
            assert!(
                !std::mem::replace(&mut seen[axis], true),
                "{perm:?} repeats an axis"
            );
        }
        let held = match &self.strided {
            None => row_major_strides(shape),
            Some(strided) => strided.strides.clone(),
        };
        let shape: Vec<usize> = perm.iter().map(|&axis| shape[axis]).collect();
        let strides: Vec<usize> = perm.iter().map(|&axis| held[axis]).collect();
        let in_order = shape
            .iter()
            .zip(&strides)
            .zip(row_major_strides(&shape))
            .all(|((&extent, &stride), canonical)| extent == 1 || stride == canonical);
        Self {
            words: Arc::clone(&self.words),
            strided: (!in_order).then(|| {
                Arc::new(Strided {
                    shape,
                    strides,
                    row_major: OnceLock::new(),
                })
            }),
        }
    }
}

impl From<Arc<[u16]>> for HalfWords {
    fn from(words: Arc<[u16]>) -> Self {
        Self {
            words,
            strided: None,
        }
    }
}

impl From<Vec<u16>> for HalfWords {
    fn from(words: Vec<u16>) -> Self {
        Self::from(Arc::<[u16]>::from(words))
    }
}

/// Equal when the logical elements are, however each side lays them out.
impl PartialEq for HalfWords {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, HostData, HostTensor};

    /// Whether the payload is a strided view of words in another order.
    fn is_strided(words: &HalfWords) -> bool {
        words.strided.is_some()
    }

    /// Whether two payloads share one stored allocation.
    fn share_words(a: &HalfWords, b: &HalfWords) -> bool {
        Arc::ptr_eq(&a.words, &b.words)
    }

    /// `[2, 3, 4]` with every element its own row-major index.
    fn ramp() -> HostTensor {
        HostTensor::bf16(vec![2, 3, 4], (0..24).collect())
    }

    fn half(tensor: &HostTensor) -> &HalfWords {
        let HostData::Half(words) = tensor.data() else {
            panic!("a half-width tensor")
        };
        words
    }

    /// A transposed tensor is a view over the source's words that reads, widens and flattens in its own
    /// order, and composes with another transpose. Mutation: in `word` read `self.words[index]` for a
    /// strided payload too; every row goes red.
    #[test]
    fn a_transpose_is_a_view_read_in_its_own_order() {
        let source = ramp();
        let turned = source.transposed_half(&[2, 0, 1]).unwrap();
        assert_eq!(turned.shape(), [4, 2, 3]);
        assert!(is_strided(half(&turned)));
        assert!(share_words(half(&turned), half(&source)), "no copy");
        // Element [i, j, k] of the view is element [j, k, i] of the source.
        let want: Vec<u16> = (0..4)
            .flat_map(|i| (0..2).flat_map(move |j| (0..3).map(move |k| j * 12 + k * 4 + i)))
            .collect();
        assert_eq!(half(&turned).iter().collect::<Vec<_>>(), want);
        assert_eq!(turned.as_half().unwrap(), want);
        let bytes: Vec<u8> = want.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(turned.view().bytes(), bytes);
        assert_eq!(turned.to_f32().unwrap()[1], crate::float::bf16_to_f32(4));
        let back = turned.transposed_half(&[1, 2, 0]).unwrap();
        assert_eq!(back, source);
        assert!(!is_strided(half(&back)), "row-major order needs no view");
    }

    /// A view carried to another shape is flattened first: its strides are over its own axes.
    #[test]
    fn a_view_under_a_new_shape_is_row_major() {
        let turned = ramp().transposed_half(&[1, 0, 2]).unwrap();
        let flat = HostTensor::new(DType::BF16, vec![24], turned.data().clone()).unwrap();
        assert!(!is_strided(half(&flat)));
        assert_eq!(flat.as_half().unwrap(), turned.as_half().unwrap());
        let unit = HostTensor::bf16(vec![1, 3], vec![7, 8, 9])
            .transposed_half(&[1, 0])
            .unwrap();
        assert!(!is_strided(half(&unit)), "only an axis of extent 1 moved");
    }
}
