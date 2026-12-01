//! A `tracing` subscriber that keeps every span a piece of code opens, with its fields and parent,
//! for the rows that hold the engine's spans to what it did.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tracing::field::{Field, Visit};
use tracing::span;

/// One span, in the order it was opened.
#[derive(Clone, Debug)]
pub struct RecordedSpan {
    /// The span's name.
    pub name: &'static str,
    /// Every field with a value, formatted: a number as its digits.
    pub fields: BTreeMap<&'static str, String>,
    /// The span it was opened inside, as an index into the recording.
    pub parent: Option<usize>,
}

impl RecordedSpan {
    /// The value of field `name`.
    ///
    /// # Panics
    ///
    /// When the span has no value for it.
    pub fn field(&self, name: &str) -> &str {
        self.fields
            .get(name)
            .unwrap_or_else(|| panic!("{} has no field {name}: {:?}", self.name, self.fields))
    }
}

/// The spans of `spans` opened directly inside span `parent`, as indices.
pub fn children(spans: &[RecordedSpan], parent: usize) -> Vec<usize> {
    (0..spans.len())
        .filter(|&index| spans[index].parent == Some(parent))
        .collect()
}

/// Run `work` with every span it opens on this thread recorded, at every level.
pub fn record_spans<T>(work: impl FnOnce() -> T) -> (T, Vec<RecordedSpan>) {
    let recorder = Recorder::default();
    let result = tracing::subscriber::with_default(recorder.clone(), work);
    let spans = recorder.lock().spans.clone();
    (result, spans)
}

#[derive(Default)]
struct Recording {
    spans: Vec<RecordedSpan>,
    /// The entered spans, innermost last.
    entered: Vec<usize>,
}

#[derive(Clone, Default)]
struct Recorder(Arc<Mutex<Recording>>);

impl Recorder {
    fn lock(&self) -> MutexGuard<'_, Recording> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A span id is its index in the recording plus one: an id is never zero.
fn index_of(id: &span::Id) -> usize {
    usize::try_from(id.into_u64() - 1).expect("a recording fits in memory")
}

struct Fields<'a>(&'a mut BTreeMap<&'static str, String>);

impl Visit for Fields<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name(), format!("{value:?}"));
    }
}

impl tracing::Subscriber for Recorder {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, attributes: &span::Attributes<'_>) -> span::Id {
        let mut recording = self.lock();
        let mut fields = BTreeMap::new();
        attributes.record(&mut Fields(&mut fields));
        let parent = if attributes.is_contextual() {
            recording.entered.last().copied()
        } else {
            attributes.parent().map(index_of)
        };
        recording.spans.push(RecordedSpan {
            name: attributes.metadata().name(),
            fields,
            parent,
        });
        span::Id::from_u64(recording.spans.len() as u64)
    }

    fn record(&self, id: &span::Id, values: &span::Record<'_>) {
        values.record(&mut Fields(&mut self.lock().spans[index_of(id)].fields));
    }

    fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

    fn event(&self, _event: &tracing::Event<'_>) {}

    fn enter(&self, id: &span::Id) {
        self.lock().entered.push(index_of(id));
    }

    fn exit(&self, id: &span::Id) {
        let mut recording = self.lock();
        let index = index_of(id);
        if let Some(at) = recording.entered.iter().rposition(|&held| held == index) {
            recording.entered.remove(at);
        }
    }
}
