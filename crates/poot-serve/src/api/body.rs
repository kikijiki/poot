//! Reading a request body, which is the client's and untrusted. Every object in it, at every depth,
//! names each key once: a reader that kept one of two values would answer a different request than the
//! one sent, and a proxy in front that kept the other would have checked a different one. The fields of
//! a request are then read by name: `null` is absent, a value of the wrong type is refused naming its
//! field, and a field no reader took is refused as unsupported. What a refusal repeats of the body is
//! cut short.

use serde::de::{DeserializeOwned, Error as _, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::map::Entry;
use serde_json::{Map, Value};

use super::Refused;

/// The most characters of a key or field name a refusal repeats.
pub(crate) const NAME_CHARS: usize = 64;
/// The most characters of a type error's detail, which quotes the value it refuses.
const DETAIL_CHARS: usize = 256;
/// The most unsupported fields a refusal names; it counts the rest.
const NAMED_FIELDS: usize = 8;

/// Fields a client may send on any model route that change no reply: the server serves one model
/// whatever name it is asked for, and `user` is the client's own label.
const LABELS: [&str; 2] = ["model", "user"];

/// `text` cut to its first `limit` characters, marked where it was cut.
pub(crate) fn clipped(text: &str, limit: usize) -> String {
    match text.char_indices().nth(limit) {
        Some((at, _)) => format!("{}...", &text[..at]),
        None => text.to_string(),
    }
}

/// A JSON value whose objects each name a key once.
struct UniqueKeys(Value);

/// An `f32` read from JSON that fits `f32`'s finite range. `serde`'s `f32` deserializer casts an `f64`
/// with `as f32`, which turns `1e39` into `f32::INFINITY` instead of refusing an out-of-range number.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FiniteF32(pub(crate) f32);

impl<'de> Deserialize<'de> for FiniteF32 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = f32::deserialize(deserializer)?;
        if !value.is_finite() {
            return Err(D::Error::custom("must be a finite f32"));
        }
        Ok(Self(value))
    }
}

impl<'de> Deserialize<'de> for UniqueKeys {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(UniqueKeysVisitor).map(Self)
    }
}

struct UniqueKeysVisitor;

impl<'de> Visitor<'de> for UniqueKeysVisitor {
    type Value = Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_string<E>(self, value: String) -> Result<Value, E> {
        Ok(Value::String(value))
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Value, A::Error> {
        let mut array = Vec::new();
        while let Some(UniqueKeys(item)) = items.next_element()? {
            array.push(item);
        }
        Ok(Value::Array(array))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Value, A::Error> {
        let mut object = Map::new();
        while let Some(key) = entries.next_key::<String>()? {
            let UniqueKeys(value) = entries.next_value()?;
            match object.entry(key) {
                Entry::Vacant(vacant) => {
                    vacant.insert(value);
                }
                Entry::Occupied(taken) => {
                    return Err(A::Error::custom(format_args!(
                        "duplicate key `{}`",
                        clipped(taken.key(), NAME_CHARS)
                    )));
                }
            }
        }
        Ok(Value::Object(object))
    }
}

/// The fields of one object of a request body that have not been read yet.
pub(crate) struct Fields {
    /// What this object's field names follow in a refusal: empty for the body itself,
    /// `stream_options.` or `messages[1].` for an object inside it.
    within: String,
    fields: Map<String, Value>,
}

impl Fields {
    /// The fields of the request body `body`: a JSON object, every key of it and of the objects inside
    /// it named once. serde_json bounds how deep it nests.
    pub(crate) fn of_body(body: &str) -> Result<Self, Refused> {
        let UniqueKeys(value) = serde_json::from_str(body).map_err(Refused::invalid)?;
        match value {
            Value::Object(fields) => Ok(Self {
                within: String::new(),
                fields,
            }),
            _ => Err(Refused::invalid("the request body is not a JSON object")),
        }
    }

    /// The fields of `value`, the object at `path` of the body.
    pub(crate) fn of_object(path: &str, value: Value) -> Result<Self, Refused> {
        match value {
            Value::Object(fields) => Ok(Self {
                within: format!("{path}."),
                fields,
            }),
            _ => Err(Refused::invalid(format!("`{path}` is not a JSON object"))),
        }
    }

    /// `field` as a refusal names it.
    fn name(&self, field: &str) -> String {
        format!("{}{field}", self.within)
    }

    /// A refusal of the value of `field`, for the reason `error`.
    pub(crate) fn wrong(&self, field: &str, error: impl std::fmt::Display) -> Refused {
        Refused::invalid(format!(
            "`{}`: {}",
            self.name(field),
            clipped(&error.to_string(), DETAIL_CHARS)
        ))
    }

    /// Take the value of `field`; `None` when the object does not have it or holds `null`.
    pub(crate) fn take(&mut self, field: &str) -> Option<Value> {
        self.fields.remove(field).filter(|value| !value.is_null())
    }

    /// Take `field` as a `T`.
    pub(crate) fn optional<T: DeserializeOwned>(
        &mut self,
        field: &str,
    ) -> Result<Option<T>, Refused> {
        self.take(field)
            .map(|value| T::deserialize(value).map_err(|error| self.wrong(field, error)))
            .transpose()
    }

    /// Take `field` as an `f32` within `f32`'s finite range.
    pub(crate) fn optional_f32(&mut self, field: &str) -> Result<Option<f32>, Refused> {
        Ok(self
            .optional::<FiniteF32>(field)?
            .map(|FiniteF32(value)| value))
    }

    /// Take `field` as a `T` the request must have.
    pub(crate) fn required<T: DeserializeOwned>(&mut self, field: &str) -> Result<T, Refused> {
        self.optional(field)?
            .ok_or_else(|| Refused::invalid(format!("missing field `{}`", self.name(field))))
    }

    /// Take `field` as an object, to be read like the body.
    pub(crate) fn object(&mut self, field: &str) -> Result<Option<Self>, Refused> {
        self.take(field)
            .map(|value| Self::of_object(&self.name(field), value))
            .transpose()
    }

    /// Take a field the server does not act on. `accepted` is the one value that asks for what the
    /// server does anyway; any other asks for something it does not do.
    pub(crate) fn only(&mut self, field: &str, accepted: Value) -> Result<(), Refused> {
        match self.take(field) {
            Some(value) if value != accepted => Err(Refused::invalid(format!(
                "unsupported value of `{}`: the only value supported is `{accepted}`, which is what \
                 the server does",
                self.name(field)
            ))),
            _ => Ok(()),
        }
    }

    /// Take the [`LABELS`], which are strings that change nothing.
    pub(crate) fn labels(&mut self) -> Result<(), Refused> {
        for label in LABELS {
            self.optional::<String>(label)?;
        }
        Ok(())
    }

    /// Refuse what is left: a field nothing read is one the route does not support, and dropping it would
    /// answer a different request than the one sent. A `null` one is absent.
    pub(crate) fn finish(self) -> Result<(), Refused> {
        let mut left = self
            .fields
            .iter()
            .filter(|(_, value)| !value.is_null())
            .map(|(field, _)| field);
        let named: Vec<String> = left
            .by_ref()
            .take(NAMED_FIELDS)
            .map(|field| format!("`{}`", clipped(&self.name(field), NAME_CHARS)))
            .collect();
        if named.is_empty() {
            return Ok(());
        }
        let more = match left.count() {
            0 => String::new(),
            count => format!(" and {count} more"),
        };
        Err(Refused::invalid(format!(
            "unsupported request field(s): {}{more}",
            named.join(", ")
        )))
    }
}

/// A request body of a model route, read by [`parse_request`].
pub(crate) trait RequestBody: Sized {
    /// Read the request from `fields`, taking every field the route supports.
    fn read(fields: &mut Fields) -> Result<Self, Refused>;
}

/// Every model route's body, read one way: see the module's rules. Malformed JSON, a duplicate key, a
/// value of the wrong type, a missing required field and an unsupported field are the client's: all are
/// 400s.
pub(crate) fn parse_request<T: RequestBody>(body: &str) -> Result<T, Refused> {
    let mut fields = Fields::of_body(body)?;
    fields.labels()?;
    let request = T::read(&mut fields)?;
    fields.finish()?;
    Ok(request)
}
