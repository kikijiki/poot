//! The executable's resident pool tables and maps, and an entry's host syncs over them.

use crate::binder::StoredAs;
use crate::device::{Device, WeightUpload};
use crate::engine::alloc::{allocate, allocate_native, element_count};
use crate::engine::load::{EntryBuild, EntryLoader, EntryPart};
use crate::engine::program::{
    EntryHosted, EntrySync, ResidentBuf, ResidentKey, ResidentKind, SyncKind,
};
use crate::engine::residency::encode_error;
use crate::error::{DeviceLoadError, ExecError, PlanInvalid};
use crate::{SiteIdentity, TableIdentity};
use poot_graph_ir::{SlotKey, TensorType, ValueId};
use poot_graph_plan::PoolSite;
use poot_graph_plan::staged::SyncAction;
use poot_runtime_common::BufferRole;
use poot_target::BufferStorage;
use poot_tensor::DType;

impl<D: Device> EntryLoader<'_, D> {
    /// The executable's resident buffer for each table and map the program's sync points name, found
    /// by canonical identity or allocated (zeroed) on first use, recorded in `build.pooled` by the
    /// slot key a stage declares them under. A table or map no stage reads is refused: its lane is a
    /// stage's planning decision.
    pub(super) fn load_pools(
        &mut self,
        part: &EntryPart<'_>,
        build: &mut EntryBuild<D>,
    ) -> Result<(), ExecError> {
        let declared = |key: &SlotKey| {
            part.stages.iter().find_map(|&(_, stage)| {
                let g = stage.graph();
                g.inputs()
                    .iter()
                    .copied()
                    .find(|&id| g.meta(id).slot_key() == Some(key))
                    .map(|id| (id, stage.storage().storage(id).buffer_storage()))
            })
        };
        for point in part.sync_points {
            let SyncAction::RefillExperts(site) = &point.action else {
                continue;
            };
            let (_, map_storage) =
                declared(&site.map).ok_or_else(|| DeviceLoadError::PoolUndeclared {
                    key: site.map.clone(),
                })?;
            let mut tables = Vec::with_capacity(site.weights.len());
            for weight in &site.weights {
                let (value, storage) =
                    declared(&weight.slot).ok_or_else(|| DeviceLoadError::PoolUndeclared {
                        key: weight.slot.clone(),
                    })?;
                let index = self.pool_table(value, weight, site.experts, storage)?;
                build.pooled.insert(weight.slot.clone(), index);
                tables.push(index);
            }
            let identity = self.site_identity(&tables);
            let index = self.pool_map(identity, site, map_storage)?;
            build.pooled.insert(site.map.clone(), index);
        }
        Ok(())
    }

    /// The canonical identity of the site whose tables sit at `tables` in [`Loaded::resident`](crate::engine::program::Loaded::resident).
    fn site_identity(&self, tables: &[usize]) -> SiteIdentity {
        let identities = tables
            .iter()
            .map(|&index| match &self.loaded.resident[index].key {
                ResidentKey::Table(identity) => identity.clone(),
                ResidentKey::Map(_) => unreachable!("a site's tables are tables"),
            })
            .collect();
        SiteIdentity::new(identities)
    }

    /// The resident `[P, ..]` buffer of pooled table `weight`, whose full `[E, ..]` stored bytes the
    /// binder resolves by the const's name. Zeroed; a host sync fills rows.
    fn pool_table(
        &mut self,
        value: ValueId,
        weight: &poot_graph_plan::PooledWeight,
        experts: usize,
        storage: BufferStorage,
    ) -> Result<usize, ExecError> {
        let pool_rows = weight.pool.shape[0];
        let full = TensorType::new(
            std::iter::once(experts)
                .chain(weight.pool.shape[1..].iter().copied())
                .collect::<Vec<usize>>(),
            weight.pool.dtype,
        );
        let bytes = self
            .loaded
            .binder
            .const_bytes(value, &weight.name, &full, None)?;
        let identity = TableIdentity {
            runs: bytes
                .spans
                .iter()
                .map(|span| (span.generation, span.role, span.bytes.clone()))
                .collect(),
            storage,
            pool_rows,
        };
        let key = ResidentKey::Table(identity);
        if let Some(index) = self
            .loaded
            .resident
            .iter()
            .position(|resident| resident.key == key)
        {
            return Ok(index);
        }
        let name = weight.name.clone();
        let packed = matches!(bytes.stored, StoredAs::PackedStackSource { .. });
        if let StoredAs::Dense(dtype) = bytes.stored {
            if dtype != weight.pool.dtype {
                return Err(DeviceLoadError::WeightDtype {
                    name,
                    stored: dtype,
                    declared: weight.pool.dtype,
                }
                .into());
            }
            match crate::lanes::encoding_of(dtype, storage) {
                None => {
                    return Err(DeviceLoadError::WeightFormat {
                        name,
                        stored: format!("{dtype:?}"),
                        planned: storage,
                    }
                    .into());
                }
                Some(crate::lanes::Encoding::PackedWordsFiniteF16) => {
                    return Err(DeviceLoadError::from(PlanInvalid::PooledPackedF16 { name }).into());
                }
                Some(_) => {}
            }
        }
        let (buffer, row_bytes, elems, allocated) = if packed {
            let StoredAs::PackedStackSource { slab_bytes } = bytes.stored else {
                unreachable!("packed is a packed stack source")
            };
            // The same word layout a whole stack uploads in: `u32` words plus the guard word.
            let words = (pool_rows * slab_bytes).div_ceil(4) + 1;
            let buffer = allocate_native(
                self.device,
                &weight.name,
                BufferRole::Weight,
                BufferStorage::i32(),
                words,
            )?;
            (buffer, slab_bytes, words, words * 4)
        } else {
            let total = element_count(storage, &full.shape)?;
            if total % experts != 0 {
                return Err(DeviceLoadError::PoolRowAlignment {
                    name,
                    experts,
                    planned: storage,
                }
                .into());
            }
            let width = storage.element().byte_width();
            let (buffer, allocated, elems) = allocate(
                self.device,
                &weight.name,
                BufferRole::Weight,
                storage,
                &weight.pool.shape,
            )?;
            (buffer, total / experts * width, elems, allocated)
        };
        let writer = match self.device.weight_upload() {
            WeightUpload::Bytes => {
                let writer = self
                    .loaded
                    .binder
                    // A refill re-reads these bytes every time the pool pages an expert in: the page cache is
                    // what keeps those reads off the disk, so it is not dropped here.
                    .writer(&bytes, &full.shape, storage, false, false)
                    .map_err(|error| encode_error(error, &bytes, &weight.name, storage))?;
                Some(writer)
            }
            WeightUpload::SizeOnly => None,
        };
        self.loaded.resident.push(ResidentBuf {
            key,
            kind: ResidentKind::Table {
                name: weight.name.clone(),
                experts,
                pool_rows,
                row_bytes,
                writer,
            },
            buffer,
            elems,
            bytes: allocated,
        });
        Ok(self.loaded.resident.len() - 1)
    }

    /// The resident `[E]` map of `site`, found by the identity of its tables or allocated zeroed.
    fn pool_map(
        &mut self,
        identity: SiteIdentity,
        site: &PoolSite,
        storage: BufferStorage,
    ) -> Result<usize, ExecError> {
        let key = ResidentKey::Map(identity);
        if let Some(index) = self
            .loaded
            .resident
            .iter()
            .position(|resident| resident.key == key)
        {
            return Ok(index);
        }
        let (buffer, bytes, elems) = allocate(
            self.device,
            &format!("expert map {}", site.map),
            BufferRole::Weight,
            storage,
            &[site.experts],
        )?;
        self.loaded.resident.push(ResidentBuf {
            key,
            kind: ResidentKind::Map {
                key: site.map.clone(),
                experts: site.experts,
                storage,
            },
            buffer,
            elems,
            bytes,
        });
        Ok(self.loaded.resident.len() - 1)
    }
}

/// The hosted gather sites of the part's stages, resolved to the buffers the loaded stages declared. A
/// site none of the part's stages read is another device's.
pub(super) fn entry_hosted<D: Device>(
    part: &EntryPart<'_>,
    build: &EntryBuild<D>,
) -> Result<Vec<EntryHosted>, ExecError> {
    let mut hosted = Vec::with_capacity(part.hosted.len());
    for site in part.hosted {
        let slots: Vec<usize> = site
            .rows
            .iter()
            .filter_map(|rows| {
                build
                    .hosted_slots
                    .iter()
                    .position(|slot| slot.key == rows.slot)
            })
            .collect();
        if slots.is_empty() {
            continue;
        }
        if slots.len() != site.rows.len() {
            return Err(DeviceLoadError::UnknownHandle.into());
        }
        hosted.push(EntryHosted {
            index: site.index.clone(),
            ids: site.ids,
            slots,
            table: site.rows[0].source.clone(),
            table_bytes: site.table_bytes,
        });
    }
    Ok(hosted)
}

impl<D: Device> EntryLoader<'_, D> {
    /// The entry's host syncs: each point's reads (the producing stage's exported buffers) and the
    /// resident buffers of its site. A read must be a plain F32 value a host can take as `f32`s.
    pub(super) fn entry_syncs(
        &self,
        part: &EntryPart<'_>,
        build: &EntryBuild<D>,
        hosted: &[EntryHosted],
    ) -> Result<Vec<EntrySync>, ExecError> {
        let mut syncs = Vec::with_capacity(part.sync_points.len());
        for point in part.sync_points {
            let after = point.after.0 as usize;
            let mut reads = Vec::with_capacity(point.reads.len());
            for &id in &point.reads {
                let &(loc, elems) =
                    build
                        .exported
                        .get(&id)
                        .ok_or(DeviceLoadError::BoundaryUnresolved {
                            id,
                            stage: point.after,
                        })?;
                let stage = part
                    .stages
                    .iter()
                    .find(|(stage, _)| *stage == point.after)
                    .map(|&(_, program)| program)
                    .ok_or(DeviceLoadError::UnknownHandle)?;
                let exported = stage.exports().find(|export| export.id == id).ok_or(
                    DeviceLoadError::BoundaryUnresolved {
                        id,
                        stage: point.after,
                    },
                )?;
                let lane = stage.storage().storage(exported.value).buffer_storage();
                if lane != BufferStorage::i32()
                    || stage.graph().aval(exported.value).dtype != DType::I32
                {
                    return Err(DeviceLoadError::SyncReadLane {
                        point: point.id,
                        id,
                    }
                    .into());
                }
                reads.push((id, loc, elems));
            }
            let kind = match &point.action {
                SyncAction::RefillExperts(site) => {
                    let tables: Vec<usize> = site
                        .weights
                        .iter()
                        .map(|weight| build.pooled[&weight.slot])
                        .collect();
                    let map = build.pooled[&site.map];
                    let identity = self.site_identity(&tables);
                    let row_bytes = tables
                        .iter()
                        .map(|&index| match &self.loaded.resident[index].kind {
                            ResidentKind::Table { row_bytes, .. } => *row_bytes,
                            ResidentKind::Map { .. } => unreachable!("a site's tables are tables"),
                        })
                        .collect();
                    SyncKind::Experts {
                        identity,
                        row_bytes,
                        tables,
                        map,
                    }
                }
                SyncAction::GatherRows(gather) => SyncKind::Gather {
                    site: hosted
                        .iter()
                        .position(|site| site.index == gather.index)
                        .ok_or(DeviceLoadError::UnknownHandle)?,
                },
            };
            syncs.push(EntrySync {
                after,
                point: point.clone(),
                reads,
                kind,
            });
        }
        Ok(syncs)
    }
}
