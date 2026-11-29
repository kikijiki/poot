//! Host syncs: what a drained step shows the host, and the writes that answer it.

use crate::device::Device;
use crate::engine::device_error;
use crate::engine::executables::Executables;
use crate::engine::execution::{Execution, host_write};
use crate::engine::program::{Held, ResidentBuf, ResidentKind, SyncKind, gather_hosted, resolve};
use crate::error::{BindError, DeviceLoadError, ExecError, PlanInvalid};
use crate::{EntryId, ExecutableId, HostSync, RowFill, SyncReads, SyncWrites};
use poot_tensor::DType;

impl<D: Device> Execution<D> {
    /// One host sync: drain the device, read the point's values, call the host once and apply its
    /// writes (validated whole before the first byte moves).
    pub(super) fn run_sync(
        &mut self,
        executables: &Executables<D>,
        exe: ExecutableId,
        entry: EntryId,
        index: usize,
        host: &mut dyn HostSync,
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        self.counters.waits += 1;
        let drained = std::time::Instant::now();
        let synchronized = self.device.synchronize();
        self.counters.sync.wait_ns += drained.elapsed().as_nanos() as u64;
        if let Err(err) = synchronized {
            if let Some((kernel, code)) = self.device.classify_fault(&err) {
                return Err(ExecError::Fault { kernel, code });
            }
            return Err(device_error(label)(err));
        }
        let values = {
            let Self {
                device, counters, ..
            } = self;
            let loaded = executables.get(exe)?;
            let e = loaded.entries.get(entry)?;
            let sync = &e.syncs[index];
            let held = Held::of(loaded);
            let mut values = Vec::with_capacity(sync.reads.len());
            for &(id, loc, elems) in &sync.reads {
                let mut bytes = vec![0u8; elems * 4];
                device
                    .read(resolve::<D>(loc, &e.locals, &e.arena, &held), &mut bytes)
                    .map_err(device_error(label))?;
                counters.sync.read_bytes += bytes.len() as u64;
                let words = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect();
                values.push((id, words));
            }
            counters.sync.syncs += 1;
            values
        };
        let sync = &executables.entry(exe, entry)?.syncs[index];
        match &sync.kind {
            SyncKind::Experts {
                identity,
                row_bytes,
                ..
            } => {
                let point = sync.point.clone();
                let reads = SyncReads {
                    site: identity.clone(),
                    row_bytes: row_bytes.clone(),
                    values,
                };
                let writes = host.sync(&point, &reads)?;
                self.apply_sync_writes(executables, exe, entry, index, &writes)
            }
            &SyncKind::Gather { site } => {
                let [(_, ids)] = values.as_slice() else {
                    unreachable!("a gather sync reads its ids alone")
                };
                self.write_hosted_rows(executables, exe, entry, site, ids)
            }
        }
    }

    /// Copy the stored rows `ids` name into the slots of hosted site `site` of `entry`: every row is read and
    /// checked before the first byte is written, so a step that names a row the table lacks writes nothing.
    fn write_hosted_rows(
        &mut self,
        executables: &Executables<D>,
        exe: ExecutableId,
        entry: EntryId,
        site: usize,
        ids: &[i32],
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        let started = std::time::Instant::now();
        let Self {
            device, counters, ..
        } = self;
        let loaded = executables.get(exe)?;
        let e = loaded.entries.get(entry)?;
        let writes = gather_hosted(&loaded.binder, e, &e.hosted[site], ids)?;
        for (buffer, bytes) in &writes {
            host_write(
                device,
                &mut counters.host_write_bytes,
                buffer.of(&e.locals),
                bytes,
            )
            .map_err(device_error(label))?;
            counters.hosted.bytes += bytes.len() as u64;
        }
        counters.hosted.rows += ids.len() as u64;
        counters.hosted.sync_ns += started.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Land a sync's writes: every range is checked against the site's tables first, then the
    /// requested experts' stored bytes are written to their rows in the table's planned lane, then
    /// the map.
    fn apply_sync_writes(
        &mut self,
        executables: &Executables<D>,
        exe: ExecutableId,
        entry: EntryId,
        index: usize,
        writes: &SyncWrites,
    ) -> Result<(), ExecError> {
        let label = self.device.backend_name();
        let Self {
            device,
            #[cfg(any(test, feature = "test-support"))]
            counters,
            ..
        } = self;
        let loaded = executables.get(exe)?;
        let sync = &loaded.entries.get(entry)?.syncs[index];
        let SyncKind::Experts { tables, map, .. } = &sync.kind else {
            unreachable!("only an expert refill applies host writes")
        };
        let table_of = |fill: &RowFill| -> Result<&ResidentBuf<D>, ExecError> {
            let resident = tables
                .get(fill.table)
                .map(|&table| &loaded.resident[table])
                .ok_or_else(|| BindError::ExpertRange {
                    table: format!("#{}", fill.table),
                    expert: fill.table,
                    experts: tables.len(),
                })?;
            Ok(resident)
        };
        for fill in &writes.rows {
            let resident = table_of(fill)?;
            let ResidentKind::Table {
                name,
                experts,
                pool_rows,
                ..
            } = &resident.kind
            else {
                unreachable!("a site's tables are tables")
            };
            let end = fill.first_row + fill.experts.len();
            if end > *pool_rows {
                return Err(BindError::RowRange {
                    table: name.clone(),
                    first_row: fill.first_row,
                    end,
                    pool_rows: *pool_rows,
                }
                .into());
            }
            if let Some(&expert) = fill.experts.iter().find(|&&expert| expert >= *experts) {
                return Err(BindError::ExpertRange {
                    table: name.clone(),
                    expert,
                    experts: *experts,
                }
                .into());
            }
        }
        let map = &loaded.resident[*map];
        let ResidentKind::Map {
            key,
            experts,
            storage,
        } = &map.kind
        else {
            unreachable!("a site's map is a map")
        };
        if let Some(values) = &writes.map
            && values.len() != *experts
        {
            return Err(BindError::MapLength {
                key: key.clone(),
                got: values.len(),
                experts: *experts,
            }
            .into());
        }
        // ADR-0103 amendment: no page of a changed file is read for a refill, and the rows written are the
        // validated bytes only if the file did not change while they were read (checked after the rows, before
        // the map publishes them).
        loaded.binder.check_sources()?;
        for fill in &writes.rows {
            let resident = table_of(fill)?;
            let ResidentKind::Table {
                name,
                row_bytes,
                writer,
                ..
            } = &resident.kind
            else {
                unreachable!("a site's tables are tables")
            };
            for (offset, &expert) in fill.experts.iter().enumerate() {
                let row = fill.first_row + offset;
                if let Some(writer) = writer {
                    let at = row * row_bytes;
                    let from = expert * row_bytes;
                    device
                        .write_with(&resident.buffer, at, *row_bytes, &mut |range, out| {
                            writer.fill(range.start - at + from..range.end - at + from, out)
                        })
                        .map_err(device_error(label))?;
                    writer.finish(name)?;
                }
                #[cfg(any(test, feature = "test-support"))]
                {
                    counters.sync.pool.rows_written += 1;
                    counters.sync.pool.bytes += *row_bytes as u64;
                }
            }
        }
        loaded.binder.check_sources()?;
        if let Some(values) = &writes.map {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            if !crate::lanes::lane_holds_host(DType::I32, *storage) {
                return Err(
                    DeviceLoadError::from(PlanInvalid::PoolMapLane { storage: *storage }).into(),
                );
            }
            crate::device::write_slice(device, &map.buffer, 0, &bytes)
                .map_err(device_error(label))?;
        }
        Ok(())
    }
}
