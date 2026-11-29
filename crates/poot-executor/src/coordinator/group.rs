//! Forming a multi-device group: what a kind of device must state to form one, and the executor a
//! group is.

use std::sync::Arc;

use poot_graph_plan::multi_device::topology::DeviceId;
use poot_graph_plan::staged::TensorParallel;
use poot_quant::weights::WeightStore;
use poot_weights::WeightMap;

use super::{Coordinator, CoordinatorError};
use crate::device::{Collectives, Device};
use crate::error::ExecError;
use crate::{ExecutableId, Executor, TimingOptions};

/// A multi-device executor: an [`Executor`] over several devices that also loads the weights of a
/// tensor-parallel program, which each device reads through its own share.
pub trait DeviceGroup: Executor {
    /// Load the weights of a tensor-parallel program: each device that is a rank of `tensor` binds
    /// `weights` cut to its own share ([`WeightMap::rank_view`]), every other device the whole map.
    /// Each share is uploaded once, by the first entry that reads it, and stays resident.
    fn load_tensor_weights(
        &mut self,
        store: Arc<WeightStore>,
        weights: Arc<WeightMap>,
        tensor: &TensorParallel,
    ) -> Result<ExecutableId, ExecError>;
}

/// How one device of a kind opens by ordinal.
type Open<D> = fn(usize, &TimingOptions) -> Result<D, <D as Device>::Error>;

/// How several devices of a kind become one executor.
type Form<D> =
    fn(Vec<(DeviceId, D)>, TimingOptions) -> Result<Box<dyn DeviceGroup>, CoordinatorError>;

/// How the devices of kind `D` form a group ([`Device::group_support`]): how one opens by ordinal and
/// how several become one executor. [`Self::collectives`] is the only constructor, so a value exists
/// only for a kind with [`Collectives`].
pub struct GroupSupport<D: Device> {
    open: Open<D>,
    form: Form<D>,
}

impl<D: Collectives + 'static> GroupSupport<D> {
    /// The support of a kind with collectives, whose device on ordinal `n` `open(n, timing)` opens:
    /// with device timing when `timing` asks for detail.
    pub fn collectives(open: Open<D>) -> Self {
        Self {
            open,
            form: |devices, timing| Ok(Box::new(Coordinator::with_timing(devices, timing)?)),
        }
    }
}

impl<D: Device> GroupSupport<D> {
    /// The device of this kind on `ordinal`.
    pub fn open(&self, ordinal: usize, timing: &TimingOptions) -> Result<D, D::Error> {
        (self.open)(ordinal, timing)
    }

    /// One executor over `devices`, in rank order, retaining the step timing `timing` asks for.
    pub fn form(
        &self,
        devices: Vec<(DeviceId, D)>,
        timing: TimingOptions,
    ) -> Result<Box<dyn DeviceGroup>, CoordinatorError> {
        (self.form)(devices, timing)
    }
}
