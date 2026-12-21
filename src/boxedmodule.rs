//! A heap-boxing wrapper for Burn modules.
//!
//! Burn 0.21 implements `Module` for concrete module types but not for
//! `Box<T>`, so an enum deriving `Module` would have to hold its variants
//! inline — and clippy's `large_enum_variant` lint fires on any size skew
//! between variants. `BoxedModule<M>` is the local newtype that closes the
//! gap: it owns the inner module on the heap and delegates every `Module`
//! operation (visit, map, record conversion, device moves, autodiff
//! wrapping) to it, while `Deref`/`DerefMut` keep the inner module's
//! inherent `forward` and other methods callable through the wrapper
//! unchanged. The record type is the inner module's own, so checkpoints
//! serialize exactly as the unboxed module's did.

use std::ops::{Deref, DerefMut};

use burn::{
    module::{
        AutodiffModule, Content, Devices, HasAutodiffModule, Module, ModuleDisplay,
        ModuleDisplayDefault, ModuleMapper, ModuleVisitor,
    },
    tensor::backend::{AutodiffBackend, Backend},
};

/// A Burn module owned behind a box; see the module docs.
#[derive(Clone, Debug)]
pub struct BoxedModule<M>(Box<M>);

impl<M> BoxedModule<M> {
    /// Wrap `inner` on the heap.
    pub fn new(inner: M) -> Self {
        Self(Box::new(inner))
    }

    /// Unwrap the inner module.
    pub fn into_inner(self) -> M {
        *self.0
    }
}

/// A single mutable inner place permits disjoint field borrows through the box.
impl<M> AsMut<M> for BoxedModule<M> {
    fn as_mut(&mut self) -> &mut M {
        &mut self.0
    }
}

impl<M: ModuleDisplayDefault> ModuleDisplayDefault for BoxedModule<M> {
    fn content(&self, content: Content) -> Option<Content> {
        self.0.content(content)
    }

    fn num_params(&self) -> usize {
        self.0.num_params()
    }
}

impl<M: ModuleDisplay> ModuleDisplay for BoxedModule<M> {}

impl<M> Deref for BoxedModule<M> {
    type Target = M;

    fn deref(&self) -> &M {
        &self.0
    }
}

impl<M> DerefMut for BoxedModule<M> {
    fn deref_mut(&mut self) -> &mut M {
        &mut self.0
    }
}

impl<B: Backend, M: Module<B>> Module<B> for BoxedModule<M> {
    type Record = M::Record;

    fn collect_devices(&self, devices: Devices<B>) -> Devices<B> {
        self.0.collect_devices(devices)
    }

    fn fork(self, device: &B::Device) -> Self {
        BoxedModule::new((*self.0).fork(device))
    }

    fn to_device(self, device: &B::Device) -> Self {
        BoxedModule::new((*self.0).to_device(device))
    }

    fn visit<Visitor: ModuleVisitor<B>>(&self, visitor: &mut Visitor) {
        self.0.visit(visitor)
    }

    fn map<Mapper: ModuleMapper<B>>(self, mapper: &mut Mapper) -> Self {
        BoxedModule::new((*self.0).map(mapper))
    }

    fn into_record(self) -> Self::Record {
        (*self.0).into_record()
    }

    fn load_record(self, record: Self::Record) -> Self {
        BoxedModule::new((*self.0).load_record(record))
    }
}

impl<AB: AutodiffBackend, M> AutodiffModule<AB> for BoxedModule<M>
where
    M: AutodiffModule<AB>,
{
    type InnerModule = BoxedModule<M::InnerModule>;

    fn valid(&self) -> Self::InnerModule {
        BoxedModule::new(self.0.valid())
    }

    fn from_inner(module: Self::InnerModule) -> Self {
        BoxedModule::new(M::from_inner(*module.0))
    }
}

impl<AB: AutodiffBackend, M> HasAutodiffModule<AB> for BoxedModule<M>
where
    M: HasAutodiffModule<AB>,
{
    type TrainModule = BoxedModule<M::TrainModule>;
}
