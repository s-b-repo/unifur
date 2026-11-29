//! The compute backend of a run (`--backend`, `--device`), how a model gets
//! onto it, and the padded row batches of `--batch-rows`.
//!
//! The ndarray backend is the historical CPU path and stays bit for bit what
//! it was: the model is built on it directly and every update is the batch-1
//! step unless `--batch-rows` says otherwise. A GPU backend (`wgpu`, `cuda`,
//! each behind the Cargo feature of that name) builds the model on the ndarray
//! backend with the same seed, so a new run starts from exactly the weights
//! the CPU run would, and moves it over by record.

use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use burn::{
    module::{AutodiffModule, Module, ModuleVisitor, Param},
    record::{FullPrecisionSettings, NamedMpkBytesRecorder, Recorder},
    tensor::{
        backend::{AutodiffBackend, Backend},
        Tensor,
    },
};
use burn_optim::GradientsParams;
use diffusionblocks::{
    student::{GeometricStudent, LanguageBatch, StudentConfig},
    tokenizer::Special,
};
use serde_json::{json, Value};

/// The backends `--backend` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum BackendKind {
    /// Burn's NdArray CPU backend: every recipe so far, bit-reproducible per
    /// CPU class and thread count.
    Ndarray,
    /// Burn's WGPU backend (Vulkan, Metal, DX12); needs `--features wgpu`.
    Wgpu,
    /// Burn's CUDA backend (NVIDIA, NVRTC); needs `--features cuda`.
    Cuda,
}

/// What a run computes on, as its checkpoints (`extras.host`) and run record
/// (`resources.compute`) name it.
#[derive(Clone, Debug)]
pub(crate) struct Compute {
    pub(crate) kind: BackendKind,
    /// `ndarray-cpu`, `wgpu-<api>` or `cuda`: the `extras.host.backend` a
    /// resume compares with its own.
    pub(crate) backend: String,
    /// The GPU of a GPU backend: name, memory and driver as far as the
    /// platform reports them. `None` on the CPU backend.
    pub(crate) device: Option<Value>,
}

impl Compute {
    /// The CPU backend, as every checkpoint before `--backend` recorded it.
    pub(crate) fn ndarray() -> Self {
        Self {
            kind: BackendKind::Ndarray,
            backend: super::BACKEND.to_string(),
            device: None,
        }
    }

    /// Whether the model is built on the ndarray backend and moved over
    /// (every GPU backend) instead of built where it trains.
    pub(crate) fn builds_on_cpu(&self) -> bool {
        self.kind != BackendKind::Ndarray
    }

    /// The device's name, which a resume compares like a CPU model.
    pub(crate) fn device_name(&self) -> Option<&str> {
        self.device
            .as_ref()
            .and_then(|device| device.get("name"))
            .and_then(Value::as_str)
    }

    /// The run record's `resources.compute`: `None` on the CPU backend, so a
    /// CPU run's record is the historical one.
    pub(crate) fn record(&self) -> Option<Value> {
        self.device
            .as_ref()
            .map(|device| json!({"backend": self.backend, "device": device}))
    }
}

/// `model` on another backend's `device`, by record: the same values, every
/// parameter forced first (a lazy parameter would otherwise draw on the
/// target backend's RNG).
pub(crate) fn transfer<A: Backend, B: Backend<FloatElem = f32>>(
    model: GeometricStudent<A>,
    config: &StudentConfig,
    device: &B::Device,
) -> Result<GeometricStudent<B>> {
    diffusionblocks::tensor_ext::force_initialization::<A, _>(&model);
    let recorder = NamedMpkBytesRecorder::<FullPrecisionSettings>::new();
    let bytes = recorder
        .record(model.into_record(), ())
        .map_err(|err| anyhow!("serialize the student record: {err}"))?;
    let record = recorder
        .load(bytes, device)
        .map_err(|err| anyhow!("load the student record on the device: {err}"))?;
    Ok(GeometricStudent::<B>::new(config, device)?.load_record(record))
}

/// Per-tensor update statistics a GPU step left on the device: each tensor's
/// size and its `[update RMS, parameter RMS, step scale, updated RMS]`, then
/// with `--tensor-telemetry` `[largest row moment, largest column moment,
/// smallest column moment]`, as a `Tensor<B, 1>` (boxed: the optimizer is
/// not generic over the backend).
pub(crate) type PendingUpdates = Arc<Mutex<Vec<(usize, Box<dyn Any + Send>)>>>;

/// The `Factored` update on a GPU backend: the same arithmetic as the CPU
/// backend's, except that the step scale `lr * max(RMS(theta), 1e-3) /
/// max(RMS(update), 1)` is computed on the device in f32 instead of on the
/// host in f64. A step then needs no host round trip per tensor; with
/// `pending`, the statistics (and with `moments`, the second moments'
/// extremes) wait there for [`drain_updates`].
pub(crate) fn device_update<B: Backend, const D: usize>(
    lr: f64,
    tensor: Tensor<B, D>,
    update: Tensor<B, D>,
    values: usize,
    pending: Option<&PendingUpdates>,
    moments: Option<(&Tensor<B, 1>, &Tensor<B, 1>)>,
) -> Tensor<B, D> {
    let rms = update.clone().square().mean().sqrt();
    let parameter_rms = tensor.clone().square().mean().sqrt();
    let scale = (parameter_rms.clone().clamp_min(1e-3) / rms.clone().clamp_min(1.0)).mul_scalar(lr);
    let updated = tensor - update * scale.clone().unsqueeze::<D>();
    if let Some(pending) = pending {
        let updated_rms = updated.clone().square().mean().sqrt();
        let mut parts = vec![rms, parameter_rms, scale, updated_rms];
        if let Some((rows, columns)) = moments {
            parts.extend([
                rows.clone().max(),
                columns.clone().max(),
                columns.clone().min(),
            ]);
        }
        lock(pending).push((values, Box::new(Tensor::cat(parts, 0))));
    }
    updated
}

/// The pending list, whatever a panicking holder left (finished entries).
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Every statistic [`device_update`] left since the last call, read with one
/// host transfer, as the CPU backend's update records them.
pub(crate) fn drain_updates<B: Backend<FloatElem = f32>>(
    pending: &PendingUpdates,
) -> Result<Vec<super::TensorUpdate>> {
    let entries = std::mem::take(&mut *lock(pending));
    let mut sizes = Vec::with_capacity(entries.len());
    let mut tensors = Vec::with_capacity(entries.len());
    for (values, entry) in entries {
        let tensor = entry
            .downcast::<Tensor<B, 1>>()
            .map_err(|_| anyhow!("an update statistic was computed on another backend"))?;
        sizes.push((values, tensor.dims()[0]));
        tensors.push(*tensor);
    }
    if tensors.is_empty() {
        return Ok(Vec::new());
    }
    let flat: Vec<f32> = Tensor::cat(tensors, 0)
        .into_data()
        .convert::<f32>()
        .iter::<f32>()
        .collect();
    let mut out = Vec::with_capacity(sizes.len());
    let mut at = 0;
    for (values, width) in sizes {
        let stat = flat
            .get(at..at + width)
            .filter(|stat| stat.len() >= 4)
            .with_context(|| format!("{} update statistics read for {width} more", flat.len()))?;
        out.push(super::TensorUpdate {
            values,
            update_rms: stat[0],
            parameter_rms: stat[1],
            scale: f64::from(stat[2]),
            updated_rms: stat[3],
            moments: (width >= 7).then(|| [stat[4], stat[5], stat[6]]),
        });
        at += width;
    }
    Ok(out)
}

/// [`diffusionblocks::quality::global_grad_norm`] with one host transfer:
/// each gradient's sum of squares stays on the device and only the total is
/// read (f32 instead of the CPU path's f64 accumulation).
pub(crate) fn grad_norm<B, M>(model: &M, grads: &GradientsParams) -> f32
where
    B: AutodiffBackend<FloatElem = f32>,
    M: AutodiffModule<B>,
{
    struct Squares<'a, B: AutodiffBackend> {
        grads: &'a GradientsParams,
        out: Vec<Tensor<B::InnerBackend, 1>>,
    }
    impl<B: AutodiffBackend> ModuleVisitor<B> for Squares<'_, B> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            if let Some(grad) = self.grads.get::<B::InnerBackend, D>(param.id) {
                self.out.push(grad.square().sum());
            }
        }
    }
    let mut squares = Squares::<B> {
        grads,
        out: Vec::new(),
    };
    model.visit(&mut squares);
    if squares.out.is_empty() {
        return 0.0;
    }
    Tensor::cat(squares.out, 0).sum().into_scalar().sqrt()
}

/// The rows of one update, right-padded with `<pad>` to the longest. Row `r`
/// holds exactly the tokens and mask the batch-1 step would train on (the
/// row up to its last supervised position), so a batch of one row is that
/// step's input.
pub(crate) struct RowBatch {
    /// `[rows, width]`, row-major.
    pub(crate) ids: Vec<i64>,
    /// `[rows, width]`; zero on padding.
    pub(crate) mask: Vec<f32>,
    /// Each row's real length (the batch-1 step's sequence length).
    pub(crate) lengths: Vec<usize>,
    pub(crate) width: usize,
    /// Each row's supervised mask positions (the exposure ledger's target
    /// bytes, as the batch-1 step counts them).
    pub(crate) target_bytes: Vec<usize>,
    /// Each row's supervised next-token targets (mask set, target not
    /// `<pad>`): what the loss averages over.
    pub(crate) supervised: Vec<usize>,
}

impl RowBatch {
    pub(crate) fn gather(data: &LanguageBatch, rows: &[usize]) -> Result<Self> {
        ensure!(!rows.is_empty(), "an update needs at least one row");
        let pad = Special::Pad.id();
        let mut lengths = Vec::with_capacity(rows.len());
        let mut target_bytes = Vec::with_capacity(rows.len());
        let mut supervised = Vec::with_capacity(rows.len());
        for &row in rows {
            let mask = data.mask(row);
            let tokens = data.tokens(row);
            let end = mask
                .iter()
                .rposition(|&keep| keep > 0.0)
                .context("empty completion mask")?
                + 1;
            ensure!(
                end >= 2 && end <= tokens.len(),
                "row {row} has {end} positions"
            );
            lengths.push(end);
            target_bytes.push(mask.iter().filter(|&&keep| keep > 0.0).count());
            supervised.push(
                (1..end)
                    .filter(|&i| mask[i] > 0.0 && tokens[i] != pad)
                    .count(),
            );
        }
        let width = lengths.iter().copied().max().unwrap_or(0);
        let mut ids = Vec::with_capacity(rows.len() * width);
        let mut masks = Vec::with_capacity(rows.len() * width);
        for (&row, &end) in rows.iter().zip(&lengths) {
            ids.extend(data.tokens(row)[..end].iter().copied().map(i64::from));
            ids.extend(std::iter::repeat_n(i64::from(pad), width - end));
            masks.extend_from_slice(&data.mask(row)[..end]);
            masks.extend(std::iter::repeat_n(0.0f32, width - end));
        }
        Ok(Self {
            ids,
            mask: masks,
            lengths,
            width,
            target_bytes,
            supervised,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.lengths.len()
    }
}

/// The message of a caught panic (backend initialization reports its
/// failures by unwinding).
#[cfg(any(feature = "wgpu", feature = "cuda"))]
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a non-string panic".into())
}

/// Run on the WGPU adapter `--device` names (`discrete:N`, the default
/// `discrete:0`, or `integrated:N`), refusing a fallback to another class.
#[cfg(feature = "wgpu")]
pub(crate) fn run_wgpu(args: super::Args) -> Result<Vec<String>> {
    use burn_wgpu::{graphics::AutoGraphicsApi, init_setup, Wgpu, WgpuDevice};
    use wgpu_types::DeviceType;
    let selector = args.device.clone().unwrap_or_else(|| "discrete:0".into());
    let (class, index) = selector
        .split_once(':')
        .context("--device for wgpu is discrete:N or integrated:N")?;
    let index: usize = index
        .parse()
        .with_context(|| format!("--device {selector}: the index is not a number"))?;
    let (device, expected) = match class {
        "discrete" => (WgpuDevice::DiscreteGpu(index), DeviceType::DiscreteGpu),
        "integrated" => (WgpuDevice::IntegratedGpu(index), DeviceType::IntegratedGpu),
        other => bail!("--device {selector}: unknown adapter class {other}"),
    };
    let setup =
        std::panic::catch_unwind(|| init_setup::<AutoGraphicsApi>(&device, Default::default()))
            .map_err(|err| {
                anyhow!(
                    "WGPU initialization failed for {selector}: {}",
                    panic_message(err.as_ref())
                )
            })?;
    let info = setup.adapter.get_info();
    ensure!(
        info.device_type == expected,
        "WGPU selected {:?} adapter '{}' for --device {selector}; refusing the fallback",
        info.device_type,
        info.name
    );
    let api = format!("{:?}", info.backend).to_lowercase();
    let compute = Compute {
        kind: BackendKind::Wgpu,
        backend: format!("wgpu-{api}"),
        device: Some(json!({
            "selector": selector,
            "name": info.name,
            "type": format!("{:?}", info.device_type),
            "vendor_id": info.vendor,
            "device_id": info.device,
            "driver": info.driver,
            "driver_info": info.driver_info,
            "api": api,
            "memory_mib": Value::Null,
        })),
    };
    super::run_on::<burn_autodiff::Autodiff<Wgpu<f32, i32>>>(args, device, compute)
}

#[cfg(not(feature = "wgpu"))]
pub(crate) fn run_wgpu(_args: super::Args) -> Result<Vec<String>> {
    bail!(
        "this binary was built without WGPU: cargo build --release --features wgpu --example \
         nim_distill_low_memory"
    )
}

/// Run on CUDA device `--device N` (default 0): checked usable (driver and
/// NVRTC) before anything is trained, and described by `nvidia-smi` when it
/// is installed.
#[cfg(feature = "cuda")]
pub(crate) fn run_cuda(args: super::Args) -> Result<Vec<String>> {
    use burn::tensor::Tensor;
    use burn_cuda::{Cuda, CudaDevice};
    let selector = args.device.clone().unwrap_or_else(|| "0".into());
    let index: usize = selector
        .trim_start_matches("cuda:")
        .parse()
        .with_context(|| format!("--device {selector}: a CUDA ordinal is a number"))?;
    let device = CudaDevice { index };
    let probe = std::panic::catch_unwind(|| {
        let values = Tensor::<Cuda<f32, i32>, 1>::from_floats([1.0f32, 2.0, 3.0], &device);
        values.sum().into_scalar()
    })
    .map_err(|err| {
        anyhow!(
            "CUDA device {index} is not usable (driver, libcuda or NVRTC): {}",
            panic_message(err.as_ref())
        )
    })?;
    ensure!(
        (probe - 6.0).abs() < 1e-6,
        "CUDA device {index} computed 1 + 2 + 3 = {probe}"
    );
    let mut described = nvidia_smi(index);
    if let Some(fields) = described.as_object_mut() {
        fields.insert("ordinal".into(), json!(index));
        fields.insert(
            "cuda_visible_devices".into(),
            json!(std::env::var("CUDA_VISIBLE_DEVICES").ok()),
        );
    }
    let compute = Compute {
        kind: BackendKind::Cuda,
        backend: "cuda".into(),
        device: Some(described),
    };
    super::run_on::<burn_autodiff::Autodiff<Cuda<f32, i32>>>(args, device, compute)
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn run_cuda(_args: super::Args) -> Result<Vec<String>> {
    bail!(
        "this binary was built without CUDA: cargo build --release --features cuda --example \
         nim_distill_low_memory"
    )
}

/// The GPU behind CUDA ordinal `index` as `nvidia-smi` reports it (name,
/// memory, driver, the driver's CUDA version), or why it could not say. With
/// `CUDA_VISIBLE_DEVICES` set to indices, the ordinal is looked up there.
#[cfg(feature = "cuda")]
fn nvidia_smi(index: usize) -> Value {
    let physical = std::env::var("CUDA_VISIBLE_DEVICES")
        .ok()
        .and_then(|list| {
            list.split(',')
                .nth(index)
                .map(|entry| entry.trim().to_string())
        })
        .unwrap_or_else(|| index.to_string());
    let query = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,driver_version,uuid,pci.bus_id,compute_cap",
            "--format=csv,noheader,nounits",
            "-i",
            &physical,
        ])
        .output();
    let header = std::process::Command::new("nvidia-smi").output();
    let cuda_version = header.ok().and_then(|out| {
        String::from_utf8_lossy(&out.stdout)
            .split("CUDA Version:")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .map(str::to_string)
    });
    match query {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            let fields: Vec<&str> = text.trim().split(',').map(str::trim).collect();
            let field = |i: usize| fields.get(i).map(|s| s.to_string());
            json!({
                "name": field(0),
                "memory_mib": field(1).and_then(|mib| mib.parse::<u64>().ok()),
                "driver": field(2),
                "uuid": field(3),
                "pci_bus_id": field(4),
                "compute_capability": field(5),
                "driver_cuda_version": cuda_version,
                "smi_index": physical,
            })
        }
        Ok(out) => json!({
            "name": Value::Null,
            "smi_error": String::from_utf8_lossy(&out.stderr).trim().to_string(),
        }),
        Err(err) => json!({"name": Value::Null, "smi_error": err.to_string()}),
    }
}
