//! How far apart two student checkpoints are, parameter by parameter: the
//! backend-parity check of `tools/gpu/gpu_preflight.sh` (the same run on
//! ndarray and on CUDA) and of any two runs that should agree.
//!
//! ```text
//! cargo run --release --example checkpoint_diff -- \
//!     --config config.json a/step-00000050/student.mpk b/step-00000050/student.mpk
//! ```
//!
//! Prints one JSON object: the parameter digests of both (equal exactly when
//! the weights are bit-identical, whatever ids the files embed), the largest
//! absolute difference, the largest difference relative to its tensor's RMS,
//! and the tensor where that happens. With `--max-rel X` the exit status is
//! 1 when the relative gap exceeds `X`.

use std::{fs, path::PathBuf};

use anyhow::{Context, Result};
use burn::{
    module::{Module, ModuleVisitor, Param},
    tensor::Tensor,
};
use burn_ndarray::NdArray;
use clap::Parser;
use diffusionblocks::{
    checkpoint,
    experiment::run as runs,
    student::{GeometricStudent, StudentConfig},
};
use serde_json::json;

type Cpu = NdArray<f32>;

#[derive(Parser)]
struct Args {
    /// The student config both checkpoints were trained with.
    #[arg(long)]
    config: PathBuf,
    /// Fail (exit 1) when a parameter differs by more than this multiple of
    /// its tensor's RMS.
    #[arg(long)]
    max_rel: Option<f64>,
    a: PathBuf,
    b: PathBuf,
}

/// Each parameter's dotted path and values, in visiting order.
struct Values {
    path: Vec<String>,
    out: Vec<(String, Vec<f32>)>,
}

impl ModuleVisitor<Cpu> for Values {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.truncate(self.path.len().saturating_sub(1));
    }

    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<Cpu, D>>) {
        let values = parameter
            .val()
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        self.out.push((self.path.join("."), values));
    }
}

fn main() -> Result<std::process::ExitCode> {
    let args = Args::parse();
    let config: StudentConfig = serde_json::from_slice(
        &fs::read(&args.config).with_context(|| format!("read {}", args.config.display()))?,
    )
    .with_context(|| format!("parse {}", args.config.display()))?;
    let device = Default::default();
    let mut digests = Vec::new();
    let mut tensors = Vec::new();
    for path in [&args.a, &args.b] {
        let model = checkpoint::load(
            GeometricStudent::<Cpu>::new(&config, &device)?,
            path,
            &device,
        )?;
        digests.push(runs::parameter_digest(&model));
        let mut values = Values {
            path: Vec::new(),
            out: Vec::new(),
        };
        model.visit(&mut values);
        tensors.push(values.out);
    }
    anyhow::ensure!(
        tensors[0].len() == tensors[1].len(),
        "the checkpoints hold {} and {} parameters",
        tensors[0].len(),
        tensors[1].len()
    );
    let (mut max_abs, mut max_rel, mut worst) = (0.0f64, 0.0f64, String::new());
    let mut values = 0usize;
    for ((name, x), (other, y)) in tensors[0].iter().zip(&tensors[1]) {
        anyhow::ensure!(
            name == other && x.len() == y.len(),
            "parameter {name} ({}) does not match {other} ({})",
            x.len(),
            y.len()
        );
        values += x.len();
        // audit-allow: a tensor holds far fewer than 2^53 values
        let rms =
            (x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt();
        for (p, q) in x.iter().zip(y) {
            let gap = (f64::from(*p) - f64::from(*q)).abs();
            max_abs = max_abs.max(gap);
            let rel = gap / rms.max(1e-12);
            if rel > max_rel || rel.is_nan() {
                max_rel = rel;
                worst.clone_from(name);
            }
        }
    }
    let identical = digests[0] == digests[1];
    println!(
        "{}",
        json!({
            "a": args.a, "b": args.b,
            "parameter_sha256": digests,
            "identical": identical,
            "tensors": tensors[0].len(),
            "values": values,
            "max_abs_diff": max_abs,
            "max_diff_over_tensor_rms": max_rel,
            "worst_tensor": worst,
        })
    );
    Ok(match args.max_rel {
        Some(bound) if max_rel.is_nan() || max_rel > bound => std::process::ExitCode::FAILURE,
        _ => std::process::ExitCode::SUCCESS,
    })
}
