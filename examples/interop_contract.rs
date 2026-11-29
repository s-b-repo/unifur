//! Export the current file-channel contract into an explicit directory.

use std::path::PathBuf;

use anyhow::{ensure, Context, Result};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let directory = args
        .next()
        .map(PathBuf::from)
        .context("usage: interop_contract DIRECTORY")?;
    ensure!(args.next().is_none(), "usage: interop_contract DIRECTORY");
    let path = diffusionblocks::interop::write_contract(&directory)?;
    println!("{}", path.display());
    Ok(())
}
