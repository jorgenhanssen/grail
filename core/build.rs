use std::{env, fs, path::PathBuf};

const NNUE_PATH: &str = "../nnue/model.safetensors";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo::rerun-if-changed={NNUE_PATH}");

    let network = nnue::InferenceNetwork::from_safetensors(&fs::read(NNUE_PATH)?)?;
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("model.nnue");

    network.write_quantized(&output)?;
    println!("cargo::rustc-env=EMBEDDED_NNUE_PATH={}", output.display());

    Ok(())
}
