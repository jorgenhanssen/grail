mod evaluator;
pub mod features;
mod inference;
mod kernels;
pub mod network;

pub use evaluator::Evaluator;
pub use inference::InferenceNetwork;

pub const MODEL_PATH: &str = "nnue/model.safetensors";
