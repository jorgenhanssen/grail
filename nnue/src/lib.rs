mod evaluator;
pub mod features;
mod inference;
mod kernels;
pub mod network;

pub use evaluator::Evaluator;
pub use inference::Network as InferenceNetwork;

pub const MODEL_PATH: &str = "nnue/model.safetensors";
