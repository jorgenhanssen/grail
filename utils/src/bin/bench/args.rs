use std::path::PathBuf;

use clap::Parser;

#[derive(Debug, Parser)]
pub struct Args {
    #[arg(long, default_value = "books/UHO_Lichess_4852_v1.epd")]
    pub book: PathBuf,

    #[arg(long, default_value_t = 100)]
    pub positions: usize,

    #[arg(long, default_value_t = 14)]
    pub depth: u8,

    #[arg(long, default_value_t = 1)]
    pub workers: usize,

    #[arg(long, default_value_t = rand::random())]
    pub seed: u64,

    #[arg(long, default_value = "target/release/grail")]
    pub engine: PathBuf,
}
