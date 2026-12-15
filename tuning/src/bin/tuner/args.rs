use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, ValueEnum};

use crate::game::SearchMode;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Sampling {
    Uniform,
    Gaussian,
}

#[derive(Parser, Debug)]
#[command(name = "Grail Tuner")]
#[command(author = "Jørgen Hanssen")]
#[command(about = "Tune Grail's search parameters")]
pub struct Args {
    /// Path to config parameter file.
    #[arg(long, value_name = "TOML")]
    pub params: PathBuf,

    /// How to sample values within each parameter's range.
    #[arg(long, value_enum, default_value = "uniform")]
    pub sampling: Sampling,

    /// Samples per iteration. Each plays both colors against the current settings.
    #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u64).range(1..))]
    pub pairs: u64,

    /// Soft node limit per move.
    #[arg(long, conflicts_with = "time", value_parser = clap::value_parser!(u64).range(1..))]
    pub nodes: Option<u64>,

    /// TC seconds per side (1% inc).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub time: Option<u32>,

    /// Stop after this many iterations. Runs until Ctrl+C if not provided.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub iterations: Option<u64>,

    /// Path to the opening book.
    #[arg(long, value_name = "EPD")]
    pub book: PathBuf,

    /// Abort as draw after this many plies.
    #[arg(long, default_value_t = 500)]
    pub max_plies: u64,

    /// Worker threads. Defaults to physical CPUs for TC and logical CPUs for nodes.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub workers: Option<u64>,

    /// How hard to nudge the parameters.
    #[arg(long, default_value_t = 0.67)]
    pub gain: f64,

    /// Score threshold needed to adjudicate win.
    #[arg(long, default_value_t = 400)]
    pub resign_score: i16,

    /// Number of consecutive with score > 'resign_score' needed to resign.
    #[arg(long, default_value_t = 3)]
    pub resign_moves: u64,

    /// Draw when |score| stays at or below this.
    #[arg(long, default_value_t = 10)]
    pub draw_score: i16,

    /// Number of consecutive moves with |score| <= 'draw_score' needed to draw.
    #[arg(long, default_value_t = 8)]
    pub draw_moves: u64,

    /// Moves after opening before allowing adjudicated draw.
    #[arg(long, default_value_t = 40)]
    pub draw_after: u64,
}

impl Args {
    pub fn search_mode(&self) -> SearchMode {
        match self.time {
            Some(seconds) => SearchMode::Time {
                initial: Duration::from_secs(seconds as u64),
            },
            None => SearchMode::Nodes {
                per_move: self.nodes.unwrap_or(25_000),
            },
        }
    }
}
