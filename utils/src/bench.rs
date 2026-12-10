use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use uci::commands::{Info, Score};

#[derive(Default)]
pub struct BenchStats {
    depth: u8,
    positions: usize,
    searched: usize,
    max_sel_depth: u8,
    total_sel_depth: u64,
    total_nodes: u64,
    total_time: u64,
    total_branch_factor: f64,
    hash: u64,
}

impl BenchStats {
    pub fn new(depth: u8, positions: usize) -> Self {
        Self {
            depth,
            positions,
            ..Self::default()
        }
    }

    pub fn record(&mut self, index: usize, fen: &str, info: &Info) {
        let branch_factor = (info.nodes as f64).powf(1.0 / info.depth as f64);

        self.searched += 1;
        self.max_sel_depth = self.max_sel_depth.max(info.sel_depth);
        self.total_sel_depth += info.sel_depth as u64;
        self.total_nodes += info.nodes;
        self.total_time += info.time as u64;
        self.total_branch_factor += branch_factor;
        self.hash = self.hash.wrapping_add(hash_info(index as u64, info));

        let best_move = info.pv.first().map(String::as_str).unwrap_or("-");

        println!(
            "[{:>2}/{}]   bestmove {:<5} {:>8}   nodes {:>7}   time {:>4} ms   sd {:>2}   bf {:>3.2}   {}",
            self.searched,
            self.positions,
            best_move,
            format_score(&info.score),
            info.nodes,
            info.time,
            info.sel_depth,
            branch_factor,
            fen,
        );
    }

    pub fn print_summary(&self) {
        let nodes = self.total_nodes;
        let ms = self.total_time;
        let nps = (nodes * 1000).checked_div(ms).unwrap_or(0);
        let avg_branch_factor = self.total_branch_factor / self.searched.max(1) as f64;
        let avg_sel_depth = self.total_sel_depth as f64 / self.searched.max(1) as f64;

        println!();
        println!("Depth        : {}", self.depth);
        println!("Max seldepth : {}", self.max_sel_depth);
        println!("Avg seldepth : {avg_sel_depth:.1}");
        println!("Total time   : {ms} ms");
        println!("Total nodes  : {nodes}");
        println!("Avg NPS      : {nps}");
        println!("Avg branching: {avg_branch_factor:.2}");
        println!("Bench hash   : {:016X}", self.hash);
    }
}

fn hash_info(position_index: u64, info: &Info) -> u64 {
    let mut hasher = DefaultHasher::new();

    position_index.hash(&mut hasher);
    info.depth.hash(&mut hasher);
    info.sel_depth.hash(&mut hasher);
    info.nodes.hash(&mut hasher);
    info.pv.hash(&mut hasher);

    match info.score {
        Score::Centipawns(cp) => (0u8, cp).hash(&mut hasher),
        Score::Mate(n) => (1u8, n).hash(&mut hasher),
    }

    hasher.finish()
}

fn format_score(score: &Score) -> String {
    match score {
        Score::Centipawns(cp) => format!("{cp} cp"),
        Score::Mate(n) => format!("{n} M"),
    }
}
