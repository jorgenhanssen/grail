use config::EngineConfig;
use cozy_chess::{Board, Color};

use uci::commands::GoParams;
use utils::only_move;

use super::stats::TimeControlStats;

const MIN_TIME_PER_MOVE: u64 = 25;
const ONLY_MOVE_TIME_MS: u64 = 100;

#[derive(Debug, Clone, Copy)]
pub enum TimeBudget {
    /// Spend approximately this exact amount (e.g., UCI movetime, only move)
    Exact { millis: u64 },
    /// Managed time where target may be adjusted during search, capped by hard
    Managed { target: u64, hard: u64 },
}

impl TimeBudget {
    pub fn new(
        params: &GoParams,
        board: &Board,
        move_overhead_ms: u64,
        config: &EngineConfig,
    ) -> Option<Self> {
        // UCI movetime: spend exactly this exact amount
        if let Some(move_time) = params.move_time {
            return Some(Self::Exact { millis: move_time });
        }

        // If a depth is set then we do not want this to be timed.
        if params.depth.is_some() {
            return None;
        }

        // No need spending much time searching if there is only one legal move, but a little bit for score.
        if only_move(board) {
            return Some(Self::Exact {
                millis: ONLY_MOVE_TIME_MS,
            });
        }

        let side_to_move = board.side_to_move();

        let time_left = get_time_left(params, side_to_move)?;
        let increment = get_increment(params, side_to_move);
        let opponent_time = get_time_left(params, !side_to_move);
        let moves_to_go = get_moves_to_go(params);

        let moves_left = moves_to_go.unwrap_or(move_margin(board, config));

        let reserve = if moves_to_go.is_some() {
            // Skip reserving time when we know how many moves to the next refill.
            0
        } else {
            // Reserve time as safety buffer since we don't know when the game ends.
            let r = ((time_left as f64) * (config.time_reserve_percent as f64 / 100.0)) as u64;
            r.max(config.time_min_reserve_ms)
        };
        let available = time_left
            .saturating_sub(reserve)
            .saturating_sub(move_overhead_ms);

        // If we have more time than opponent, we can afford to spend a bit more
        let time_advantage = opponent_time
            .map(|opp| time_left.saturating_sub(opp))
            .unwrap_or(0);

        let total_available = available.saturating_add(time_advantage);

        // Actual time the engine can afford per move (including increment and advantage)
        let base_time = (total_available as f64) / (moves_left as f64);
        let increment_bonus = (increment as f64) * (config.time_increment_percent as f64 / 100.0);
        let hard = ((base_time + increment_bonus) as u64)
            .max(MIN_TIME_PER_MOVE)
            .min(time_left.saturating_sub(move_overhead_ms));

        let target = ((hard as f64) * (config.time_target_percent as f64 / 100.0)) as u64;

        Some(Self::Managed { target, hard })
    }

    pub fn hard_limit(&self) -> u64 {
        match *self {
            TimeBudget::Exact { millis } => millis,
            TimeBudget::Managed { hard, .. } => hard,
        }
    }

    pub fn target_limit(&self) -> u64 {
        match *self {
            TimeBudget::Exact { millis } => millis,
            TimeBudget::Managed { target, .. } => target,
        }
    }

    // Time adjustment based on search behavior (inspired by Stockfish)
    pub fn adjust_for_search_behavior(
        &mut self,
        stats: &TimeControlStats,
        pv_count: u8,
        config: &EngineConfig,
    ) {
        match self {
            TimeBudget::Exact { .. } => {
                // Do not adjust in exact mode
            }
            TimeBudget::Managed { target, hard } => {
                if stats.current_depth() < config.time_min_adjustment_depth {
                    return;
                }

                let mut target_factor = config.time_target_percent as f64 / 100.0;

                if stats.best_move_is_stable(config.time_stable_move_threshold_percent) {
                    target_factor *= config.time_stable_move_percent as f64 / 100.0;
                } else if stats.best_move_changed_recently() {
                    target_factor *= config.time_changed_move_percent as f64 / 100.0;
                }

                if stats.has_score_drop(config.time_score_drop_threshold) {
                    // Score has dropped, so verify
                    target_factor *= config.time_score_drop_percent as f64 / 100.0;
                }

                // TODO: Look into if this is a reasonable approach.
                // I don't think multi-pv is common in time-critical usages.
                // But this is what I think is an ok approach for now:

                // Scale aspiration failure threshold by MultiPV count.
                // With MultiPV=N, we expect roughly N times more failures in simple positions (maybe?),
                // so we only treat it as complex if failures exceed what's expected.
                let failure_threshold =
                    config.time_aspiration_failure_threshold as u32 * (pv_count as u32);
                if stats.aspiration_failures > failure_threshold {
                    // Position is genuinely complex across multiple PVs, so verify
                    target_factor *= config.time_aspiration_failure_percent as f64 / 100.0;
                }

                target_factor = target_factor.clamp(
                    config.time_min_target_percent as f64 / 100.0,
                    config.time_max_target_percent as f64 / 100.0,
                );

                let new_target = ((*hard as f64) * target_factor) as u64;
                *target = new_target.max(MIN_TIME_PER_MOVE);
            }
        }
    }
}

fn get_time_left(params: &GoParams, color: Color) -> Option<u64> {
    match color {
        Color::White => params.wtime,
        Color::Black => params.btime,
    }
}

fn get_increment(params: &GoParams, color: Color) -> u64 {
    match color {
        Color::White => params.winc.unwrap_or(0),
        Color::Black => params.binc.unwrap_or(0),
    }
}

/// Moves to the next time control.
fn get_moves_to_go(params: &GoParams) -> Option<u64> {
    // Treat 0 as sudden death in case the GUI somehow sends it since it would divide by 0...
    params.moves_to_go.filter(|&n| n > 0)
}

/// Estimates moves remaining based on game phase.
/// More pieces = earlier in game = more moves expected.
fn move_margin(board: &Board, config: &EngineConfig) -> u64 {
    const TOTAL_PIECES: f32 = 32.0;

    let num_pieces = board.occupied().len() as f32;
    let phase = num_pieces / TOTAL_PIECES;

    (phase * config.time_estimated_moves_opening as f32
        + (1.0 - phase) * config.time_estimated_moves_endgame as f32) as u64
}
