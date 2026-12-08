use cozy_chess::{Board, Move, Piece};
use utils::{PAWN_VALUE, captured_piece, piece_value};

use crate::history::CaptureHistory;

const MATERIAL_GAIN_WEIGHT: i16 = 6;
const CAPTURE_HISTORY_WEIGHT: i16 = 5;

pub struct ScoredMove {
    pub mov: Move,
    pub score: i16,
}

pub fn select_highest(array: &[ScoredMove]) -> Option<usize> {
    if array.is_empty() {
        return None;
    }
    let mut best_score = array[0].score;
    let mut best_index = 0;
    for (index, mv) in array.iter().enumerate().skip(1) {
        if mv.score > best_score {
            best_score = mv.score;
            best_index = index;
        }
    }
    Some(best_index)
}

pub fn capture_score(
    board: &Board,
    mv: Move,
    attacker: Piece,
    capture_history: &CaptureHistory,
) -> i16 {
    let victim = captured_piece(board, mv).unwrap();

    // Prefer capturing high value with low-value attacker
    // https://www.chessprogramming.org/MVV-LVA
    let mvv_lva = MATERIAL_GAIN_WEIGHT * piece_value(victim) - piece_value(attacker);

    // Up-scale history to compensate for the weighted victim value
    let hist = CAPTURE_HISTORY_WEIGHT * capture_history.get(attacker, mv.to, victim);

    mvv_lva + hist
}

pub fn promotion_score(promoted_to: Piece) -> i16 {
    MATERIAL_GAIN_WEIGHT * (piece_value(promoted_to) - PAWN_VALUE)
}
