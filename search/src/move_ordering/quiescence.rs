// Move ordering for quiescence search inspired by Black Marlin

use arrayvec::ArrayVec;
use cozy_chess::{Move, Piece};
use utils::piece_value;

use crate::history::CaptureHistory;
use utils::Node;

use super::utils::{ScoredMove, capture_score, promotion_score, select_highest};

pub const MAX_QS_MOVES: usize = 32;

pub struct QMoveGenerator {
    moves: ArrayVec<ScoredMove, MAX_QS_MOVES>,
}

impl QMoveGenerator {
    pub fn new(node: &Node, capture_history: &CaptureHistory) -> Self {
        if node.in_check() {
            Self::gen_evasions(node)
        } else {
            Self::gen_moves(node, capture_history)
        }
    }

    fn gen_moves(node: &Node, capture_history: &CaptureHistory) -> Self {
        let board = node.board();
        let enemy_pieces = board.colors(!board.side_to_move());

        let mut moves = ArrayVec::new();
        board.generate_moves(|mut piece_moves| {
            if piece_moves.piece != Piece::Pawn {
                // pawns are special since they promote or en-passant.
                // for everyone else: they need to capture.
                piece_moves.to &= enemy_pieces;
            }

            for mov in piece_moves {
                let score = if node.is_capture(mov) {
                    capture_score(board, mov, piece_moves.piece, capture_history)
                } else if let Some(promo) = mov.promotion {
                    if !matches!(promo, Piece::Queen | Piece::Knight) {
                        continue;
                    }
                    promotion_score(promo)
                } else {
                    continue;
                };

                if moves.try_push(ScoredMove { mov, score }).is_err() {
                    return true;
                }
            }
            false
        });

        Self { moves }
    }

    fn gen_evasions(node: &Node) -> Self {
        let board = node.board();

        let mut moves = ArrayVec::new();
        board.generate_moves(|piece_moves| {
            // Evasion ordering by negated piece value: king (0) first, then
            // cheapest pieces. This prioritizes safe king escapes and risks
            // the least valuable material when blocking or capturing.
            let score = -piece_value(piece_moves.piece);

            for mov in piece_moves {
                if moves.len() >= MAX_QS_MOVES {
                    return true;
                }

                moves.push(ScoredMove { mov, score });
            }
            false
        });

        Self { moves }
    }

    pub fn next(&mut self) -> Option<Move> {
        if let Some(index) = select_highest(&self.moves) {
            let scored_move = self.moves.swap_remove(index);
            return Some(scored_move.mov);
        }
        None
    }
}
