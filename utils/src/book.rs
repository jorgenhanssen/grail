use cozy_chess::Board;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::str::FromStr;
use std::sync::Mutex;

// EPD has at least 4 fields: board, side, castling, en passant
const EPD_MIN_FIELDS: usize = 4;
// EPD doesn't include move counters, but FEN requires them. Add defaults.
const DEFAULT_HALFMOVE: u8 = 0;
const DEFAULT_FULLMOVE: u16 = 1;

/// Opening book loaded from EPD file.
/// Provides balanced, known opening positions to start self-play from.
pub struct Book {
    positions: Vec<Board>,
    cursor: Mutex<usize>,
}

impl Book {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Box<dyn Error>> {
        let file = File::open(path.as_ref())?;
        let reader = BufReader::new(file);

        let mut positions = Vec::new();
        for line in reader.lines() {
            if let Some(fen) = parse_epd_line(&line?) {
                let board = Board::from_str(&fen)
                    .map_err(|e| format!("invalid FEN in opening book: {fen} ({e})"))?;
                positions.push(board);
            }
        }

        if positions.is_empty() {
            return Err("Opening book is empty".into());
        }

        log::info!("Loaded {} positions from opening book", positions.len());

        Ok(Self {
            positions,
            cursor: Mutex::new(0),
        })
    }

    pub fn randomize(&mut self, seed: u64) {
        self.positions.shuffle(&mut StdRng::seed_from_u64(seed));
        *self.cursor.get_mut().unwrap() = 0;
    }

    pub fn next_position(&self) -> Board {
        let mut cursor = self.cursor.lock().unwrap();
        let position = self.positions[*cursor].clone();

        *cursor = (*cursor + 1) % self.positions.len();

        position
    }
}

/// Parses an EPD line into a complete FEN string.
/// EPD format: <board> <side> <castling> <ep> [operations...]
/// We ignore EPD operations (bm, c0, etc.) and add default move counters.
fn parse_epd_line(line: &str) -> Option<String> {
    let line = line.trim();

    // Skip empty lines and comments
    if line.is_empty() || line.starts_with('#') {
        return None;
    }

    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() >= EPD_MIN_FIELDS {
        // Construct FEN from first 4 fields (board, side, castling, ep)
        // Add default halfmove clock and fullmove number for complete FEN
        Some(format!(
            "{} {} {} {} {} {}",
            parts[0], parts[1], parts[2], parts[3], DEFAULT_HALFMOVE, DEFAULT_FULLMOVE
        ))
    } else {
        None
    }
}
