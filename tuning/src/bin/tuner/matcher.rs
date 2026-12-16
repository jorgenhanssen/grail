use std::fmt;
use std::sync::Mutex;

use config::EngineConfig;
use cozy_chess::Color;
use rayon::ThreadPoolBuilder;
use search::Engine;
use utils::Book;

use crate::game::{Game, GameConfig, Outcome};
use crate::params::Sample;
use crate::progress::MatchProgress;

/// Match result from the candidate's point of view.
#[derive(Clone, Copy, Debug, Default)]
pub struct Score {
    pub wins: usize,
    pub losses: usize,
    pub draws: usize,
}

impl Score {
    fn record(&mut self, outcome: Outcome, perspective: Color) {
        match outcome {
            Outcome::Draw => self.draws += 1,
            Outcome::Win(winner) => {
                if winner == perspective {
                    self.wins += 1;
                } else {
                    self.losses += 1;
                }
            }
        }
    }

    pub fn played(&self) -> usize {
        self.wins + self.losses + self.draws
    }

    pub fn points(&self) -> f64 {
        self.wins as f64 + 0.5 * self.draws as f64
    }
}

impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ratio = self.points() / self.played() as f64;

        write!(
            f,
            "{}W {}L {}D [{:.3}]",
            self.wins, self.losses, self.draws, ratio
        )
    }
}

/// Plays each sample as white and black on the same opening.
pub struct Matcher {
    workers: u64,
    game: GameConfig,
    evaluator: nnue::Evaluator,
}

impl Matcher {
    pub fn new(workers: u64, game: GameConfig) -> Self {
        let bytes = std::fs::read(nnue::MODEL_PATH).expect("Failed to read NNUE model");
        let evaluator =
            nnue::Evaluator::from_safetensors(&bytes).expect("Failed to load NNUE model");

        Self {
            workers,
            game,
            evaluator,
        }
    }

    pub fn run_batch(&self, samples: &mut [Sample], current: &EngineConfig, book: &Book) {
        let workers = (self.workers as usize).min(samples.len());
        let progress = MatchProgress::new(samples.len() * 2);
        let pending = Mutex::new(samples.iter_mut());
        let score = Mutex::new(Score::default());

        let pool = ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("failed to build match thread pool");

        // Runs the following scope once for each thread in the pool.
        // This is nice so we only set up both engines once per thread per batch.
        pool.broadcast(|_| {
            let mut candidate = Engine::new(current, self.evaluator.clone());
            let mut baseline = Engine::new(current, self.evaluator.clone());

            loop {
                let Some(sample) = pending.lock().unwrap().next() else {
                    break;
                };

                candidate.configure(&sample.config);
                let opening = book.next_position();

                // Candidate as white
                let mut game = Game::new(opening.clone(), self.game);
                let outcome = game.start(&mut candidate, &mut baseline);
                sample.score.record(outcome, Color::White);

                {
                    let mut score = score.lock().unwrap();
                    score.record(outcome, Color::White);
                    progress.update(&score);
                }

                // Candidate as black
                let mut game = Game::new(opening, self.game);
                let outcome = game.start(&mut baseline, &mut candidate);
                sample.score.record(outcome, Color::Black);

                {
                    let mut score = score.lock().unwrap();
                    score.record(outcome, Color::Black);
                    progress.update(&score);
                }
            }
        });

        let score = score.into_inner().unwrap();
        progress.finish(&score);
    }
}
