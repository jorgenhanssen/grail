mod args;
mod game;
mod matcher;
mod params;
mod plot;
mod progress;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use args::Args;
use clap::Parser;
use game::{GameConfig, SearchMode};
use matcher::Matcher;
use params::Parameters;
use utils::Book;

fn main() -> Result<(), String> {
    let args = Args::parse();

    let mut params = Parameters::load(&args.params)?;
    let mut history = vec![params.clone()];

    let stop = abort_listener()?;

    let mut book = Book::load(&args.book).unwrap();
    book.randomize(rand::random());
    let search_mode = args.search_mode();
    let workers = args.workers.unwrap_or_else(|| match search_mode {
        SearchMode::Nodes { .. } => num_cpus::get() as u64,
        // Reserve 1 CPU as a buffer in timed mode
        SearchMode::Time { .. } => (num_cpus::get_physical() - 1) as u64,
    });

    let matcher = Matcher::new(
        workers,
        GameConfig {
            search_mode,
            max_plies: args.max_plies,
            resign_score: args.resign_score,
            resign_moves: args.resign_moves,
            draw_score: args.draw_score,
            draw_moves: args.draw_moves,
            draw_after: args.draw_after,
        },
    );

    plot::save_png(&history);

    let mut iterations = 0u64;
    while !stop.load(Ordering::Relaxed) {
        if args.iterations.is_some_and(|max| iterations >= max) {
            break;
        }

        iterations += 1;

        let current = params.to_config();

        let mut samples = Vec::new();
        for _ in 0..args.pairs {
            samples.push(params.sample(args.sampling));
        }

        matcher.run_batch(&mut samples, &current, &book);

        params.update(&samples, args.gain);
        print_changes(history.last().unwrap(), &params, false);

        history.push(params.clone());
        plot::save_png(&history);
    }

    println!("\nDone after {iterations} iterations");
    print_changes(&history[0], &params, true);

    Ok(())
}

/// Sets up a ctrl+c listener and returns a stop flag.
///
/// First time = wait for current iteration to finish. Second = die.
fn abort_listener() -> Result<Arc<AtomicBool>, String> {
    let stop = Arc::new(AtomicBool::new(false));
    let handler = Arc::clone(&stop);

    ctrlc::set_handler(move || {
        if handler.load(Ordering::Relaxed) {
            std::process::exit(1);
        }
        println!("\nCtrl+C, finishing iteration... (press again to kill)");
        handler.store(true, Ordering::Relaxed);
    })
    .map_err(|e| format!("failed to set Ctrl+C handler: {e}"))?;

    Ok(stop)
}

fn print_changes(previous: &Parameters, current: &Parameters, summary: bool) {
    for (before, after) in previous.iter().zip(current.iter()) {
        let start = before.value;
        let end = after.value;
        let delta = end - start;

        if summary {
            println!("{}: {start:.0} -> {end:.0} ({delta:+.3})", after.name);
        } else {
            println!("{}: {start:.3} -> {end:.3} ({delta:+.3})", after.name);
        }
    }
}
