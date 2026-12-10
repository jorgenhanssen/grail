mod args;

use std::io;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use args::Args;
use clap::Parser;
use uci::commands::{Info, Score};
use utils::bench::BenchStats;
use utils::{Book, ExternalEngineRunner};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    println!("{args:?}");

    let openings = get_openings(&args)?;
    bench(&args, &openings)?;

    Ok(())
}

fn get_openings(args: &Args) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let mut book = Book::load(&args.book)?;
    book.randomize(args.seed);

    let mut openings = Vec::new();
    for _ in 0..args.positions {
        openings.push(book.next_position().to_string());
    }

    Ok(openings)
}

fn bench(args: &Args, openings: &[String]) -> io::Result<()> {
    let position_index = AtomicUsize::new(0);
    let stats = Mutex::new(BenchStats::new(args.depth, openings.len()));

    thread::scope(|scope| {
        let mut handles = Vec::new();

        for _ in 0..args.workers {
            handles.push(scope.spawn(|| search_openings(args, openings, &position_index, &stats)));
        }
        for handle in handles {
            handle.join().unwrap()?;
        }

        stats.lock().unwrap().print_summary();
        Ok(())
    })
}

fn search_openings(
    args: &Args,
    openings: &[String],
    position_index: &AtomicUsize,
    stats: &Mutex<BenchStats>,
) -> io::Result<()> {
    let mut engine = ExternalEngineRunner::start(&args.engine)?;

    loop {
        let index = position_index.fetch_add(1, Ordering::Relaxed);
        let Some(fen) = openings.get(index) else {
            break;
        };

        let info = search_position(&mut engine, fen, args.depth)?;
        stats.lock().unwrap().record(index, fen, &info);
    }

    engine.quit()
}

fn search_position(engine: &mut ExternalEngineRunner, fen: &str, depth: u8) -> io::Result<Info> {
    engine.new_game()?;
    engine.send(&format!("position fen {fen}"))?;

    let mut result = None;
    engine.search(&format!("go depth {depth}"), |line| {
        if let Some(info) = bench_info(line, depth) {
            result = Some(info);
        }
    })?;

    result.ok_or_else(|| io::Error::other(format!("missing depth {depth} search info for {fen}")))
}

fn bench_info(line: &str, depth: u8) -> Option<Info> {
    let (fields, pv) = line.split_once(" pv ").unwrap_or((line, ""));
    if fields.starts_with("info string ") {
        return None;
    }

    if field_value(fields, "depth")?.parse::<u8>().ok()? != depth {
        return None;
    }

    let score = match field_value(fields, "score")? {
        "cp" => Score::Centipawns(field_value(fields, "cp")?.parse().ok()?),
        "mate" => Score::Mate(field_value(fields, "mate")?.parse().ok()?),
        _ => return None,
    };

    Some(Info {
        depth,
        sel_depth: field_value(fields, "seldepth")?.parse().ok()?,
        nodes: field_value(fields, "nodes")?.parse().ok()?,
        time: field_value(fields, "time")?.parse().ok()?,
        score,
        pv: pv.split_whitespace().map(str::to_owned).collect(),
        ..Info::default()
    })
}

fn field_value<'a>(fields: &'a str, name: &str) -> Option<&'a str> {
    let mut words = fields.split_whitespace();
    while let Some(word) = words.next() {
        if word == name {
            return words.next();
        }
    }

    None
}
