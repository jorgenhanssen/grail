use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};

/// A minimal UCI session with an external engine process.
pub struct ExternalEngineRunner {
    child: Child,
    output: BufReader<ChildStdout>,
}

impl ExternalEngineRunner {
    pub fn start(path: &Path) -> io::Result<Self> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;

        let output = BufReader::new(child.stdout.take().unwrap());
        let mut engine = Self { child, output };

        engine.send("uci")?;

        while engine.read_line()?.trim() != "uciok" {}

        Ok(engine)
    }

    pub fn send(&mut self, command: &str) -> io::Result<()> {
        writeln!(self.child.stdin.as_mut().unwrap(), "{command}")
    }

    pub fn new_game(&mut self) -> io::Result<()> {
        self.send("ucinewgame")?;
        self.send("isready")?;

        while self.read_line()?.trim() != "readyok" {}

        Ok(())
    }

    pub fn search(&mut self, go: &str, mut on_info: impl FnMut(&str)) -> io::Result<String> {
        self.send(go)?;

        loop {
            let line = self.read_line()?;
            let mut words = line.split_whitespace();
            match words.next() {
                // Forward infos to the callback
                Some("info") => on_info(line.trim_end()),
                Some("bestmove") => {
                    return words
                        .next()
                        .map(str::to_owned)
                        .ok_or_else(|| io::Error::other("missing bestmove"));
                }
                _ => {}
            }
        }
    }

    pub fn quit(mut self) -> io::Result<()> {
        self.send("quit")?;
        self.child.stdin.take();

        // this drains stdout so the engine can finish writing before we wait.
        io::copy(&mut self.output, &mut io::sink())?;

        let status = self.child.wait()?;
        if !status.success() {
            return Err(io::Error::other(format!("engine exited with {status}")));
        }

        Ok(())
    }

    fn read_line(&mut self) -> io::Result<String> {
        let mut line = String::new();
        self.output.read_line(&mut line)?;

        Ok(line)
    }
}

impl Drop for ExternalEngineRunner {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
