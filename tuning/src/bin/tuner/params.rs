use std::path::Path;

use config::EngineConfig;
use rand::RngExt;
use serde::Deserialize;

use crate::args::Sampling;
use crate::matcher::Score;

/// The tunable specification for a single parameter.
#[derive(Debug, Clone, Deserialize)]
pub struct Tunable {
    /// How far from the current value we can sample.
    pub range: i64,

    /// The minimum value the parameter can be nudged to.
    pub min: i64,

    /// The maximum value the parameter can be nudged to.
    pub max: i64,
}

impl Tunable {
    fn validate(&self, value: f64) -> Result<(), String> {
        if self.range <= 0 {
            return Err("range must be > 0".into());
        }
        if self.min >= self.max {
            return Err(format!("min ({}) must be < max ({})", self.min, self.max));
        }
        if !(self.min as f64..=self.max as f64).contains(&value) {
            return Err(format!(
                "default value ({value}) outside [{}, {}]",
                self.min, self.max
            ));
        }
        Ok(())
    }

    fn sample_value(&self, current: i64, sampling: Sampling) -> i64 {
        let min = (current - self.range).max(self.min);
        let max = (current + self.range).min(self.max);

        match sampling {
            Sampling::Uniform => rand::random_range(min..=max),
            Sampling::Gaussian => gaussian_range(min, max, current, self.range),
        }
    }
}

/// A tunable parameter with its current value.
#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub value: f64,
    pub tuning: Tunable,
}

impl Param {
    fn rounded_value(&self) -> i64 {
        self.value.round() as i64
    }

    fn clamp(&self, value: f64) -> f64 {
        value.clamp(self.tuning.min as f64, self.tuning.max as f64)
    }
}

/// A config we play against the current settings on one opening.
pub struct Sample {
    pub config: EngineConfig,

    /// Score over both games.
    pub score: Score,

    /// How much we changed each parameter.
    deltas: Vec<f64>,
}

/// Tunable parameters
#[derive(Clone)]
pub struct Parameters {
    params: Vec<Param>,
}

impl Parameters {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let table: toml::Table = toml::from_str(&text).map_err(|e| e.to_string())?;

        if table.is_empty() {
            return Err("params file is empty".into());
        }

        let defaults = serde_json::to_value(EngineConfig::default()).unwrap();
        let mut params = Vec::new();

        for (name, value) in table {
            let tuning: Tunable = value
                .try_into()
                .map_err(|e| format!("param '{name}': {e}"))?;

            let default = defaults[&name]
                .as_i64()
                .ok_or_else(|| format!("'{name}' is not an EngineConfig field"))?
                as f64;

            tuning
                .validate(default)
                .map_err(|e| format!("param '{name}': {e}"))?;

            params.push(Param {
                name,
                value: default,
                tuning,
            });
        }

        Ok(Self { params })
    }

    pub fn params(&self) -> &[Param] {
        &self.params
    }

    pub fn iter(&self) -> impl Iterator<Item = &Param> {
        self.params.iter()
    }

    pub fn to_config(&self) -> EngineConfig {
        let mut config = serde_json::to_value(EngineConfig::default()).unwrap();

        for param in &self.params {
            config[&param.name] = param.rounded_value().into();
        }

        serde_json::from_value(config).unwrap()
    }

    pub fn sample(&self, sampling: Sampling) -> Sample {
        let mut config = serde_json::to_value(EngineConfig::default()).unwrap();
        let mut deltas = Vec::with_capacity(self.params.len());

        loop {
            deltas.clear();

            for param in &self.params {
                let current = param.rounded_value();
                let value = param.tuning.sample_value(current, sampling);

                config[&param.name] = value.into();
                deltas.push((value - current) as f64);
            }

            // No point playing the same config against itself.
            if deltas.iter().any(|&delta| delta != 0.0) {
                break;
            }
        }

        Sample {
            config: serde_json::from_value(config).unwrap(),
            score: Score::default(),
            deltas,
        }
    }

    /// Nudge the parameters once we've played all the samples.
    pub fn update(&mut self, samples: &[Sample], gain: f64) {
        for (i, param) in self.params.iter_mut().enumerate() {
            let mut direction = 0.0;
            for sample in samples {
                // A 1-1 score shouldn't move the parameters.
                let result = sample.score.points() - 1.0;
                direction += result * sample.deltas[i];
            }

            let change = gain * direction / samples.len() as f64;
            param.value = param.clamp(param.value + change);
        }
    }
}

fn gaussian_range(min: i64, max: i64, current: i64, range: i64) -> i64 {
    let mut rng = rand::rng();
    let sigma = range as f64 / 2.0;

    // The further we get from the current value, the more likely we are to try again.
    loop {
        let value = rng.random_range(min..=max);
        let distance = (value - current) as f64 / sigma;
        let chance = (-0.5 * distance * distance).exp();

        if rng.random_bool(chance) {
            return value;
        }
    }
}
