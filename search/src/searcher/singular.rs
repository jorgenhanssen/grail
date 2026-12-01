use crate::scores::MATE_SCORE_BOUND;
use config::EngineConfig;
use cozy_chess::Move;
use utils::{FracPly, Node};

use crate::{
    stack::SingularSearch,
    transposition::{Bound, ProbeResult},
    utils::Bounds,
};

use super::Searcher;

/// Result of probing for singular extension or multi-cut.
#[derive(Default)]
pub struct SingularProbeResult {
    /// Extension to apply to the TT move (can be negative).
    pub extension: FracPly,
    /// If Some, prune the node and return this value.
    pub multi_cut: Option<i16>,
}

impl Searcher {
    /// Singular probe: evaluate TT move for extension or multi-cut prune.
    ///
    /// Based on Stockfish's restricted/modern singular extension logic.
    /// <https://www.chessprogramming.org/Singular_Extensions>
    /// <https://www.chessprogramming.org/Multi-Cut>
    #[allow(clippy::too_many_arguments)]
    pub fn probe_singular(
        &mut self,
        node: &Node,
        m: Move,
        tt: Option<ProbeResult>,
        depth: u8,
        ply: u8,
        singular_active: bool,
        beta: i16,
    ) -> SingularProbeResult {
        let mut result = SingularProbeResult::default();

        // Don't at root or if already in singular search
        if ply == 0 || singular_active {
            return result;
        }

        // Only probe a matching TT move with usable data.
        let tt = match tt {
            Some(t) => t,
            None => return result,
        };
        if !is_sufficient_singular_tt_entry(
            tt,
            m,
            depth,
            self.config.singular_min_depth,
            self.config.singular_depth_margin,
        ) {
            return result;
        }

        let singular_depth = (depth - 1) / 2;
        let margin = (i32::from(self.config.singular_beta_margin) * i32::from(depth) / 100).max(1);
        let singular_beta = (i32::from(tt.value) - margin).max(i32::from(i16::MIN) + 1) as i16;

        // Reduced null-window search excluding TT move.
        self.search_stack
            .current_mut(|n| n.singular = Some(SingularSearch { excluded: m }));
        let singular_value = self.search_node(
            node,
            singular_depth,
            ply,
            Bounds::null(singular_beta - 1),
            false,
        );
        self.search_stack.current_mut(|n| n.singular = None);

        if singular_value < singular_beta {
            let overshoot = ply.saturating_sub(self.root_depth);
            result.extension = singular_extension(
                singular_beta,
                singular_value,
                overshoot,
                node.is_capture(m),
                &self.config,
            );
            return result;
        }

        // Multi-cut pruning: if singular_beta already exceeds beta, multiple
        // moves are likely good enough to cause a cutoff and we can prune.
        // <https://www.chessprogramming.org/Multi-Cut>
        if singular_value >= beta && !node.is_pv() && singular_value.abs() < MATE_SCORE_BOUND {
            result.multi_cut = Some(singular_value);
            return result;
        }

        // Negative extension
        if tt.value >= beta || node.is_cut() {
            result.extension = FracPly(-self.config.negative_extension);
        }

        result
    }
}

/// Size the TT move's extension by how much the excluded moves score below singular beta.
fn singular_extension(
    beta: i16,
    value: i16,
    overshoot: u8,
    is_capture: bool,
    config: &EngineConfig,
) -> FracPly {
    // midpoint = at what score below beta is halfway to the max extension
    let midpoint = if is_capture {
        config.singular_extension_capture_midpoint
    } else {
        config.singular_extension_quiet_midpoint
    };

    let gap = beta.abs_diff(value) as f64;
    let max = config.singular_extension_max as f64;
    let base = (config.singular_extension_base as f64).min(max);

    // in math we trust
    let centiplies = base + (max - base) * gap / (gap + midpoint.max(1) as f64);

    // overshoot = how much extension we are in already.
    // At half_weight centiplies beyond that depth, halve the entire extension (including the base) towards 0.
    let half_weight = config.singular_extension_half_weight.max(1) as f64;
    let weight = half_weight / (half_weight + 100.0 * overshoot as f64);

    FracPly::from_centiplies((centiplies * weight) as i32)
}

fn is_sufficient_singular_tt_entry(
    tt: ProbeResult,
    m: Move,
    depth: u8,
    min_depth: u8,
    depth_margin: u8,
) -> bool {
    tt.best_move == Some(m)
        && depth >= min_depth
        && tt.depth + depth_margin >= depth
        && matches!(tt.bound, Bound::Lower | Bound::Exact)
        && tt.value.abs() < MATE_SCORE_BOUND
}
