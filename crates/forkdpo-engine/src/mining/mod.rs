use forkdpo_core::domain::{Continuation, MonteCarloEstimate, StatisticalConfidence};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct PreferenceSelectionConfig {
    pub min_samples: u64,
    pub max_samples: u64,
    pub min_value_gap: f64,
    pub posterior_threshold: f64,
    pub alpha_prior: f64,
    pub beta_prior: f64,
}

impl Default for PreferenceSelectionConfig {
    fn default() -> Self {
        Self {
            min_samples: 2,
            max_samples: 8,
            min_value_gap: 0.25,
            posterior_threshold: 0.80,
            alpha_prior: 1.0,
            beta_prior: 1.0,
        }
    }
}

/// Computes Monte Carlo action value V(a) = S(a) / N(a), excluding infrastructure failures from N(a).
pub fn estimate_action_value(
    candidate_id: Uuid,
    continuations: &[Continuation],
) -> MonteCarloEstimate {
    let mut successes = 0u64;
    let mut failures = 0u64;
    let mut infra_failures = 0u64;

    for c in continuations {
        if c.infra_failed {
            infra_failures += 1;
        } else if c.task_succeeded {
            successes += 1;
        } else {
            failures += 1;
        }
    }

    let valid_samples = successes + failures;
    let estimated_value = if valid_samples > 0 {
        successes as f64 / valid_samples as f64
    } else {
        0.0
    };

    MonteCarloEstimate {
        candidate_id,
        successes,
        failures,
        infra_failures,
        valid_samples,
        estimated_value,
    }
}

/// Evaluates whether `chosen` is statistically superior to `rejected` under a Beta-Binomial posterior.
/// Uses deterministic numerical integration over Beta(alpha, beta) densities.
pub fn evaluate_preference_pair(
    chosen: &MonteCarloEstimate,
    rejected: &MonteCarloEstimate,
    cfg: &PreferenceSelectionConfig,
) -> Option<StatisticalConfidence> {
    let min_samples_met =
        chosen.valid_samples >= cfg.min_samples && rejected.valid_samples >= cfg.min_samples;
    if !min_samples_met {
        return None;
    }

    let value_gap = chosen.estimated_value - rejected.estimated_value;
    if value_gap < cfg.min_value_gap {
        return None;
    }

    let prob = beta_binomial_prob_a_gt_b(
        cfg.alpha_prior + chosen.successes as f64,
        cfg.beta_prior + chosen.failures as f64,
        cfg.alpha_prior + rejected.successes as f64,
        cfg.beta_prior + rejected.failures as f64,
    );

    if prob < cfg.posterior_threshold {
        return None;
    }

    Some(StatisticalConfidence {
        method: "beta_binomial_quadrature".to_string(),
        alpha_prior: cfg.alpha_prior,
        beta_prior: cfg.beta_prior,
        posterior_prob_chosen_gt_rejected: prob,
        value_gap,
        min_samples_met,
    })
}

/// Computes P(X > Y) where X ~ Beta(a1, b1) and Y ~ Beta(a2, b2) via 200-point midpoint quadrature.
pub fn beta_binomial_prob_a_gt_b(a1: f64, b1: f64, a2: f64, b2: f64) -> f64 {
    const N: usize = 200;
    let h = 1.0 / (N as f64);

    // Compute unnormalized log-densities on grid for numerical stability
    let mut pdf1 = vec![0.0f64; N];
    let mut pdf2 = vec![0.0f64; N];
    let mut max1 = f64::NEG_INFINITY;
    let mut max2 = f64::NEG_INFINITY;

    for i in 0..N {
        let x = (i as f64 + 0.5) * h;
        let l1 = (a1 - 1.0) * x.ln() + (b1 - 1.0) * (1.0 - x).ln();
        let l2 = (a2 - 1.0) * x.ln() + (b2 - 1.0) * (1.0 - x).ln();
        pdf1[i] = l1;
        pdf2[i] = l2;
        if l1 > max1 {
            max1 = l1;
        }
        if l2 > max2 {
            max2 = l2;
        }
    }

    let mut sum1 = 0.0;
    let mut sum2 = 0.0;
    for i in 0..N {
        pdf1[i] = (pdf1[i] - max1).exp();
        pdf2[i] = (pdf2[i] - max2).exp();
        sum1 += pdf1[i];
        sum2 += pdf2[i];
    }
    for i in 0..N {
        pdf1[i] /= sum1;
        pdf2[i] /= sum2;
    }

    // P(X > Y) = sum_{i} pdf1[i] * sum_{j < i} pdf2[j] + 0.5 * sum_{i} pdf1[i] * pdf2[i]
    let mut cdf2_below = 0.0;
    let mut prob = 0.0;
    for i in 0..N {
        prob += pdf1[i] * (cdf2_below + 0.5 * pdf2[i]);
        cdf2_below += pdf2[i];
    }
    prob.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_insufficient_samples_or_uncertain_pairs() {
        let cfg = PreferenceSelectionConfig::default();
        let c1 = MonteCarloEstimate {
            candidate_id: Uuid::new_v4(),
            successes: 1,
            failures: 0,
            infra_failures: 0,
            valid_samples: 1,
            estimated_value: 1.0,
        };
        let c2 = MonteCarloEstimate {
            candidate_id: Uuid::new_v4(),
            successes: 0,
            failures: 1,
            infra_failures: 0,
            valid_samples: 1,
            estimated_value: 0.0,
        };
        assert!(evaluate_preference_pair(&c1, &c2, &cfg).is_none());
    }

    #[test]
    fn accepts_clear_winner_with_sufficient_samples() {
        let cfg = PreferenceSelectionConfig::default();
        let chosen = MonteCarloEstimate {
            candidate_id: Uuid::new_v4(),
            successes: 4,
            failures: 0,
            infra_failures: 0,
            valid_samples: 4,
            estimated_value: 1.0,
        };
        let rejected = MonteCarloEstimate {
            candidate_id: Uuid::new_v4(),
            successes: 0,
            failures: 4,
            infra_failures: 0,
            valid_samples: 4,
            estimated_value: 0.0,
        };
        let conf = evaluate_preference_pair(&chosen, &rejected, &cfg).expect("clear winner");
        assert!(conf.posterior_prob_chosen_gt_rejected > 0.95);
    }

    #[test]
    fn excludes_infra_failures_from_denominator() {
        let cid = Uuid::new_v4();
        let conts = vec![
            Continuation {
                id: Uuid::new_v4(),
                candidate_id: cid,
                branch_id: Uuid::new_v4(),
                run_id: Uuid::new_v4(),
                seed: 1,
                task_succeeded: true,
                infra_failed: false,
                failure_category: None,
                total_tokens: 10,
                latency_ms: 10,
                final_state_hash: None,
                created_at: chrono::Utc::now(),
            },
            Continuation {
                id: Uuid::new_v4(),
                candidate_id: cid,
                branch_id: Uuid::new_v4(),
                run_id: Uuid::new_v4(),
                seed: 2,
                task_succeeded: false,
                infra_failed: true,
                failure_category: None,
                total_tokens: 0,
                latency_ms: 10,
                final_state_hash: None,
                created_at: chrono::Utc::now(),
            },
        ];
        let est = estimate_action_value(cid, &conts);
        assert_eq!(est.valid_samples, 1);
        assert_eq!(est.infra_failures, 1);
        assert_eq!(est.estimated_value, 1.0);
    }
}
