use numerics::{Float, FloatLayout};
use rand::prelude::*;
use rand_core::{Rng, SeedableRng};
use rand::rngs::StdRng;
use crate::{BIAS, Call, WEIGHTS};

pub fn generate_seeded_calls<T: FloatLayout>(count: usize, seed: usize) -> Vec<Call<T>> {
 // Generate the SeedableRng
    let mut master_rng = StdRng::seed_from_u64(seed as u64);
    
    let mut calls = Vec::with_capacity(count);
    
    for i in 0..count {
        let iter_seed = master_rng.random();
        let mut step_rng = StdRng::seed_from_u64(iter_seed);
        // Generate random size & busy values
        let busy = step_rng.random_range(-200..200) as f32 / 100.0;
        let size = step_rng.random_range(-200..200) as f32 / 100.0;

        // score = w1x1 + w2x2 + BIAS
        let score = WEIGHTS[0] * busy + WEIGHTS[1] * size + BIAS;
        let chance = 1.0 / (1.0 + f64::from(-score).exp());
        let chance = if step_rng.random_bool(chance) {
            1.0
        } else { 
            0.0
        };

        let call: Call<T> = Call::new(busy, size, chance);

        calls.push(call);
    }

    calls
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BIAS, WEIGHTS};

    fn values(calls: &[Call<f32>]) -> Vec<(f32, f32, f32)> {
        calls.iter().map(|call| (call.busy, call.size, call.chance)).collect()
    }

    #[test]
    fn generates_the_requested_number_of_calls() {
        assert_eq!(generate_seeded_calls::<f32>(0, 6).len(), 0);
        assert_eq!(generate_seeded_calls::<f32>(1_000, 6).len(), 1_000);
    }

    #[test]
    fn the_same_seed_gives_the_same_calls() {
        let first = generate_seeded_calls::<f32>(1_000, 6);
        let second = generate_seeded_calls::<f32>(1_000, 6);

        assert_eq!(values(&first), values(&second));
    }

    #[test]
    fn different_seeds_give_different_calls() {
        let first = generate_seeded_calls::<f32>(1_000, 6);
        let second = generate_seeded_calls::<f32>(1_000, 7);

        assert_ne!(values(&first), values(&second));
    }

    #[test]
    fn busy_and_size_cover_the_range_from_minus_two_to_two() {
        let calls = generate_seeded_calls::<f32>(10_000, 6);

        let inputs: [fn(&Call<f32>) -> f32; 2] = [|call| call.busy, |call| call.size];
        for input in inputs {
            let smallest = calls.iter().map(input).fold(f32::INFINITY, f32::min);
            let largest = calls.iter().map(input).fold(f32::NEG_INFINITY, f32::max);

            assert!((-2.0..-1.9).contains(&smallest), "smallest was {smallest}");
            assert!((1.9..=2.0).contains(&largest), "largest was {largest}");
        }
    }

    #[test]
    fn every_result_is_zero_or_one_and_both_happen() {
        let calls = generate_seeded_calls::<f32>(1_000, 6);

        assert!(calls.iter().all(|call| call.chance == 0.0 || call.chance == 1.0));
        assert!(calls.iter().any(|call| call.chance == 0.0));
        assert!(calls.iter().any(|call| call.chance == 1.0));
    }

    /// The results must follow the secret weights, or training has nothing to learn.
    /// Among calls whose real chance of failure is about 90%, about 90% should be stored as 1.
    #[test]
    fn results_follow_the_chance_given_by_the_secret_weights() {
        const GROUPS: usize = 5;
        let mut chance_total = [0.0f64; GROUPS];
        let mut failures = [0.0f64; GROUPS];
        let mut calls_in_group = [0.0f64; GROUPS];

        for call in generate_seeded_calls::<f32>(20_000, 6) {
            let score = WEIGHTS[0] * call.busy + WEIGHTS[1] * call.size + BIAS;
            let chance = 1.0 / (1.0 + f64::from(-score).exp());
            let group = ((chance * GROUPS as f64) as usize).min(GROUPS - 1);

            chance_total[group] += chance;
            failures[group] += f64::from(call.chance);
            calls_in_group[group] += 1.0;
        }

        for group in 0..GROUPS {
            let expected = chance_total[group] / calls_in_group[group];
            let actual = failures[group] / calls_in_group[group];
            assert!(
                (actual - expected).abs() < 0.05,
                "calls with a {:.0}% chance of failure failed {:.0}% of the time",
                expected * 100.0,
                actual * 100.0
            );
        }
    }
}
