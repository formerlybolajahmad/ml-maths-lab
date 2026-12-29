use algebra::Vector;
use numerics::{FloatLayout};

pub mod utils;

#[derive(Default,Debug)]
pub struct Call<T: FloatLayout> {
    pub busy: f32,
    pub size: f32,
    // Probability of success, 0 <= chance <= 1
    chance: f32,
    _marker: std::marker::PhantomData<T>,
}

// The weights a re defined as (busy_weight, size_weight)
pub const WEIGHTS: [f32; 2] = [1.5, -1.0];
pub const BIAS: f32 = 1.0;
pub const EULER_NUMBER: f32 = 2.71828;

impl<T: FloatLayout> Call<T> {
    pub fn new(busy: f32, size: f32, chance: f32) -> Self {
        assert!(chance >= 0.0 && chance <= 1.0, "Chance must be a probability");

        Self {
            busy, size, chance,
            _marker: std::marker::PhantomData,
        }
    }

    pub fn into_vector(&self) -> Vector<f32, 2> {
        Vector::<f32, 2>::new([self.busy, self.size])
    }
}

pub mod prob {
    use std::fmt::{Debug};

    use algebra::{Vector, matrix::Matrix};
    use numerics::FloatLayout;

use crate::EULER_NUMBER;

    // Given a matrix of calls * inputs, and a Vector of weights (with inputs rows)
    // we can then estimate the score of each Call using `z = wx + b`
    pub fn score<F: FloatLayout + Debug, const C: usize, const R: usize>(inputs: Matrix<F, C, R>, weights: Vector<F, C>, bias: F) -> Vector<F, R> {
        let mut scores = Vec::new();
        // let bias = Vector::<F, C>::one().scale(bias);
        let rows = inputs.rows();
        for i in 0..rows {
            let input = inputs.get(i).expect("Row should exist");
            let z = (input.dot_product(&weights)) + bias;
            scores.push(z);
        }
        let vectors: [F; R] = scores.try_into().expect("expected `R` call vectors");

        Vector::new(vectors)
    }

    pub fn sigmoid<F: FloatLayout + Debug, const R: usize>(scores: Vector<F, R>) -> Vector<f32, R> {
        let vec_dimension = scores.dimension();
        let mut chances = Vec::new();
        for i in 0..vec_dimension {
            let variable = scores.get(i).expect("Must have a value");
            let denominator = 1.0 + EULER_NUMBER.powf(-(*variable).to_f32());
            chances.push(1.0 / denominator);
        }
        let chances: [f32; R] = chances.try_into().expect("expected `R` call vectors");

        Vector::<f32, R>::new(chances)
    }
}

#[cfg(test)]
mod tests {
    use super::prob::{score, sigmoid};
    use super::*;
    use algebra::matrix::Matrix;

    // Expected values are worked out from z = w · x + b and 1 / (1 + e^-z),
    // not copied from what the code prints.
    const TOLERANCE: f32 = 1e-5;

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < TOLERANCE,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn score_is_weights_dot_inputs_plus_bias_for_each_call() {
        // Each row is one call: [busy, size]
        let calls = Matrix::<f64, 2, 4>::new([
            Vector::new([1.0, 0.5]),
            Vector::new([-1.0, 1.0]),
            Vector::new([0.0, 1.0]),
            Vector::new([2.0, -1.0]),
        ]);

        let scores = score(calls, Vector::new([1.5, -1.0]), 1.0);

        assert_eq!(scores.data(), [2.0, -1.5, 0.0, 5.0]);
    }

    #[test]
    fn score_equals_the_bias_when_inputs_or_weights_are_zero() {
        let zero_inputs = Matrix::<f64, 2, 2>::new([Vector::zero(), Vector::zero()]);
        assert_eq!(score(zero_inputs, Vector::new([1.5, -1.0]), 0.25).data(), [0.25, 0.25]);

        let calls = Matrix::<f64, 2, 2>::new([
            Vector::new([1.0, 2.0]),
            Vector::new([-2.0, 0.5]),
        ]);
        assert_eq!(score(calls, Vector::zero(), 0.25).data(), [0.25, 0.25]);
    }

    #[test]
    fn score_supports_more_than_two_inputs() {
        let call = Matrix::<f64, 3, 1>::new([Vector::new([1.0, 2.0, 3.0])]);

        // 2*1 - 1*2 + 0.5*3 + 1 = 2.5
        assert_eq!(score(call, Vector::new([2.0, -1.0, 0.5]), 1.0).data(), [2.5]);
    }

    #[test]
    fn sigmoid_of_zero_is_one_half() {
        assert_eq!(sigmoid(Vector::new([0.0f32])).data(), [0.5]);
    }

    #[test]
    fn sigmoid_matches_known_values_and_keeps_their_order() {
        let chances = sigmoid(Vector::new([2.0f32, -1.5, 5.0, -5.0])).data();

        let expected = [0.880_797, 0.182_426, 0.993_307, 0.006_693];
        for (actual, expected) in chances.into_iter().zip(expected) {
            assert_close(actual, expected);
        }
    }

    #[test]
    fn sigmoid_accepts_f64_scores() {
        assert_close(sigmoid(Vector::new([2.0f64])).data()[0], 0.880_797);
    }

    #[test]
    fn sigmoid_of_opposite_scores_adds_up_to_one() {
        for z in [0.1f32, 1.0, 2.5, 6.0] {
            let [positive, negative] = sigmoid(Vector::new([z, -z])).data();
            assert_close(positive + negative, 1.0);
        }
    }

    #[test]
    fn sigmoid_increases_with_the_score() {
        let chances = sigmoid(Vector::new([-8.0f32, -3.0, -0.5, 0.0, 0.5, 3.0, 8.0])).data();

        assert!(chances.windows(2).all(|pair| pair[0] < pair[1]), "{chances:?}");
    }

    #[test]
    fn sigmoid_stays_a_probability_for_extreme_scores() {
        let chances = sigmoid(Vector::new([-1000.0f32, -40.0, 40.0, 1000.0])).data();

        // A NaN would fail this check too.
        assert!(chances.iter().all(|chance| (0.0..=1.0).contains(chance)), "{chances:?}");
        assert_close(chances[0], 0.0);
        assert_close(chances[3], 1.0);
    }

    #[test]
    fn call_becomes_a_vector_in_busy_then_size_order() {
        let call = Call::<f32>::new(1.25, -0.5, 1.0);

        // The order must match WEIGHTS: (busy_weight, size_weight)
        assert_eq!(call.into_vector().data(), [1.25, -0.5]);
    }

    #[test]
    fn call_accepts_both_ends_of_the_probability_range() {
        assert_eq!(Call::<f32>::new(0.0, 0.0, 0.0).chance, 0.0);
        assert_eq!(Call::<f32>::new(0.0, 0.0, 1.0).chance, 1.0);
    }

    #[test]
    #[should_panic(expected = "Chance must be a probability")]
    fn call_rejects_a_chance_above_one() {
        Call::<f32>::new(0.0, 0.0, 1.1);
    }

    #[test]
    #[should_panic(expected = "Chance must be a probability")]
    fn call_rejects_a_negative_chance() {
        Call::<f32>::new(0.0, 0.0, -0.1);
    }

    #[test]
    #[should_panic(expected = "Chance must be a probability")]
    fn call_rejects_a_chance_that_is_not_a_number() {
        Call::<f32>::new(0.0, 0.0, f32::NAN);
    }
}
