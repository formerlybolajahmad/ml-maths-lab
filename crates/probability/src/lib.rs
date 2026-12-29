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

