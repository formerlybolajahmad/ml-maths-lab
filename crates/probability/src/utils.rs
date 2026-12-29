use numerics::{Float, FloatLayout};
use rand::prelude::*;
use rand_core::{Rng, SeedableRng};
use rand::rngs::StdRng;
use crate::Call;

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

        let chance = if step_rng.random_bool(0.5) {
            0.0
        } else { 
            1.0
        };

        let call: Call<T> = Call::new(busy, size, chance);

        calls.push(call);
    }

    calls
}