use algebra::{Vector, matrix::Matrix};
use probability::{prob::sigmoid, *};

fn main() {
    const COUNT: usize = 10;
    let calls = utils::generate_seeded_calls::<f32>(COUNT, 6);

    let mut matrices = Vec::new();
    // Convert each Call into a Vector
    for call in calls {
        let call_vec = call.into_vector();
        matrices.push(call_vec);
    }

    let weights = Vector::new(WEIGHTS);

    let matrices: [_; COUNT] = matrices.try_into().expect("expected 3 call vectors");

    let scores = probability::prob::score(Matrix::new(
        matrices
    ), weights, BIAS);
    println!("The calculated score: {:?}", scores);

    let sigmoid = sigmoid(scores);
    println!("Estimated signoid, {:?}", sigmoid);
}
