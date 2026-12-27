use algebra::Vector;

fn main() {
    let vector = Vector::<f32, 4>::new([2.0, 6.5, 1.0, 3.0]);
    println!("Vector: {:?}", vector);
    println!("Dimension: {}", vector.dimension());

    let basis_0 = Vector::<f32, 4>::basis(4);
    println!("Basis vector at index 0: {:?}", basis_0);

    let a = Vector::<f64, 4>::new([1.0, 2.0, 3.0, 4.0]);
    let b = Vector::<f64, 4>::new([5.0, 6.0, 7.0, 8.0]);
    let dot_product = a.dot_product(&b);
    println!("Dot product of {:?} and {:?} is {:?}", a, b, dot_product);
}
