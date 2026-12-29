/// Implements the logic for expressing Vectors in a generic way. This is the core of the algebra crate

/// Defines a Vector as a list of data
/// a single vector can be expressed as: ax1 + bx2 + cx3 + ... where a, b, c are scalars/coefficients and x (xi are variables) are vectors
/// In code this could be represented as [a, b, c], ignoring the vector components.
use numerics::{FloatLayout};

pub mod matrix;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vector<F: FloatLayout + Sized, const SIZE: usize> {
    data: [F; SIZE],
}

impl<F, const SIZE: usize> Vector<F, SIZE> 
where F: FloatLayout + Sized {
    pub fn new(data: [F; SIZE]) -> Self {
        assert!(SIZE > 0, "Vector size must be greater than zero.");
        assert!(data.len() == SIZE, "Data length must match the specified size of the vector.");
        Self { data }
    }

    pub fn from_fn(dimension: usize, f: impl Fn(usize) -> F) -> Self {
        assert!(dimension <= SIZE, "Dimension exceeds the maximum size of the vector.");
        
        Self { data: std::array::from_fn(f) }
    }

    pub fn data(&self) -> [F; SIZE] {
        self.data
    }

    pub fn get(&self, index: usize) -> Option<&F> {
        self.data.get(index)
    }

    pub fn dimension(&self) -> usize {
        SIZE
    }

    pub fn basis(index: usize) -> [F; SIZE] {
        let index = if index >= SIZE { SIZE - 1 } else { index };
        let mut basis = Self::zero().data;
        basis[index] = F::one();
        basis
    }

    pub fn zero() -> Self {
        Self { data: [F::zero(); SIZE] }
    }

    pub fn one() -> Self {
        Self { data: [F::one(); SIZE] }
    }

    pub fn dot_product(&self, other: &Self) -> F {
        assert!(self.dimension() == other.dimension(), "Vectors should have the same dimension for dot product.");
        self.data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| *a * *b)
            .sum()
    }

    pub fn sum(&self) -> F {
        self.data.iter().copied().sum()
    }

    pub fn add_vector(&self, other: &Self) -> Self {
        assert!(self.dimension() == other.dimension(), "Vectors should have the same dimension for addition.");
        let mut result = Self::zero();
        for i in 0..SIZE {
            result.data[i] = self.data[i] + other.data[i];
        }
        result
    }

    pub fn subtract_vector(&self, other: &Self) -> Self {
        assert!(self.dimension() == other.dimension(), "Vectors should have the same dimension for subtraction.");
        let mut result = Self::zero();
        for i in 0..SIZE {
            result.data[i] = self.data[i] - other.data[i];
        }
        result
    }

    pub fn scale(&self, scalar: F) -> Self {
        let mut result = Self::zero();
        for i in 0..SIZE {
            result.data[i] = self.data[i] * scalar;
        }
        result
    }

    pub fn negate(&self) -> Self {
        self.scale(-F::one())
    }

    pub fn l1_norm(&self) -> F {
        self.data.iter().map(|i| i.abs()).sum()
    }
    pub fn norm(&self) -> F {
        let sum_of_squares: F = self.data.iter().map(|x| *x * *x).sum();
        sum_of_squares.sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::Vector;

    #[test]
    fn new_preserves_data_and_reports_dimension() {
        let vector = Vector::<f32, 4>::new([1.0, 2.0, 3.0, 4.0]);

        assert_eq!(vector.dimension(), 4);
        assert_eq!(vector, Vector::new([1.0, 2.0, 3.0, 4.0]));
    }

    #[test]
    fn zero_returns_zero_vector() {
        let vector = Vector::<f32, 3>::zero();

        assert_eq!(vector, Vector::new([0.0, 0.0, 0.0]));
    }

    #[test]
    fn vector_can_be_constructed_from_a_function() {
        let vector = Vector::<f64, 5>::from_fn(5, |i| ((i as f64).powf(2.0)) + (2.0 * i as f64));

        assert_eq!(vector, Vector::new([0.0, 3.0, 8.0, 15.0, 24.0]));
    }

    #[test]
    fn basis_returns_the_requested_unit_vector() {
        assert_eq!(Vector::<f64, 4>::basis(0), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(Vector::<f64, 4>::basis(2), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(Vector::<f64, 4>::basis(3), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn basis_clamps_an_out_of_range_index_to_the_last_dimension() {
        assert_eq!(Vector::<f32, 4>::basis(99), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn dot_product_sums_componentwise_products() {
        let left = Vector::new([1.0, 2.0, 3.0]);
        let right = Vector::new([4.0, 5.0, 6.0]);

        assert_eq!(left.dot_product(&right), 32.0);
    }

    #[test]
    fn sum_adds_all_components() {
        let vector = Vector::new([1.5, -2.0, 3.25]);

        assert_eq!(vector.sum(), 2.75);
    }

    #[test]
    fn add_vector_sums_componentwise() {
        let left = Vector::new([1.0, 2.0, 3.0]);
        let right = Vector::new([4.0, 5.0, 6.0]);

        assert_eq!(left.add_vector(&right), Vector::new([5.0, 7.0, 9.0]));
    }

    #[test]
    fn subtract_vector_subtracts_componentwise() {
        let left = Vector::new([7.0, 5.0, 3.0]);
        let right = Vector::new([1.0, 2.0, 4.0]);

        assert_eq!(left.subtract_vector(&right), Vector::new([6.0, 3.0, -1.0]));
    }

    #[test]
    fn scale_multiplies_every_component() {
        let vector = Vector::new([1.0, -2.0, 0.5]);

        assert_eq!(vector.scale(3.0), Vector::new([3.0, -6.0, 1.5]));
        assert_eq!(vector.scale(0.0), Vector::<f32, 3>::zero());
    }

    #[test]
    fn negate_reverses_every_component() {
        let vector = Vector::new([1.0, -2.0, 0.0]);

        assert_eq!(vector.negate(), Vector::new([-1.0, 2.0, 0.0]));
    }

    #[test]
    fn norm_returns_the_euclidean_length() {
        let vector = Vector::new([3.0, 4.0]);

        assert_eq!(vector.norm(), 5.0);
        assert_eq!(Vector::<f64, 3>::zero().norm(), 0.0);
    }

    #[test]
    fn dot_and_operations_support_single_component_vectors() {
        let vector = Vector::new([4.0]);

        assert_eq!(vector.dot_product(&Vector::new([2.0])), 8.0);
        assert_eq!(vector.sum(), 4.0);
        assert_eq!(vector.scale(-1.0), Vector::new([-4.0]));
    }

    #[test]
    fn one_returns_a_vector_of_ones() {
        assert_eq!(Vector::<f64, 3>::one(), Vector::new([1.0, 1.0, 1.0]));
    }

    #[test]
    fn l1_norm_sums_absolute_values() {
        assert_eq!(Vector::new([3.0, -4.0, 0.5]).l1_norm(), 7.5);
        assert_eq!(Vector::<f64, 3>::zero().l1_norm(), 0.0);
    }
}
