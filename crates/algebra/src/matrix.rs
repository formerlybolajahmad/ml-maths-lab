/// Implements a Matrix as an M x N array of Vectors.
/// We can solve a system of Vectors using a Matrix, where each Vector is a column of the Matrix.
use crate::Vector;
use numerics::{FloatLayout};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matrix<F: FloatLayout + Sized, const COL: usize, const ROW: usize> {
    data: [Vector<F, COL>; ROW],
    _phantom: std::marker::PhantomData<F>,
}

impl<F, const COL: usize, const ROW: usize> Matrix<F, COL, ROW>
where
    F: FloatLayout + Sized,
{
    pub fn new(data: [Vector<F, COL>; ROW]) -> Self {
        Self {
            data,
            _phantom: std::marker::PhantomData,
        }
    }

    pub fn from_fn(dimension: (usize, usize), f: impl Fn(usize) -> F) -> Self {
        assert!(
            dimension.0 <= COL && dimension.1 <= ROW,
            "Dimension exceeds the maximum size of the Matrix."
        );

        Self {
            data: std::array::from_fn(|row| {
                Vector::new(std::array::from_fn(|col| f(row * COL + col)))
            }),
            _phantom: std::marker::PhantomData,
        }
    }

    pub fn ijth(&self, row: usize, col: usize) -> Option<&F> {
        self.data.get(row).and_then(|vector| vector.get(col))
    }

    pub fn get(&self, row: usize) -> Option<&Vector<F, COL>> {
        self.data.get(row)
    }

    pub fn set(&mut self, row: usize, col: usize, value: F) -> Result<(), &'static str> {
        if row >= ROW || col >= COL {
            return Err("Index out of bounds");
        }
        if let Some(vector) = self.data.get_mut(row) {
            vector.data[col] = value;
            Ok(())
        } else {
            Err("Row not found")
        }
    }

    pub fn shape(&self) -> (usize, usize) {
        (ROW, COL)
    }

    pub fn rows(&self) -> usize {
        ROW
    }

    pub fn cols(&self) -> usize {
        COL
    }

    pub fn add_matrix(&self, other: &Self) -> Result<Self, &'static str> {
        if self.shape() != other.shape() {
            return Err("Matrices must have the same shape for addition");
        }

        let mut result_data = [Vector::<F, COL>::zero(); ROW];
        for i in 0..ROW {
            result_data[i] = self.data[i].add_vector(&other.data[i]);
        }

        Ok(Self::new(result_data))
    }

    pub fn subtract_matrix(&self, other: &Self) -> Result<Self, &'static str> {
        if self.shape() != other.shape() {
            return Err("Matrices must have the same shape for subtraction");
        }

        let mut result_data = [Vector::<F, COL>::zero(); ROW];
        for i in 0..ROW {
            result_data[i] = self.data[i].subtract_vector(&other.data[i]);
        }

        Ok(Self::new(result_data))
    }

    pub fn scale(&self, scalar: F) -> Self {
        let mut result_data = [Vector::<F, COL>::zero(); ROW];
        for i in 0..ROW {
            result_data[i] = self.data[i].scale(scalar);
        }

        Self::new(result_data)
    }

    pub fn transpose(&self) -> Matrix<F, ROW, COL> {
        let mut transposed_data = [Vector::<F, ROW>::zero(); COL];
        for i in 0..ROW {
            for j in 0..COL {
                transposed_data[j].data[i] = self.data[i].data[j];
            }
        }
        Matrix::new(transposed_data)
    }

    pub fn matrix_vector_product(&self, vector: Vector<F, COL>) -> Result<Vector<F, ROW>, &'static str> {
        if self.cols() != vector.dimension() {
            return Err("Matrix columns must match vector dimension for multiplication");
        }

        let mut result_data = [F::zero(); ROW];
        for i in 0..ROW {
            result_data[i] = self.data[i].dot_product(&vector);
        }

        Ok(Vector::new(result_data))
    }

    pub fn matrix_product(&self, other: &Matrix<F, COL, ROW>) -> Result<Matrix<F, COL, ROW>, &'static str> {
        if self.cols() != other.rows() {
            return Err("Matrix A columns must match Matrix B rows for multiplication");
        }

        let mut result_data = [Vector::<F, COL>::zero(); ROW];
        for i in 0..ROW {
            for j in 0..COL {
                let mut sum = F::zero();
                for k in 0..COL {
                    sum = sum + self.data[i].data[k] * other.data[k].data[j];
                }
                result_data[i].data[j] = sum;
            }
        }

        Ok(Matrix::new(result_data))
    }

    pub fn determinant(&self) -> Result<F, &'static str> {
        if ROW != COL {
            return Err("Determinant is only defined for square matrices");
        }

        // For 2x2 matrix
        if ROW == 2 {
            let a = self.data[0].data[0];
            let b = self.data[0].data[1];
            let c = self.data[1].data[0];
            let d = self.data[1].data[1];
            return Ok(a * d - b * c);
        }

        // for larger matrix, we use Laplace expansion (recursive method)
        // We use Row-expansion for the first row (row 0)
        let mut det = F::zero();
        for j in 0..COL {
            let mut minor_data = [Vector::<F, COL>::zero(); ROW];
            for i in 1..ROW {
                let mut minor_row = Vector::<F, COL>::zero();
                let mut col_index = 0;
                for k in 0..COL {
                    if k == j {
                        continue;
                    }
                    minor_row.data[col_index] = self.data[i].data[k];
                    col_index += 1;
                }
                minor_data[i - 1] = minor_row;
            }
            let minor_matrix = Matrix::<F, COL, ROW>::new(minor_data);
            let sign = if j % 2 == 0 { F::one() } else { -F::one() };
            det = det + sign * self.data[0].data[j] * minor_matrix.determinant()?;
        }
        Ok(det)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_shape_reports_rows_and_columns() {
        let matrix = Matrix::<f32, 3, 2>::new([
            Vector::new([1.0, 2.0, 3.0]),
            Vector::new([4.0, 5.0, 6.0]),
        ]);

        assert_eq!(matrix.shape(), (2, 3));
        assert_eq!(matrix.rows(), 2);
        assert_eq!(matrix.cols(), 3);
    }

    #[test]
    #[should_panic(expected = "Vector size must be greater than zero.")]
    fn empty_shapes_have_zero_dimensions() {
        let no_rows = Matrix::<f32, 3, 0>::new([]);
        assert_eq!(no_rows.shape(), (0, 3));

        let no_columns = Matrix::<f32, 0, 2>::new([Vector::new([]), Vector::new([])]);
        assert_eq!(no_columns.shape(), (2, 0));

        let empty = Matrix::<f32, 0, 0>::new([]);
        assert_eq!(empty.shape(), (0, 0));
    }

    #[test]
    fn index_queries_and_updates_reject_out_of_bounds() {
        let mut matrix = Matrix::<f32, 2, 2>::new([
            Vector::new([1.0, 2.0]),
            Vector::new([3.0, 4.0]),
        ]);

        assert_eq!(matrix.ijth(0, 0), Some(&1.0));
        assert!(matrix.ijth(2, 0).is_none());
        assert!(matrix.ijth(0, 2).is_none());
        assert!(matrix.get(2).is_none());

        assert_eq!(matrix.set(2, 0, 9.0), Err("Index out of bounds"));
        assert_eq!(matrix.set(0, 2, 9.0), Err("Index out of bounds"));
    }

    #[test]
    fn storage_is_consistent_across_reads_updates_and_transpose() {
        let mut matrix = Matrix::<f32, 3, 2>::new([
            Vector::new([1.0, 2.0, 3.0]),
            Vector::new([4.0, 5.0, 6.0]),
        ]);

        assert_eq!(matrix.set(1, 2, 7.0), Ok(()));
        assert_eq!(matrix.ijth(1, 2), Some(&7.0));
        assert_eq!(matrix.get(1).unwrap().data, [4.0, 5.0, 7.0]);

        let transposed = matrix.transpose();
        assert_eq!(transposed.shape(), (3, 2));
        assert_eq!(transposed.ijth(0, 0), Some(&1.0));
        assert_eq!(transposed.ijth(0, 1), Some(&4.0));
        assert_eq!(transposed.ijth(2, 1), Some(&7.0));
    }

    #[test]
    fn storage_lengths_match_declared_dimensions() {
        let matrix = Matrix::<f32, 3, 2>::new([
            Vector::new([1.0, 2.0, 3.0]),
            Vector::new([4.0, 5.0, 6.0]),
        ]);

        assert_eq!(matrix.data.len(), matrix.rows());
        assert!(matrix.data.iter().all(|row| row.data.len() == matrix.cols()));
        assert_eq!(matrix.data.iter().map(|row| row.data.len()).sum::<usize>(), 6);
        assert_eq!(matrix.rows() * matrix.cols(), 6);
    }

    #[test]
    fn rectangular_bounds_do_not_confuse_rows_and_columns() {
        let mut matrix = Matrix::<f32, 3, 2>::new([
            Vector::new([1.0, 2.0, 3.0]),
            Vector::new([4.0, 5.0, 6.0]),
        ]);

        assert_eq!(matrix.ijth(1, 2), Some(&6.0));
        assert_eq!(matrix.set(1, 2, 9.0), Ok(()));
        assert_eq!(matrix.ijth(1, 2), Some(&9.0));
        assert_eq!(matrix.ijth(2, 1), None); // row index is out of range
        assert_eq!(matrix.ijth(1, 3), None); // column index is out of range
        assert_eq!(matrix.set(2, 1, 0.0), Err("Index out of bounds"));
        assert_eq!(matrix.set(1, 3, 0.0), Err("Index out of bounds"));
    }

    #[test]
    fn rectangular_transpose_twice_restores_original_matrix() {
        let matrix = Matrix::<f64, 3, 2>::new([
            Vector::new([1.0, 2.0, 3.0]),
            Vector::new([4.0, 5.0, 6.0]),
        ]);

        assert_eq!(matrix.transpose().transpose(), matrix);
    }

    #[test]
    fn rectangular_matrix_vector_product_matches_hand_calculation() {
        let matrix = Matrix::<f64, 3, 2>::new([
            Vector::new([1.0, 2.0, 3.0]),
            Vector::new([4.0, 5.0, 6.0]),
        ]);
        let product = matrix
            .matrix_vector_product(Vector::new([2.0, -1.0, 3.0]))
            .unwrap();

        assert_eq!(product.data, [9.0, 21.0]);
    }

    #[test]
    fn basis_vectors_map_to_matrix_columns() {
        let matrix = Matrix::<f64, 3, 2>::new([
            Vector::new([1.0, 2.0, 3.0]),
            Vector::new([4.0, 5.0, 6.0]),
        ]);

        assert_eq!(
            matrix.matrix_vector_product(Vector::new([1.0, 0.0, 0.0])).unwrap().data,
            [1.0, 4.0]
        );
        assert_eq!(
            matrix.matrix_vector_product(Vector::new([0.0, 1.0, 0.0])).unwrap().data,
            [2.0, 5.0]
        );
        assert_eq!(
            matrix.matrix_vector_product(Vector::new([0.0, 0.0, 1.0])).unwrap().data,
            [3.0, 6.0]
        );
    }

    #[test]
    fn square_product_matches_hand_calculation_and_identity_property() {
        let matrix = Matrix::<f64, 2, 2>::new([
            Vector::new([1.0, 2.0]),
            Vector::new([3.0, 4.0]),
        ]);
        let identity = Matrix::<f64, 2, 2>::new([
            Vector::new([1.0, 0.0]),
            Vector::new([0.0, 1.0]),
        ]);
        let product = matrix
            .matrix_product(&Matrix::<f64, 2, 2>::new([
                Vector::new([5.0, 6.0]),
                Vector::new([7.0, 8.0]),
            ]))
            .unwrap();

        assert_eq!(product.data[0].data, [19.0, 22.0]);
        assert_eq!(product.data[1].data, [43.0, 50.0]);
        assert_eq!(matrix.matrix_product(&identity).unwrap(), matrix);
        assert_eq!(identity.matrix_product(&matrix).unwrap(), matrix);
    }

    #[test]
    fn singular_and_ill_conditioned_two_by_two_determinants() {
        let singular = Matrix::<f64, 2, 2>::new([
            Vector::new([1.0, 2.0]),
            Vector::new([2.0, 4.0]),
        ]);
        assert_eq!(singular.determinant(), Ok(0.0));

        let delta = f64::EPSILON;
        let ill_conditioned = Matrix::<f64, 2, 2>::new([
            Vector::new([1.0, 1.0]),
            Vector::new([1.0, 1.0 + delta]),
        ]);
        let determinant = ill_conditioned.determinant().unwrap();
        assert!(determinant > 0.0);
        assert!((determinant - delta).abs() <= delta * 0.5);
    }

    #[test]
    fn matrix_vector_product_has_small_residual_for_known_solution() {
        let matrix = Matrix::<f64, 2, 2>::new([
            Vector::new([3.0, 1.0]),
            Vector::new([1.0, 2.0]),
        ]);
        let known_solution = Vector::new([2.0, -1.0]);
        let right_hand_side = [5.0, 0.0];
        let computed = matrix.matrix_vector_product(known_solution).unwrap();

        for (actual, expected) in computed.data.iter().zip(right_hand_side.iter()) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}

