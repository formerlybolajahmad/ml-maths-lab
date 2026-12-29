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

    /// Multiplies a (ROW x COL) matrix by a (COL x OTHER_COL) matrix, which gives a (ROW x OTHER_COL) matrix.
    pub fn matrix_product<const OTHER_COL: usize>(
        &self,
        other: &Matrix<F, OTHER_COL, COL>,
    ) -> Result<Matrix<F, OTHER_COL, ROW>, &'static str> {
        if self.cols() != other.rows() {
            return Err("Matrix A columns must match Matrix B rows for multiplication");
        }

        let mut result_data = [Vector::<F, OTHER_COL>::zero(); ROW];
        for i in 0..ROW {
            for j in 0..OTHER_COL {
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

        Ok(self.leading_determinant(ROW))
    }

    /// Determinant of the top-left `size` x `size` block.
    /// A minor is one row and one column smaller, but the Matrix type can't shrink,
    /// so `size` says how much of it is in use.
    fn leading_determinant(&self, size: usize) -> F {
        if size == 1 {
            return self.data[0].data[0];
        }

        // For 2x2 matrix
        if size == 2 {
            let a = self.data[0].data[0];
            let b = self.data[0].data[1];
            let c = self.data[1].data[0];
            let d = self.data[1].data[1];
            return a * d - b * c;
        }

        // for larger matrix, we use Laplace expansion (recursive method)
        // We use Row-expansion for the first row (row 0)
        let mut det = F::zero();
        for j in 0..size {
            let mut minor_data = [Vector::<F, COL>::zero(); ROW];
            for i in 1..size {
                let mut minor_row = Vector::<F, COL>::zero();
                let mut col_index = 0;
                for k in 0..size {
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
            det = det + sign * self.data[0].data[j] * minor_matrix.leading_determinant(size - 1);
        }
        det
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

    #[test]
    fn from_fn_fills_the_matrix_row_by_row() {
        let matrix = Matrix::<f64, 3, 2>::from_fn((3, 2), |index| index as f64);

        assert_eq!(matrix.data[0].data, [0.0, 1.0, 2.0]);
        assert_eq!(matrix.data[1].data, [3.0, 4.0, 5.0]);
    }

    #[test]
    fn rectangular_add_subtract_and_scale_work_on_every_entry() {
        let left = Matrix::<f64, 3, 2>::new([
            Vector::new([1.0, 2.0, 3.0]),
            Vector::new([4.0, 5.0, 6.0]),
        ]);
        let right = Matrix::<f64, 3, 2>::new([
            Vector::new([10.0, 20.0, 30.0]),
            Vector::new([40.0, 50.0, 60.0]),
        ]);

        let sum = left.add_matrix(&right).unwrap();
        assert_eq!(sum.data[0].data, [11.0, 22.0, 33.0]);
        assert_eq!(sum.data[1].data, [44.0, 55.0, 66.0]);

        let difference = right.subtract_matrix(&left).unwrap();
        assert_eq!(difference.data[0].data, [9.0, 18.0, 27.0]);
        assert_eq!(difference.data[1].data, [36.0, 45.0, 54.0]);

        let scaled = left.scale(-2.0);
        assert_eq!(scaled.data[0].data, [-2.0, -4.0, -6.0]);
        assert_eq!(scaled.data[1].data, [-8.0, -10.0, -12.0]);
    }

    #[test]
    fn matrix_product_keeps_the_order_of_multiplication() {
        let a = Matrix::<f64, 3, 3>::new([
            Vector::new([1.0, 2.0, 0.0]),
            Vector::new([0.0, 1.0, 3.0]),
            Vector::new([2.0, 0.0, 1.0]),
        ]);
        let b = Matrix::<f64, 3, 3>::new([
            Vector::new([1.0, 0.0, 2.0]),
            Vector::new([0.0, 3.0, 1.0]),
            Vector::new([1.0, 1.0, 0.0]),
        ]);

        let ab = a.matrix_product(&b).unwrap();
        assert_eq!(ab.data[0].data, [1.0, 6.0, 4.0]);
        assert_eq!(ab.data[1].data, [3.0, 6.0, 1.0]);
        assert_eq!(ab.data[2].data, [3.0, 1.0, 4.0]);
        assert_ne!(ab, b.matrix_product(&a).unwrap());
    }

    #[test]
    fn determinant_rejects_a_matrix_that_is_not_square() {
        let matrix = Matrix::<f64, 3, 2>::from_fn((3, 2), |index| index as f64);

        assert!(matrix.determinant().is_err());
    }

    #[test]
    fn determinant_of_larger_matrices_matches_hand_calculation() {
        let three_by_three = Matrix::<f64, 3, 3>::new([
            Vector::new([2.0, -1.0, 3.0]),
            Vector::new([0.0, 4.0, 1.0]),
            Vector::new([5.0, 2.0, -2.0]),
        ]);
        // 2(-8 - 2) + 1(0 - 5) + 3(0 - 20) = -85
        assert_eq!(three_by_three.determinant(), Ok(-85.0));

        let four_by_four = Matrix::<f64, 4, 4>::new([
            Vector::new([1.0, 2.0, 0.0, 1.0]),
            Vector::new([0.0, 3.0, 1.0, 0.0]),
            Vector::new([2.0, 0.0, 1.0, 4.0]),
            Vector::new([1.0, 1.0, 0.0, 2.0]),
        ]);
        assert_eq!(four_by_four.determinant(), Ok(5.0));
    }

    #[test]
    fn determinant_of_a_single_entry_is_that_entry() {
        let matrix = Matrix::<f64, 1, 1>::new([Vector::new([-7.0])]);

        assert_eq!(matrix.determinant(), Ok(-7.0));
    }

    #[test]
    fn determinant_is_zero_when_rows_depend_on_each_other() {
        // The third row is twice the second minus the first
        let matrix = Matrix::<f64, 3, 3>::new([
            Vector::new([1.0, 2.0, 3.0]),
            Vector::new([4.0, 5.0, 6.0]),
            Vector::new([7.0, 8.0, 9.0]),
        ]);

        assert_eq!(matrix.determinant(), Ok(0.0));
    }

    #[test]
    fn rectangular_matrix_product_matches_hand_calculation() {
        let a = Matrix::<f64, 3, 2>::new([
            Vector::new([1.0, 2.0, 3.0]),
            Vector::new([4.0, 5.0, 6.0]),
        ]);
        let b = Matrix::<f64, 2, 3>::new([
            Vector::new([7.0, 8.0]),
            Vector::new([9.0, 10.0]),
            Vector::new([11.0, 12.0]),
        ]);

        // (2 x 3) times (3 x 2) gives 2 x 2
        let ab = a.matrix_product(&b).unwrap();
        assert_eq!(ab.shape(), (2, 2));
        assert_eq!(ab.data[0].data, [58.0, 64.0]);
        assert_eq!(ab.data[1].data, [139.0, 154.0]);

        // (3 x 2) times (2 x 3) gives 3 x 3
        let ba = b.matrix_product(&a).unwrap();
        assert_eq!(ba.shape(), (3, 3));
        assert_eq!(ba.data[0].data, [39.0, 54.0, 69.0]);
        assert_eq!(ba.data[1].data, [49.0, 68.0, 87.0]);
        assert_eq!(ba.data[2].data, [59.0, 82.0, 105.0]);
    }
}
