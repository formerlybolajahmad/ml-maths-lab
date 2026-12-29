use std::{iter::Sum, ops::{Add, Mul, Neg, Sub}};

/// Naturally a language like Rust allows users to use floating-point
/// through the types `f32` and `f64`.
///
/// For many ML algorithms, these types are sufficient.
/// `f32` is referenced as single precision and `f64` as double precision.
///
/// This crate provides low-level code implementations for how these are laid out in memory and how they can be manipulated.

#[derive(Debug, Default, PartialEq, Eq, Clone, Copy, PartialOrd, Ord)]
enum UnrealFloat {
    #[default]
    Zero,
    NaN,
    Infinity,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
enum FloatClass {
    #[default]
    Normal,
    Subnormal,
    Unreal(UnrealFloat),
}

pub trait FloatLayout: Copy + Sized + Sum + PartialOrd + Neg<Output = Self> + Sub<Output = Self> + Add<Output = Self> + Mul<Output = Self> + Default {
    // The total number of bits used to represent the floating-point number
    const TOTAL_BITS: usize;
    // The number of bits used to represent the exponent
    // f32 uses 8 bits for the exponent, while f64 uses 11 bits
    const EXPONENT_BITS: u8;
    // pretty much what's left after removing the sign bit and exponent bits
    const MANTISSA_BITS: usize;
    // The bias is calculated as 2^(k-1) - 1, where k is the number of exponent bits
    // Represents the offset applied to the exponent to allow for both positive and negative exponents
    // For an exponent value ±k, the Biased exponent would be k + BIAS
    const BIAS: i32 = (1 << (Self::EXPONENT_BITS - 1)) - 1;

    fn to_u128_bits(&self) -> u128;
    fn to_f32(&self) -> f32;
    fn zero() -> Self;
    fn one() -> Self;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self {
        if self < Self::zero() {
            -self
        } else {
            self
        }
    }
}

impl FloatLayout for f32 {
    const TOTAL_BITS: usize = 32;
    const EXPONENT_BITS: u8 = 8;
    const MANTISSA_BITS: usize = 23;

    fn to_u128_bits(&self) -> u128 {
        self.to_bits() as u128
    }

    fn one() -> Self {
        1.0
    }

    fn zero() -> Self {
        0.0
    }

    fn sqrt(self) -> Self {
        self.sqrt()
    }

    fn to_f32(&self) -> f32 {
        *self
    }
}

impl FloatLayout for f64 {
    const TOTAL_BITS: usize = 64;
    const EXPONENT_BITS: u8 = 11;
    const MANTISSA_BITS: usize = 52;

    fn to_u128_bits(&self) -> u128 {
        self.to_bits() as u128
    }

    fn zero() -> Self {
        0.0
    }

    fn one() -> Self {
        1.0
    }

    fn sqrt(self) -> Self {
        self.sqrt()
    }

    fn to_f32(&self) -> f32 {
        *self as f32
    }
}

#[derive(Default, Copy, Clone)]
pub struct Float<T: FloatLayout> {
    is_positive: bool,
    exponent: u32,
    mantissa: u64,
    class: FloatClass,
    _marker: std::marker::PhantomData<T>,
}

impl<T: FloatLayout> std::fmt::Debug for Float<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let is_positive = if self.is_positive { "True" } else { "False" };
        write!(
            f,
            "Float {{ is_positive: {}, exponent: {}, mantissa: {:b}, class: {:?} }}",
            is_positive, self.exponent, self.mantissa, self.class
        )
    }
}

impl<T: FloatLayout> Float<T> {
    pub fn new(value: T) -> Self {
        let bits = value.to_u128_bits();

        // compares the first bit to 0, and is positive for true
        let is_positive = (bits >> T::TOTAL_BITS - 1) == 0;
        let exp_mask = (1 << T::EXPONENT_BITS) - 1;
        let mantissa_mask = (1 << T::MANTISSA_BITS) - 1;

        let exponent = ((bits >> T::MANTISSA_BITS) & exp_mask) as u32;
        let mantissa = (bits & mantissa_mask) as u64;

        let class = if exponent == (exp_mask as u32) {
            if mantissa == 0 {
                FloatClass::Unreal(UnrealFloat::Infinity)
            } else {
                FloatClass::Unreal(UnrealFloat::NaN)
            }
        } else if exponent == 0 && mantissa == 0 {
            FloatClass::Unreal(UnrealFloat::Zero)
        } else if exponent == 0 {
            FloatClass::Subnormal
        } else {
            FloatClass::Normal
        };

        Float {
            is_positive,
            exponent,
            mantissa,
            class,
            _marker: std::marker::PhantomData,
        }
    }

    pub fn zero() -> Self {
        Float {
            is_positive: true,
            exponent: 0,
            mantissa: 0,
            class: FloatClass::Unreal(UnrealFloat::Zero),
            _marker: std::marker::PhantomData,
        }
    }

    pub fn one() -> Self {
        Float {
            is_positive: true,
            exponent: T::BIAS as u32,
            mantissa: 0,
            class: FloatClass::Normal,
            _marker: std::marker::PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_positive_and_negative_finite_values() {
        let positive = Float::new(42.5f32);
        assert_eq!(positive.is_positive, true);
        assert_eq!(positive.exponent, 132);
        assert_eq!(positive.class, FloatClass::Normal);

        let negative = Float::new(-42.5f64);
        assert_eq!(negative.is_positive, false);
        assert_eq!(negative.exponent, 1028);
        assert_eq!(negative.class, FloatClass::Normal);
    }

    #[test]
    fn identifies_signed_zero() {
        let positive = Float::new(0.0f32);
        assert_eq!(positive.is_positive, true);
        assert_eq!(positive.exponent, 0);
        assert_eq!(positive.mantissa, 0);
        assert_eq!(positive.class, FloatClass::Unreal(UnrealFloat::Zero));

        let negative = Float::new(-0.0f64);
        assert_eq!(negative.is_positive, false);
        assert_eq!(negative.exponent, 0);
        assert_eq!(negative.mantissa, 0);
        assert_eq!(negative.class, FloatClass::Unreal(UnrealFloat::Zero));
    }

    #[test]
    fn identifies_infinity_and_nan() {
        assert_eq!(
            Float::new(f32::INFINITY).class,
            FloatClass::Unreal(UnrealFloat::Infinity)
        );
        assert_eq!(
            Float::new(f64::NEG_INFINITY).class,
            FloatClass::Unreal(UnrealFloat::Infinity)
        );
        assert_eq!(
            Float::new(f32::NAN).class,
            FloatClass::Unreal(UnrealFloat::NaN)
        );
        assert_eq!(
            Float::new(f64::NAN).class,
            FloatClass::Unreal(UnrealFloat::NaN)
        );
    }

    #[test]
    fn preserves_subnormal_layout() {
        let smallest_f32 = Float::new(f32::from_bits(1));
        assert_eq!(smallest_f32.exponent, 0);
        assert_eq!(smallest_f32.mantissa, 1);
        assert_eq!(smallest_f32.class, FloatClass::Subnormal);

        let smallest_f64 = Float::new(f64::from_bits(1));
        assert_eq!(smallest_f64.exponent, 0);
        assert_eq!(smallest_f64.mantissa, 1);
        assert_eq!(smallest_f64.class, FloatClass::Subnormal);
    }

    #[test]
    fn handles_maximum_finite_values() {
        let f32_max = Float::new(f32::MAX);
        assert_eq!(f32_max.exponent, 0xff - 1);
        assert_eq!(f32_max.mantissa, (1u64 << 23) - 1);
        assert_eq!(f32_max.class, FloatClass::Normal);

        let f64_max = Float::new(f64::MAX);
        assert_eq!(f64_max.exponent, 0x7ff - 1);
        assert_eq!(f64_max.mantissa, (1u64 << 52) - 1);
        assert_eq!(f64_max.class, FloatClass::Normal);
    }

    #[test]
    fn layout_traits_return_their_native_bit_patterns() {
        assert_eq!(0.5f32.to_u128_bits(), 0x3f000000);
        assert_eq!(0.5f64.to_u128_bits(), 0x3fe0000000000000);
    }

    #[test]
    fn floating_point_precision_cliff() {
        let big: f32 = (1 << 24) as f32; // 2^24
        let bigger = big + 1.0;
        assert_eq!(bigger, big);

        let big: f64 = (1_u64 << 53) as f64; // 2^53
        let bigger = big + 1.0;
        assert_eq!(bigger, big);

        // Adding 2.0 crosses the 1-ULP gap and increments the mantissa by 1
        let bigger = big + 2.0;
        assert_ne!(bigger, big);
        assert_eq!(bigger.to_bits(), big.to_bits() + 1);
    }

    #[test]
    fn floating_point_non_associativity() {
        let a: f32 = 1e20;
        let b: f32 = -1e20;
        let c: f32 = 3.14;

        let result1 = (a + b) + c; // (1e20 - 1e20) + 3.14
        let result2 = a + (b + c); // 1e20 + (-1e20 + 3.14)

        assert_ne!(result1, result2);
    }

    #[test]
    fn floating_point_exhibit_catastrophic_cancellation() {
        let x = 1e15_f64;
        let unstable = (x + 1.0).sqrt() - x.sqrt();
        let stable = 1.0 / ((x + 1.0).sqrt() + x.sqrt());

        // Relative error exceeds 1% due to leading bits canceling out
        let rel_error = (stable - unstable).abs() / stable;
        assert!(rel_error > 0.01);
    }
}
