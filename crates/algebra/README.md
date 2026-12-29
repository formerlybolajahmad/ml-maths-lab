# Numerical Representation

Numbers are the most important aspect of Computer Science, seeing as every piece of information stored to a machine is mostly represented in `bits`. In the field of Machine Learning, many of the results, optimization and data handling is done on lists of _numbers_. Truly vital in Computer Science (and also Maths) that there are multiple types of, depending on the use-cases. Numbers are infinite and literally end nowhere, except with an approximation to **Infinity**, represented as `∞`. 

## Types of Numbers

1. Natural Numbers, `ℕ`: are always positive and can be really counted, starting from 1 up until somewhere. It might be a little weird but 0 (at least bot always) and Infinity do not count as Natural numbers which makes it seem like Natural numbers end at some point. In programming languages like Rust, Natural numbers are represented as *u8, u16, u32, u64, u128* and each of these representation include their own upper boundaries for the Natural number, but Rust includes 0 as a Natural number (programming languages mostly do).
2. Integer Numbers, `ℤ`: are the closest to the Natural numbers, they're mostly similar except that they also include the negative counterparts. We're discussing numbers downwards from -1, -2, -3 ..., includes 0 and then the Natural numbers as defined above. This implies that all Natural numbers are also Integers, but the negatives Integers do not count as Natural numbers.
3. Real Numbers, `ℝ`: are technically any Numbers, if we look at the underlying meaning of it. They include Integers and mostly refer to the sppecial types of numbers grouped into;
   1. Rational: meaning they can hold a real ration or fraction. Also, when the fractions are represented, they either divide cleanly or form a clean pattern. Examples includes, 1, -0.25 (`-1/4`), 0.3333333 (1/3) e.t.c
   2. Irrational: do not have a clean representation and divided, they form a pattern that mostly never ends. In many Mathematics, the results of Irrational numbers are mostly approximated like π (3.14159...), \(\sqrt{2}\) (1.41421...) and many more. Eventually, you'd have to give up representing these numbers and settle for an approximation. In maths, this is referred to as rounding.
4. Complex Numbers: of the form `a + bi` where `a` and `b` are usually `ℝ` and `i` is \(\sqrt{-1}\). These numbers are imaginary which splits the Complex number into Real and Imaginary parts.

## Floating Point Representation

Computers have a fixed amount of space for numbers (storing or representations). Some `ℝ` fit in that space exactly, many do not, so computers store the closest value they can. Floating point is the standard way of doing this.

### Why some numbers cannot be stored exactly

Real numbers include rational and irrational numbers. Irrational numbers have digits that go on forever without settling into a repeating pattern. Some rational numbers go on forever too, but with a pattern. Divide 1 by 3 and you get 0.33333..., and we know it is just the 3 repeating.

A computer cannot keep digits that never end. It approximates these numbers at certain points. Say you are woeking with seven significant figures. You keep 0.3333333 and drop the rest. I tried to represent `π` (commonly represented as 3.142), but its digits go on forever, in decimal and in binary. At some point, the machine has to stop and round to the nearest value it can store.

```mermaid
flowchart TD
    A["Real number"] --> B{"Do its digits end<br/>in the base we use?"}
    B -->|"Yes, and they fit"| C["Stored exactly<br/>0.5 is 0.1 in binary"]
    B -->|"No, they repeat"| D["Rational<br/>1/3 = 0.33333..."]
    B -->|"No, and no pattern"| E["Irrational<br/>pi = 3.14159..."]
    D --> F["Round to the<br/>nearest stored value"]
    E --> F
```

### Why not just store a fraction

Most decimal numbers can usually be represented as a fraction (0.3333 ~= 1/3) which is exact. But let's think through this, how would a computer store this fraction? It will have to keep the numerator and denominator, as eperate numbers. That means using 2 slots, or splitting one slot in half. If a computer stores in 32bits, the numerator and denominator get 16bits each. Negative numbers make it even tighter, because one of those bits now has to hold the sign. That cuts the largest numerator from 65,535 (this is already small on its own) to 32,767.

```mermaid
flowchart TD
    S["One 32-bit slot"] --> N["Numerator<br/>16 bits"]
    S --> D["Denominator<br/>16 bits"]
    N --> N1["Sign<br/>1 bit"]
    N --> N2["Value<br/>15 bits, up to 32,767"]
    D --> D1["Value<br/>16 bits, up to 65,535"]
```

So you are effectively reducing the range of numbers you can store. Machine learning, blockchain and cryptography often deal with very large numbers, so how we use that storage matters.

### The IEEE standard: Base and Precision

The standard used today is IEEE-754, from the Institute of Electrical and Electronice Engineers. Tow main values describe a floating point format:

- **Base** written as `β` (beta): the number system the digits are in.
- Precision, `p`: how many significant digits are kept.

The base starts from 2, with `β = 2`, you get a binary floating point, the standars computers use, since all data are already stored as *0s and 1s*

