use numerics::Float;

fn main() {
    // let float_representation = Float::new(f32::from_bits(1));
    // println!("Float representation: {:?}", float_representation);

    let value: f32 = -1677.0;
    let float_representation = Float::new(value);
    println!("Float representation: {:?}", float_representation);

    let value: f32 = f32::from_bits(0x11100000);
    let float_representation = Float::new(value);
    println!("Float representation: {:?}", float_representation);

    let value: f32 = f32::from_bits(0x00) * 1.0;
    let float_representation = Float::new(value);
    println!("Float representation: {:?}", float_representation);
}
