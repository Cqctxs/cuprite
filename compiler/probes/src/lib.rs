//! Ordinary Rust, written without annotations, that the driver inspects.
//! Candidates are shapes a first GPU version could plausibly accept;
//! rejections are shapes it must refuse. Nothing here knows about Cuprite.

#![feature(float_minimum_maximum, uint_carryless_mul)]

use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

// Candidates.

/// The design's first target: an independent in-place map.
pub fn transform(values: &mut [u32]) {
    for value in values {
        *value = (*value).wrapping_mul(3).wrapping_add(7);
    }
}

/// Same map through an explicit `iter_mut()`.
pub fn transform_iter_mut(values: &mut [u32]) {
    for value in values.iter_mut() {
        *value = value.wrapping_mul(3).wrapping_add(7);
    }
}

/// Several steps that compose into one map: `x * 15 + 33`.
pub fn affine_chain(values: &mut [u32]) {
    for value in values {
        *value = value
            .wrapping_mul(3)
            .wrapping_add(7)
            .wrapping_mul(5)
            .wrapping_sub(2);
    }
}

/// Plain operators: wrapping in release builds, panicking in debug ones.
pub fn plain_ops(values: &mut [u32]) {
    for value in values {
        *value = *value * 3 + 7;
    }
}

/// The element added to itself is still a map: `x * 2`.
pub fn double(values: &mut [u32]) {
    for value in values {
        *value = value.wrapping_add(*value);
    }
}

/// Overwrites every element: `x * 0 + 42`.
pub fn fill(values: &mut [u32]) {
    for value in values {
        *value = 42;
    }
}

/// The design's residency target: repeated calls to a visible helper.
pub fn repeat(values: &mut [u32], passes: u32) {
    for _ in 0..passes {
        transform(values);
    }
}

/// Two inputs and a separate output, through iterator adapters.
pub fn add_into(output: &mut [u32], a: &[u32], b: &[u32]) {
    for ((out, x), y) in output.iter_mut().zip(a).zip(b) {
        *out = x.wrapping_add(*y);
    }
}

/// Indexed loop: same map as `transform`, but with bounds checks in MIR.
#[allow(clippy::needless_range_loop)]
pub fn transform_indexed(values: &mut [u32]) {
    for i in 0..values.len() {
        values[i] = values[i].wrapping_mul(3).wrapping_add(7);
    }
}

pub fn range_prefix(values: &mut [u32], count: usize, input: &[u32]) {
    for i in 0..count {
        values[i] = input[i].wrapping_add(i as u32);
    }
}

#[allow(clippy::needless_range_loop)]
pub fn range_fixed(values: &mut [u32]) {
    for i in 0..4 {
        values[i] = values[i].rotate_left(3);
    }
}

#[allow(clippy::needless_range_loop)]
pub fn range_pairs(values: &mut [(u32, u32)], bias: u32) {
    for i in 0..values.len() {
        let j = i;
        if i % 2 == 0 {
            values[j].1 = values[i].0.wrapping_add(bias);
        }
    }
}

#[allow(clippy::needless_range_loop)]
pub fn range_carried(values: &mut [u32]) {
    let mut sum = 0u32;
    for i in 0..values.len() {
        sum = sum.wrapping_add(values[i]);
        values[i] = sum;
    }
}

#[allow(clippy::needless_range_loop)]
pub fn range_computed(values: &mut [u32], rows: usize, cols: usize) {
    for i in 0..rows * cols {
        values[i] = i as u32;
    }
}

#[allow(clippy::useless_conversion, clippy::while_let_loop)]
pub fn range_advanced(values: &mut [u32]) {
    let mut iter = (0..values.len()).into_iter();
    iter.start = 1;
    loop {
        match iter.next() {
            Some(i) => values[i] = i as u32,
            None => break,
        }
    }
}

pub fn range_scatter(values: &mut [u32]) {
    for i in 0..values.len() {
        values[i / 2] = i as u32;
    }
}

pub fn range_neighbor(values: &mut [u32]) {
    for i in 0..values.len() {
        values[i] = values[i.saturating_sub(1)];
    }
}

#[allow(clippy::needless_range_loop)]
pub fn range_changed(values: &mut [u32]) {
    for mut i in 0..values.len() {
        let index = &mut i;
        *index /= 2;
        values[i] = 42;
    }
}

#[allow(clippy::needless_range_loop)]
pub fn range_offset(values: &mut [u32]) {
    for i in 1..values.len() {
        values[i] = i as u32;
    }
}

/// Library-provided parallelism: the body is a closure Rayon calls.
pub fn transform_rayon(values: &mut [u32]) {
    values
        .par_iter_mut()
        .for_each(|value| *value = value.wrapping_mul(3).wrapping_add(7));
}

/// Reduction: excluded from the first version, kept to see its shape.
pub fn wrapping_sum(values: &[u32]) -> u32 {
    values.iter().fold(0, |sum, &value| sum.wrapping_add(value))
}

/// Reduction with an empty-input case.
pub fn minimum(values: &[u32]) -> Option<u32> {
    values.iter().copied().min()
}

/// Neighbor reads into a separate output: reads overlap, writes do not.
pub fn smooth(input: &[u32], output: &mut [u32]) {
    for (out, window) in output.iter_mut().zip(input.windows(3)) {
        *out = window[0] / 4 + window[1] / 2 + window[2] / 4;
    }
}

// Rejections.

/// Each element depends on the previous one.
pub fn prefix_sum(values: &mut [u32]) {
    for i in 1..values.len() {
        values[i] = values[i].wrapping_add(values[i - 1]);
    }
}

/// `+` panics on overflow in debug builds.
pub fn checked_increment(values: &mut [u32]) {
    for value in values {
        *value += 1;
    }
}

/// Division panics when `divisor` is zero.
pub fn divide(values: &mut [u32], divisor: u32) {
    for value in values {
        *value /= divisor;
    }
}

static CALLS: AtomicU32 = AtomicU32::new(0);

/// Hidden effect on shared state.
pub fn counted(values: &mut [u32]) {
    for value in values {
        CALLS.fetch_add(1, Ordering::Relaxed);
        *value = value.wrapping_add(1);
    }
}

/// The body cannot be seen at compile time.
pub fn apply(values: &mut [u32], f: fn(u32) -> u32) {
    for value in values {
        *value = f(*value);
    }
}

/// The element times itself, which the first, multiply-add rule refused.
pub fn square(values: &mut [u32]) {
    for value in values {
        *value = value.wrapping_mul(*value);
    }
}

/// A branch inside the loop, which the first rule refused.
pub fn clamp(values: &mut [u32]) {
    for value in values {
        if *value > 9 {
            *value = 9;
        }
    }
}

/// Division by the element panics when it is zero.
pub fn reciprocal(values: &mut [u32]) {
    for value in values {
        *value = 100 / *value;
    }
}

#[inline(never)]
fn triple(value: u32) -> u32 {
    value.wrapping_mul(3)
}

/// A call to a function the recognizer has no summary for.
pub fn with_helper(values: &mut [u32]) {
    for value in values {
        *value = triple(*value);
    }
}

/// A factor computed before the loop. A real map, but the first recognizer
/// only follows values computed inside the loop body.
pub fn outside_factor(values: &mut [u32]) {
    let factor = 3;
    for value in values {
        *value = value.wrapping_mul(factor);
    }
}

/// Two stores in one iteration still make one map: `(x + 1) * 2`.
pub fn two_stores(values: &mut [u32]) {
    for value in values {
        *value = value.wrapping_add(1);
        *value = value.wrapping_mul(2);
    }
}

// Shapes that look close to a map but are not one, to check that the
// recognizer refuses them.

/// Stops at the first zero, leaving the rest unchanged.
pub fn until_zero(values: &mut [u32]) {
    for value in values {
        if *value == 0 {
            break;
        }
        *value = value.wrapping_mul(3);
    }
}

/// Same map, through an iterator adapter the recognizer has no summary for.
pub fn reversed(values: &mut [u32]) {
    for value in values.iter_mut().rev() {
        *value = value.wrapping_mul(3);
    }
}

/// Two loops, which together are the map `x * 0 + 1`; the first recognizer
/// handles only one.
pub fn two_loops(values: &mut [u32]) {
    for value in values.iter_mut() {
        *value = value.wrapping_mul(0);
    }
    for value in values.iter_mut() {
        *value = value.wrapping_add(1);
    }
}

/// Each element depends on how many came before it.
pub fn numbered(values: &mut [u32]) {
    let mut count = 0u32;
    for value in values {
        *value = value.wrapping_add(count);
        count = count.wrapping_add(1);
    }
}

/// Looks like a map over its parameter, but iterates over an empty slice:
/// the caller's slice must stay unchanged.
#[allow(unused_assignments)]
pub fn reassigned(mut values: &mut [u32]) {
    values = &mut [];
    for value in values {
        *value = value.wrapping_add(1);
    }
}

// Repeated maps (M3): counted loops around calls to maps.

/// A fixed number of passes.
pub fn repeat_fixed(values: &mut [u32]) {
    for _ in 0..4 {
        transform(values);
    }
}

/// Two maps per pass, which compose into `x * 6 + 14`.
pub fn repeat_composed(values: &mut [u32], passes: u32) {
    for _ in 0..passes {
        transform(values);
        double(values);
    }
}

/// The pass number is bound but unused.
pub fn repeat_named(values: &mut [u32], passes: u32) {
    for _pass in 0..passes {
        affine_chain(values);
    }
}

/// Repeats a function that is not a map.
pub fn repeat_helper(values: &mut [u32], passes: u32) {
    for _ in 0..passes {
        with_helper(values);
    }
}

/// Runs one pass fewer than `passes`.
pub fn repeat_from_one(values: &mut [u32], passes: u32) {
    for _ in 1..passes {
        transform(values);
    }
}

/// The work depends on the pass number.
pub fn repeat_after_first(values: &mut [u32], passes: u32) {
    for pass in 0..passes {
        if pass > 0 {
            transform(values);
        }
    }
}

/// Changes the count before the loop.
#[allow(unused_assignments)]
pub fn repeat_reassigned(values: &mut [u32], mut passes: u32) {
    passes = 2;
    for _ in 0..passes {
        transform(values);
    }
}

/// Repeats a repeated map.
pub fn repeat_nested(values: &mut [u32], passes: u32) {
    for _ in 0..passes {
        repeat(values, 2);
    }
}

// General element code (code generation): other element types, scalar
// parameters, floats, branches, inner loops and library methods.

/// Floats and scalar parameters: a linear transform.
pub fn scale_offset(values: &mut [f32], scale: f32, offset: f32) {
    for value in values {
        *value = *value * scale + offset;
    }
}

/// A branch on a float comparison.
pub fn relu(values: &mut [f32]) {
    for value in values.iter_mut() {
        if *value < 0.0 {
            *value = 0.0;
        }
    }
}

/// `f64` library methods.
pub fn soft_root(values: &mut [f64]) {
    for value in values {
        *value = (value.abs() + 1.0).sqrt().min(1e6).floor();
    }
}

/// An inner `while` loop with a branch: steps to reach 1, capped.
/// Dividing by the constant 2 can't panic.
pub fn collatz_steps(values: &mut [u32]) {
    for value in values {
        let mut x = *value;
        let mut steps = 0u32;
        while x > 1 && steps < 500 {
            x = if x % 2 == 0 { x / 2 } else { x.wrapping_mul(3).wrapping_add(1) };
            steps = steps.wrapping_add(1);
        }
        *value = steps;
    }
}

/// Narrow signed elements, a signed division by a constant (which can't
/// overflow), and an `i32` parameter.
pub fn quantize(values: &mut [i16], step: i32) {
    for value in values {
        *value = ((*value as i32) / 4).wrapping_mul(step) as i16;
    }
}

/// Bytes, integer hashing and rotation.
pub fn hash_bytes(values: &mut [u8], seed: u32) {
    for value in values {
        let h = (*value as u32 ^ seed).wrapping_mul(0x9E37_79B1).rotate_left(5);
        *value = (h >> 24) as u8;
    }
}

/// A `match` on ranges.
pub fn levels(values: &mut [u8]) {
    for value in values {
        *value = match *value {
            0..=63 => 0,
            64..=127 => 85,
            128..=191 => 170,
            _ => 255,
        };
    }
}

/// 64-bit integers, a shift by a parameter, and a `usize` parameter.
pub fn mix_wide(values: &mut [i64], shift: u32, bias: usize) {
    for value in values {
        *value = value.wrapping_mul(-3).wrapping_shr(shift) ^ bias as i64;
    }
}

/// A map over floats that `repeat_damp` repeats.
pub fn damp(values: &mut [f32]) {
    for value in values {
        *value = *value * 0.5 + 0.25;
    }
}

/// A repeated map over floats.
pub fn repeat_damp(values: &mut [f32], passes: u32) {
    for _ in 0..passes {
        damp(values);
        relu(values);
    }
}

/// Float remainder has no exact GPU version yet.
pub fn float_rem(values: &mut [f32]) {
    for value in values {
        *value %= 2.5;
    }
}

/// Booleans can't be elements.
pub fn invert(values: &mut [bool]) {
    for value in values {
        *value = !*value;
    }
}

// Calls (code generation): helpers of this crate, generic functions, and
// vector math from `glam`, all inlined into the kernel.

/// Splits a word into its high and low halves: a helper returning a tuple.
fn halves(x: u32) -> (u16, u16) {
    ((x >> 16) as u16, x as u16)
}

/// Swaps the halves of each word, through a tuple-returning helper.
pub fn swap_halves(values: &mut [u32]) {
    for value in values {
        let (high, low) = halves(*value);
        *value = (u32::from(low) << 16) | u32::from(high);
    }
}

/// Adds to a float through a mutable reference.
fn bump(x: &mut f32, by: f32) {
    *x += by;
}

/// Passes the element's reference on to a helper, twice.
pub fn bump_twice(values: &mut [f32]) {
    for value in values {
        bump(value, 1.0);
        bump(value, 0.5);
    }
}

/// A generic helper, instantiated with `f32` and with `u64`.
fn twice<T: std::ops::Add<Output = T> + Copy>(x: T) -> T {
    x + x
}

pub fn generic_twice(values: &mut [f32]) {
    for value in values {
        *value = twice(*value) - 1.0;
    }
}

/// A method with `&self` on a struct built inside the loop.
struct Scale {
    factor: f64,
    offset: f64,
}

impl Scale {
    fn apply(&self, x: f64) -> f64 {
        x * self.factor + self.offset
    }
}

pub fn scaled(values: &mut [f64]) {
    for value in values {
        *value = Scale { factor: 2.5, offset: -1.0 }.apply(*value);
    }
}

/// Recursion can't be inlined.
fn halvings(x: u32) -> u32 {
    if x < 2 { 0 } else { halvings(x / 2).wrapping_add(1) }
}

pub fn count_halvings(values: &mut [u32]) {
    for value in values {
        *value = halvings(*value);
    }
}

/// `glam`: building a vector and taking its length.
pub fn vector_lengths(values: &mut [f32]) {
    for value in values {
        *value = glam::Vec3::new(*value, 1.0, -2.0).length();
    }
}

/// `glam`: normalizing, through operator traits and a method chain.
pub fn normalized_y(values: &mut [f32]) {
    for value in values {
        let v = glam::Vec3::new(*value, *value * 0.5, 1.0);
        *value = v.normalize().y;
    }
}

/// `glam`: a cross product, an associated constant, `+` and a dot product.
pub fn cross_dot(values: &mut [f32]) {
    for value in values {
        let a = glam::Vec3::new(*value, 2.0, -1.0);
        let b = glam::Vec3::Y;
        *value = a.cross(b).dot(a + b);
    }
}

// Held-out validation for calls: the same three computations with
// `ultraviolet`, written after the translator was finished, with no changes
// to it.

pub fn uv_lengths(values: &mut [f32]) {
    for value in values {
        *value = ultraviolet::Vec3::new(*value, 1.0, -2.0).mag();
    }
}

pub fn uv_normalized_y(values: &mut [f32]) {
    for value in values {
        let v = ultraviolet::Vec3::new(*value, *value * 0.5, 1.0);
        *value = v.normalized().y;
    }
}

pub fn uv_cross_dot(values: &mut [f32]) {
    for value in values {
        let a = ultraviolet::Vec3::new(*value, 2.0, -1.0);
        let b = ultraviolet::Vec3::new(0.0, 1.0, 0.0);
        *value = a.cross(b).dot(a + b);
    }
}

// Reading data (code generation): values computed before the loop,
// parameters of plain data, and read-only slices zipped with the slice.

/// Values computed before the loop from parameters.
pub fn normalize_range(values: &mut [f32], low: f32, high: f32) {
    let middle = (low + high) * 0.5;
    let span = high - low;
    for value in values {
        *value = (*value - middle) / span;
    }
}

/// A branch before the loop, on a `bool` parameter.
pub fn conditional_scale(values: &mut [f32], double: bool) {
    let factor = if double { 2.0 } else { 3.0 };
    for value in values {
        *value *= factor;
    }
}

/// Plain data, passed by reference and by value.
#[derive(Clone, Copy)]
pub struct Adjust {
    pub gain: f32,
    pub bias: f32,
    pub clamp: bool,
    pub limit: u8,
}

pub fn adjust(values: &mut [f32], settings: &Adjust) {
    for value in values {
        let x = *value * settings.gain + settings.bias;
        *value = if settings.clamp && x > f32::from(settings.limit) { f32::from(settings.limit) } else { x };
    }
}

pub fn adjust_by_value(values: &mut [f32], settings: Adjust, extra: (f64, i16)) {
    for value in values {
        *value = (f64::from(*value * settings.gain) * extra.0) as f32 + f32::from(extra.1);
    }
}

/// Two input slices zipped with the output.
pub fn add_pairs(output: &mut [u32], a: &[u32], b: &[u32]) {
    for ((out, x), y) in output.iter_mut().zip(a).zip(b) {
        *out = out.wrapping_add(x.wrapping_mul(*y));
    }
}

/// `y = a * x + y`, with `.iter()` on the input.
pub fn saxpy(y: &mut [f32], x: &[f32], a: f32) {
    for (yi, xi) in y.iter_mut().zip(x.iter()) {
        *yi += a * xi;
    }
}

/// The input first, and of another type than the output.
pub fn weighted(values: &mut [f64], weights: &[u8]) {
    for (weight, value) in weights.iter().zip(values.iter_mut()) {
        *value *= f64::from(*weight) / 255.0;
    }
}

/// An `sdfu` scene built before the loop, sampled along a line.
pub fn scene_distances(values: &mut [f32]) {
    use sdfu::SDF;
    let scene = sdfu::Sphere::new(1.0)
        .union_smooth(sdfu::Sphere::new(0.5).translate(glam::Vec3A::new(1.0, 0.0, 0.0)), 0.3)
        .subtract(sdfu::Box::new(glam::Vec3A::new(0.25, 2.0, 0.25)));
    for value in values {
        *value = scene.dist(glam::Vec3A::new(*value, 0.25, -0.5));
    }
}

/// A rounded box from parameters, through `sdfu`'s modifiers.
pub fn rounded_box(values: &mut [f32], size: f32, rounding: f32) {
    use sdfu::SDF;
    let scene = sdfu::Box::new(glam::Vec3A::splat(size)).round(rounding);
    for value in values {
        *value = scene.dist(glam::Vec3A::new(*value, *value * 0.5, 0.1));
    }
}

/// Indexing a slice needs a bounds check whose result depends on lengths
/// known only at run time.
pub fn lookup(values: &mut [u8], table: &[u8]) {
    for value in values {
        *value = table[*value as usize];
    }
}

/// SSE's square root of lane 0, which the kernel now translates.
#[cfg(target_arch = "x86_64")]
pub fn simd_roots(values: &mut [f32]) {
    use std::arch::x86_64::{_mm_cvtss_f32, _mm_set_ss, _mm_sqrt_ss};
    for value in values {
        // SAFETY: SSE is part of the x86_64 baseline.
        *value = unsafe { _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(*value))) };
    }
}

// Held-out validation for reading data: `palette`, written after the
// translator was finished, with no changes to it.

/// Mixes towards a colour built before the loop from parameters.
pub fn palette_mix(values: &mut [f32], red: f32, green: f32, blue: f32) {
    use palette::Mix;
    let base = palette::LinSrgb::new(0.2f32, 0.4, 0.6);
    let target = palette::LinSrgb::new(red, green, blue);
    for value in values {
        *value = base.mix(target, *value).green;
    }
}

/// Decodes sRGB to linear light.
pub fn palette_linear(values: &mut [f32]) {
    for value in values {
        *value = palette::Srgb::new(*value, 0.5, 0.25).into_linear().red;
    }
}

/// Converts to HSV and takes the saturation.
pub fn palette_saturation(values: &mut [f32]) {
    use palette::FromColor;
    for value in values {
        *value = palette::Hsv::from_color(palette::Srgb::new(*value, 0.3, 0.7)).saturation;
    }
}

/// Blends each element with a second slice's colours.
pub fn palette_blend(values: &mut [f32], others: &[f32]) {
    use palette::Mix;
    let tint = palette::LinSrgb::new(1.0f32, 0.5, 0.0);
    for (value, other) in values.iter_mut().zip(others) {
        *value = palette::LinSrgb::new(*value, *other, 0.5).mix(tint, 0.25).red;
    }
}

// Checks (error flag): code whose checks can fail at run time. The GPU
// makes the same checks; when one fails, the CPU runs the code and panics
// where it always would.

/// An index into a table that wraps around its length: a remainder by a
/// length that may be zero, then a bounds check.
pub fn lookup_wrapped(values: &mut [f32], table: &[f32]) {
    for value in values {
        let index = (value.abs() * 16.0) as usize % table.len();
        *value *= table[index];
    }
}

/// Division and remainder by a parameter: zero and `MIN / -1` panic.
pub fn div_mod(values: &mut [i32], divisor: i32) {
    for value in values {
        *value = *value / divisor + *value % divisor;
    }
}

/// `f32::clamp` asserts its bounds are in order.
pub fn clamp_range(values: &mut [f32], low: f32, high: f32) {
    for value in values {
        *value = value.clamp(low, high);
    }
}

/// `+=` on bytes overflows, and so panics, in debug builds.
pub fn add_bytes(values: &mut [u8], amount: u8) {
    for value in values {
        *value += amount;
    }
}

/// `*` on 64-bit integers: the widest overflow check.
pub fn square_wide(values: &mut [i64]) {
    for value in values {
        *value *= *value;
    }
}

/// An explicit assertion.
pub fn asserted_halves(values: &mut [u32]) {
    for value in values {
        assert!(*value % 2 == 0, "odd value {value}");
        *value /= 2;
    }
}

// Held-out validation for checks: `strength_reduce` and `num-integer`,
// written after the error flag was finished, with no changes to it.

/// A divisor reduced before the loop (which panics for zero), then used.
pub fn sr_divide(values: &mut [u32], divisor: u32) {
    let reduced = strength_reduce::StrengthReducedU32::new(divisor);
    for value in values {
        *value = *value / reduced;
    }
}

/// The same with 64-bit division and remainder.
pub fn sr_div_rem(values: &mut [u64], divisor: u64) {
    let reduced = strength_reduce::StrengthReducedU64::new(divisor);
    for value in values {
        *value = *value / reduced + *value % reduced;
    }
}

/// Floored division, which panics for a zero divisor.
pub fn ni_div_floor(values: &mut [i32], divisor: i32) {
    for value in values {
        *value = num_integer::div_floor(*value, divisor);
    }
}

/// Greatest common divisors, with a loop inside.
pub fn ni_gcd(values: &mut [u32], other: u32) {
    for value in values {
        *value = num_integer::gcd(*value, other);
    }
}

/// Integer square roots.
pub fn ni_sqrt(values: &mut [u64]) {
    for value in values {
        *value = num_integer::Roots::sqrt(value);
    }
}

// Closures (code generation): closure values built before the loop or in
// its body, capturing by reference, by value and mutably, called directly
// or passed to generic functions, through `Fn`, `FnMut` and `FnOnce`.

/// A closure built before the loop, capturing two parameters by reference.
pub fn closure_affine(values: &mut [f32], scale: f32, offset: f32) {
    let affine = |x: f32| x * scale + offset;
    for value in values {
        *value = affine(*value);
    }
}

/// A closure built in the loop body, capturing the element's reference.
pub fn closure_in_body(values: &mut [u32], step: u32) {
    for value in values {
        let plus_value = |x: u32| x.wrapping_add(*value);
        *value = plus_value(step) ^ plus_value(1);
    }
}

/// A closure of two arguments, whose order matters.
pub fn closure_pair(values: &mut [u32], other: u32) {
    let mix = |a: u32, b: u32| a.wrapping_mul(3) ^ b.rotate_left(5);
    for value in values {
        *value = mix(*value, other);
    }
}

/// An `FnMut` closure that changes a value it captured.
pub fn closure_counter(values: &mut [u32]) {
    for value in values {
        let mut total = 0u32;
        let mut add = |by: u32| total = total.wrapping_add(by).rotate_left(3);
        add(*value);
        add(7);
        *value = total;
    }
}

/// A closure that moves its captures in (`move`), a copy of the parameter.
pub fn closure_move(values: &mut [i32], bias: i32) {
    let shifted = move |x: i32| x.wrapping_sub(bias) >> 1;
    for value in values {
        *value = shifted(*value);
    }
}

fn apply_twice<F: Fn(f32) -> f32>(f: F, x: f32) -> f32 {
    f(f(x))
}

fn apply_once<F: FnOnce(u32) -> u32>(f: F, x: u32) -> u32 {
    f(x)
}

fn halve(x: f32) -> f32 {
    x * 0.5
}

/// Closures passed to generic functions: one through `Fn`, called twice,
/// and one through `FnOnce`, which rustc calls through a shim.
pub fn closure_generic(values: &mut [f32], add: f32) {
    for value in values {
        *value = apply_twice(|x| x + add, *value);
    }
}

pub fn closure_once(values: &mut [u32], mask: u32) {
    for value in values {
        *value = apply_once(|x| x & mask, *value).wrapping_mul(3);
    }
}

/// A function item passed where a closure is expected, called through
/// `Fn`: another rustc shim.
pub fn function_item(values: &mut [f32]) {
    for value in values {
        *value = apply_twice(halve, *value);
    }
}

/// A closure capturing a table, indexing it with a bounds check.
pub fn closure_table(values: &mut [u32], table: &[u32]) {
    let wrap = |i: u32| table[i as usize % table.len()];
    for value in values {
        *value = wrap(*value).wrapping_add(wrap(*value >> 8));
    }
}

// Iterator chains (code generation): `for_each`, where the loop is inside
// the library and the closure is the body, sequential and Rayon's.

/// `for_each` on the slice's `iter_mut()`.
pub fn each_affine(values: &mut [u32]) {
    values.iter_mut().for_each(|value| *value = value.wrapping_mul(5).wrapping_add(3));
}

/// `for_each` on a zip, the closure destructuring the pair.
pub fn each_saxpy(values: &mut [f32], x: &[f32], a: f32) {
    values.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

fn clamp_unit(value: &mut f32) {
    *value = value.clamp(0.0, 1.0);
}

/// `for_each` with a function instead of a closure.
pub fn each_function(values: &mut [f32]) {
    values.iter_mut().for_each(clamp_unit);
}

/// A value computed before `for_each`, moved into the closure.
pub fn each_setup(values: &mut [f64], scale: f64) {
    let factor = scale * 2.0 - 1.0;
    values.iter_mut().for_each(move |value| *value = *value * factor + 0.5);
}

/// Rayon's `zip` of two parallel slices.
pub fn par_saxpy(values: &mut [f32], x: &[f32], a: f32) {
    values.par_iter_mut().zip(x.par_iter()).for_each(|(y, x)| *y += a * x);
}

/// Refused: the closure counts across elements, so each element depends on
/// the ones before it.
pub fn each_counter(values: &mut [u32]) {
    let mut index = 0u32;
    values.iter_mut().for_each(|value| {
        *value = value.wrapping_add(index);
        index += 1;
    });
}

/// Refused: work after the `for_each`, which the GPU path would skip.
pub fn each_then_more(values: &mut [u32]) {
    values.iter_mut().for_each(|value| *value = value.wrapping_add(1));
    if let Some(first) = values.first_mut() {
        *first = 0;
    }
}

// Held-out validation for maps, calls, closures and checks: `half` and
// `libm`, written after closures and `for_each` were finished, with no
// changes to them, as a user of each crate would write them.

/// Rounds each value to half precision and back.
pub fn half_round_trip(values: &mut [f32]) {
    for value in values {
        *value = half::f16::from_f32(*value).to_f32();
    }
}

/// Encodes floats as half-precision bits.
pub fn half_encode(bits: &mut [u16], values: &[f32]) {
    for (bits, value) in bits.iter_mut().zip(values) {
        *bits = half::f16::from_f32(*value).to_bits();
    }
}

/// Decodes half-precision bits.
pub fn half_decode(values: &mut [f32], bits: &[u16]) {
    values.iter_mut().zip(bits).for_each(|(value, bits)| *value = half::f16::from_bits(*bits).to_f32());
}

/// Scales half-precision values stored as bits.
pub fn half_scale(bits: &mut [u16], scale: f32) {
    for bits in bits {
        let value = half::f16::from_bits(*bits).to_f32() * scale;
        *bits = half::f16::from_f32(value).to_bits();
    }
}

/// Rounds each value to bfloat16 and back.
pub fn bf16_round_trip(values: &mut [f32]) {
    for value in values {
        *value = half::bf16::from_f32(*value).to_f32();
    }
}

pub fn libm_sin(values: &mut [f32]) {
    for value in values {
        *value = libm::sinf(*value);
    }
}

pub fn libm_exp(values: &mut [f64]) {
    values.iter_mut().for_each(|value| *value = libm::exp(*value));
}

pub fn libm_pow(values: &mut [f32], exponent: f32) {
    for value in values {
        *value = libm::powf(*value, exponent);
    }
}

/// The angle of each point, with `values` holding the `y` coordinates.
pub fn libm_atan2(values: &mut [f32], x: &[f32]) {
    for (y, x) in values.iter_mut().zip(x) {
        *y = libm::atan2f(*y, *x);
    }
}

pub fn libm_cbrt(values: &mut [f64]) {
    for value in values {
        *value = libm::cbrt(*value);
    }
}

// Held-out round after the five census steps: audio samples (`dasp_sample`),
// hashing (`xxhash-rust`), 2D geometry (`kurbo`) and seeded random numbers
// (`oorandom`), by four more authors. Chosen and written before reading
// their source, from their public APIs, as a user of each would.

/// Converts 16-bit audio samples to floats.
pub fn dasp_to_float(out: &mut [f32], samples: &[i16]) {
    use dasp_sample::Sample;
    for (out, sample) in out.iter_mut().zip(samples) {
        *out = sample.to_sample::<f32>();
    }
}

/// Converts float audio samples to 16 bits.
pub fn dasp_to_i16(out: &mut [i16], samples: &[f32]) {
    use dasp_sample::Sample;
    for (out, sample) in out.iter_mut().zip(samples) {
        *out = sample.to_sample::<i16>();
    }
}

/// Applies a gain to 16-bit samples.
pub fn dasp_gain(samples: &mut [i16], gain: f32) {
    use dasp_sample::Sample;
    for sample in samples {
        *sample = sample.mul_amp(gain);
    }
}

/// Converts unsigned 8-bit samples to signed 16 bits.
pub fn dasp_u8_to_i16(out: &mut [i16], samples: &[u8]) {
    use dasp_sample::Sample;
    out.iter_mut().zip(samples).for_each(|(out, sample)| *out = sample.to_sample());
}

/// Hashes each key with XXH64.
pub fn xxh64_keys(hashes: &mut [u64], keys: &[u64], seed: u64) {
    for (hash, key) in hashes.iter_mut().zip(keys) {
        *hash = xxhash_rust::xxh64::xxh64(&key.to_le_bytes(), seed);
    }
}

/// Hashes each key with XXH3.
pub fn xxh3_keys(hashes: &mut [u64], keys: &[u64]) {
    for (hash, key) in hashes.iter_mut().zip(keys) {
        *hash = xxhash_rust::xxh3::xxh3_64(&key.to_le_bytes());
    }
}

/// Hashes each key with XXH32.
pub fn xxh32_keys(hashes: &mut [u32], keys: &[u32], seed: u32) {
    for (hash, key) in hashes.iter_mut().zip(keys) {
        *hash = xxhash_rust::xxh32::xxh32(&key.to_le_bytes(), seed);
    }
}

/// Points along a cubic Bézier curve, at the parameters in `xs`.
pub fn kurbo_cubic(xs: &mut [f64], ys: &mut [f64]) {
    use kurbo::ParamCurve;
    let curve = kurbo::CubicBez::new((0.0, 0.0), (1.0, 3.0), (4.0, -1.0), (5.0, 2.0));
    for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
        let point = curve.eval(*x);
        *x = point.x;
        *y = point.y;
    }
}

/// Transforms points by an affine map.
pub fn kurbo_affine(xs: &mut [f64], ys: &mut [f64]) {
    let transform = kurbo::Affine::new([2.0, 0.5, -1.0, 1.5, 3.0, -4.0]);
    for (x, y) in xs.iter_mut().zip(ys.iter_mut()) {
        let point = transform * kurbo::Point::new(*x, *y);
        *x = point.x;
        *y = point.y;
    }
}

/// Transforms points stored as `Point`s, as a user of `kurbo` would hold them.
pub fn kurbo_affine_points(points: &mut [kurbo::Point]) {
    let transform = kurbo::Affine::new([2.0, 0.5, -1.0, 1.5, 3.0, -4.0]);
    for point in points {
        *point = transform * *point;
    }
}

/// Moves each point a quarter of the way to a target.
pub fn kurbo_lerp_points(points: &mut [kurbo::Point]) {
    let target = kurbo::Point::new(10.0, -3.0);
    for point in points {
        *point = point.lerp(target, 0.25);
    }
}

/// The length of each vector.
pub fn kurbo_length(lengths: &mut [f64], ys: &[f64]) {
    for (length, y) in lengths.iter_mut().zip(ys) {
        *length = kurbo::Vec2::new(*length, *y).length();
    }
}

/// Marks the points inside a rectangle.
pub fn kurbo_inside(inside: &mut [u8], xs: &[f64], ys: &[f64]) {
    let rect = kurbo::Rect::new(-1.0, -2.0, 3.0, 4.0);
    for ((inside, x), y) in inside.iter_mut().zip(xs).zip(ys) {
        *inside = u8::from(rect.contains(kurbo::Point::new(*x, *y)));
    }
}

/// The fourth draw from a generator seeded by each value.
pub fn oorandom_draws(values: &mut [u32]) {
    for value in values {
        let mut rng = oorandom::Rand32::new(u64::from(*value));
        rng.rand_u32();
        rng.rand_u32();
        rng.rand_u32();
        *value = rng.rand_u32();
    }
}

/// A float in [0, 1) from a generator seeded by each value.
pub fn oorandom_float(out: &mut [f32], seeds: &[u64]) {
    for (out, seed) in out.iter_mut().zip(seeds) {
        *out = oorandom::Rand32::new(*seed).rand_float();
    }
}

/// A die roll from a generator seeded by each value.
pub fn oorandom_range(values: &mut [u32]) {
    for value in values {
        *value = oorandom::Rand32::new(u64::from(*value)).rand_range(1..7);
    }
}

/// A 64-bit draw from a 128-bit-seeded generator.
pub fn oorandom_64(values: &mut [u64]) {
    for value in values {
        *value = oorandom::Rand64::new(u128::from(*value) << 3 | 1).rand_u64();
    }
}

// Arrays and bit reinterpretation (code generation): arrays as parameters,
// locals and constants, indexed by constants and at run time, `[x; N]`,
// slice patterns, `to_bits`, `from_bits`, byte conversions and transmutes.

/// A polynomial whose coefficients are an array parameter, by Horner's
/// rule with a run-time index.
pub fn array_poly(values: &mut [f32], coeffs: [f32; 4]) {
    for value in values {
        let x = *value;
        let mut acc = 0.0;
        let mut i = coeffs.len();
        while i > 0 {
            i -= 1;
            acc = acc * x + coeffs[i];
        }
        *value = acc;
    }
}

/// An element's bytes reversed, through `to_le_bytes` and `from_le_bytes`.
pub fn array_bytes(values: &mut [u32]) {
    for value in values {
        let b = value.to_le_bytes();
        *value = u32::from_le_bytes([b[3], b[2], b[1], b[0]]);
    }
}

/// Counts of an element's 3-bit groups in a local `[0; 8]`, written and
/// read at run-time indices, then mixed. (`while`, since an inner `for`
/// loop needs `Option`, an enum.)
pub fn array_histogram(values: &mut [u32]) {
    for value in values {
        let mut counts = [0u32; 8];
        let mut k = 0;
        while k < 10 {
            counts[((*value >> (3 * k)) & 7) as usize] += 1;
            k += 1;
        }
        let mut mix = 0u32;
        let mut i = 0;
        while i < counts.len() {
            mix = mix.wrapping_mul(31).wrapping_add(counts[i]);
            i += 1;
        }
        *value = mix;
    }
}

const NIBBLE_ONES: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

/// A constant table indexed at run time: the low byte's ones replace it.
pub fn array_const_table(values: &mut [u32]) {
    for value in values {
        let x = *value;
        let ones = NIBBLE_ONES[(x & 15) as usize] + NIBBLE_ONES[((x >> 4) & 15) as usize];
        *value = u32::from(ones) | (x & !0xFF);
    }
}

/// A 2×2 matrix parameter, indexed by constants and by the element's bits.
pub fn array_matrix(values: &mut [u32], m: [[u32; 2]; 2]) {
    for value in values {
        let x = *value;
        let picked = m[(x & 1) as usize][((x >> 1) & 1) as usize];
        *value = picked.wrapping_mul(m[0][1]).wrapping_add(x ^ m[1][0]);
    }
}

const GRADIENTS: [(f32, f32); 4] = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];

/// A constant table of pairs, chosen by the element's low bits.
pub fn array_gradients(values: &mut [f32]) {
    for value in values {
        let (gx, gy) = GRADIENTS[(value.to_bits() & 3) as usize];
        *value = gx * *value + gy * 0.5;
    }
}

/// Slice patterns: an array's first and last elements and the middle, and
/// the rest of it as a slice.
pub fn array_patterns(values: &mut [u32]) {
    for value in values {
        let parts = [*value as u8, (*value >> 8) as u8, (*value >> 16) as u8, (*value >> 24) as u8];
        let [first, middle @ .., last] = parts;
        let whole: &[u8] = &parts;
        let rest = match whole {
            [_, tail @ ..] => tail.len() as u32,
            [] => 0,
        };
        *value = u32::from(first) << 24 | u32::from(middle[0] ^ middle[1]) << 8 | rest << 16 | u32::from(last);
    }
}

/// An array indexed by a parameter, whose bounds check fails from 4 on.
pub fn array_lookup(values: &mut [u32], index: usize) {
    for value in values {
        let parts = [*value, *value >> 8, *value >> 16, *value >> 24];
        *value = parts[index] ^ parts[(*value & 3) as usize];
    }
}

/// A float's bits: the sign cleared, through `from_bits` and `to_bits`,
/// keeping NaN payloads, and the old sign in the low bit.
pub fn float_bits(values: &mut [u32]) {
    for value in values {
        let x = f32::from_bits(*value);
        *value = x.abs().to_bits() ^ u32::from(x.is_sign_negative());
    }
}

/// Doubles a finite, normal `f64` by adding one to its exponent bits.
pub fn float_exponent(values: &mut [f64]) {
    for value in values {
        let bits = value.to_bits();
        let exponent = (bits >> 52) & 0x7FF;
        if exponent != 0 && exponent < 0x7FE {
            *value = f64::from_bits(bits + (1 << 52));
        }
    }
}

/// An element transmuted to its halves and back, swapped.
pub fn transmute_halves(values: &mut [u32]) {
    for value in values {
        // SAFETY: both are 4 bytes of plain integers.
        let halves: [u16; 2] = unsafe { core::mem::transmute(*value) };
        // SAFETY: as above.
        *value = unsafe { core::mem::transmute::<[u16; 2], u32>([halves[1], halves[0]]) };
    }
}

/// Mixed widths and a float, without padding.
#[repr(C)]
pub struct Mixed {
    pub a: u8,
    pub b: u8,
    pub c: u16,
    pub d: f32,
}

/// An element transmuted to a struct of mixed fields and back, changed.
pub fn transmute_struct(values: &mut [u64]) {
    for value in values {
        // SAFETY: `Mixed` is 8 bytes of plain data, any bits valid.
        let mixed: Mixed = unsafe { core::mem::transmute(*value) };
        let changed = Mixed { a: mixed.b, b: mixed.a, c: mixed.c.rotate_left(4), d: mixed.d.abs() };
        // SAFETY: as above.
        *value = unsafe { core::mem::transmute::<Mixed, u64>(changed) };
    }
}

// Enums (code generation): `Option`, user enums with data, `Ordering` from
// `Ord::cmp` and `partial_cmp`, inner `for` loops (whose `next` returns
// `Option`), `char`, `NonZero`, constant tables of enums, and `unwrap`.

fn checked_half(x: u32) -> Option<u32> {
    if x % 2 == 0 { Some(x / 2) } else { None }
}

/// An `Option` from a helper, with a default: one Collatz step.
pub fn enum_option(values: &mut [u32]) {
    for value in values {
        *value = checked_half(*value).unwrap_or(value.wrapping_mul(3).wrapping_add(1));
    }
}

/// A shape, with data in each variant.
pub enum Shape {
    Circle(f32),
    Square(f32),
    Rect { w: f32, h: f32 },
    Empty,
}

fn area(shape: Shape) -> f32 {
    match shape {
        Shape::Circle(r) => 3.0 * r * r,
        Shape::Square(s) => s * s,
        Shape::Rect { w, h } => w * h,
        Shape::Empty => 0.0,
    }
}

/// A user enum built from the element's bits and matched by a helper.
pub fn enum_match(values: &mut [f32]) {
    for value in values {
        let x = *value;
        let shape = match x.to_bits() & 3 {
            0 => Shape::Circle(x),
            1 => Shape::Square(x),
            2 => Shape::Rect { w: x, h: 0.5 },
            _ => Shape::Empty,
        };
        *value = area(shape);
    }
}

/// `Ord::cmp` on integers, matched and through `max_by` and `min_by`. (`max`
/// and `min` use the `integer_max` and `integer_min` intrinsics, step 5.)
pub fn enum_ordering(values: &mut [i32], limit: i32) {
    for value in values {
        let rank = match (*value).cmp(&limit) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Greater => 2,
        };
        let bounded = std::cmp::min_by(std::cmp::max_by(*value, -5, |a: &i32, b: &i32| a.cmp(b)), 100, |a: &i32, b: &i32| a.cmp(b));
        *value = rank + bounded;
    }
}

/// `partial_cmp` on floats: an `Option<Ordering>`, `None` for NaN.
pub fn enum_partial_cmp(values: &mut [f32]) {
    for value in values {
        *value = match (*value).partial_cmp(&0.5) {
            Some(std::cmp::Ordering::Less) => -1.0,
            Some(std::cmp::Ordering::Equal) => 0.0,
            Some(std::cmp::Ordering::Greater) => 1.0,
            None => 2.0,
        };
    }
}

/// Inner `for` loops over ranges in the loop body.
pub fn enum_inner_for(values: &mut [u32]) {
    for value in values {
        let mut acc = 0u32;
        for k in 0..8 {
            acc = acc.wrapping_mul(31).wrapping_add((*value >> k) & 1);
        }
        for k in (1..=3).rev() {
            acc ^= *value >> (8 * k);
        }
        *value = acc;
    }
}

/// An iterator chain inside the loop body, summed.
pub fn enum_iter_sum(values: &mut [u32]) {
    for value in values {
        let x = *value;
        *value = (0..4u32).map(|k| (x >> (8 * k)) & 0xFF).filter(|byte| byte % 3 != 0).sum();
    }
}

/// `char`: built from a code, then classified and converted.
pub fn enum_char(values: &mut [u32]) {
    for value in values {
        *value = match char::from_u32(*value & 0x7F) {
            Some(c) if c.is_ascii_hexdigit() => c.to_digit(16).unwrap_or(99),
            Some(c) if c.is_ascii_lowercase() => c.to_ascii_uppercase() as u32,
            Some(c) => c as u32 + 1000,
            None => 2000,
        };
    }
}

/// `NonZero`: an `Option` held in the value's own zero.
pub fn enum_nonzero(values: &mut [u32]) {
    for value in values {
        *value = std::num::NonZeroU32::new(*value).map_or(32, |n| n.trailing_zeros() + n.leading_zeros() * 64);
    }
}

#[derive(Clone, Copy)]
enum Op {
    Add(u32),
    Mul(u32),
    Xor(u32),
    Nop,
}

const OPS: [Op; 4] = [Op::Add(3), Op::Mul(5), Op::Xor(0xFF), Op::Nop];
const FLAGS: [Option<bool>; 3] = [Some(true), None, Some(false)];

/// Constant tables of enums, chosen at run time: tags, and a niche
/// (`None` in a `bool`'s spare values).
pub fn enum_table(values: &mut [u32]) {
    for value in values {
        let x = *value;
        let applied = match OPS[(x & 3) as usize] {
            Op::Add(n) => x.wrapping_add(n),
            Op::Mul(n) => x.wrapping_mul(n),
            Op::Xor(n) => x ^ n,
            Op::Nop => x,
        };
        let flag = match FLAGS[((x >> 2) % 3) as usize] {
            Some(true) => 1,
            Some(false) => 2,
            None => 4,
        };
        *value = applied.rotate_left(flag);
    }
}

/// `unwrap` of a `checked_div`, which panics for a zero divisor.
pub fn enum_unwrap(values: &mut [u32], divisor: u32) {
    for value in values {
        *value = value.checked_div(divisor).unwrap();
    }
}

// SIMD (code generation): `std::arch` vectors and intrinsics, portable lane
// operations, x86 instructions with exact definitions, and runtime CPU
// feature detection, which follows the host's answer.

use std::arch::x86_64::*;

/// SSE arithmetic, shuffles and a horizontal sum.
pub fn sse_dot(values: &mut [f32]) {
    for value in values {
        // SAFETY: SSE and SSE2 are part of x86_64.
        unsafe {
            let x = _mm_set1_ps(*value);
            let scaled = _mm_add_ps(_mm_mul_ps(x, _mm_set_ps(4.0, 3.0, 2.0, 1.0)), _mm_set1_ps(0.5));
            let high = _mm_movehl_ps(scaled, scaled);
            let pairs = _mm_add_ps(scaled, high);
            let odd = _mm_shuffle_ps::<0b01>(pairs, pairs);
            *value = _mm_cvtss_f32(_mm_add_ss(pairs, odd));
        }
    }
}

/// x86's `min` (the second operand for NaN or two zeros), a comparison
/// mask, and the mask's sign bits.
pub fn sse_min_mask(values: &mut [u32]) {
    for value in values {
        // SAFETY: SSE is part of x86_64.
        unsafe {
            let x = _mm_set1_ps(f32::from_bits(*value));
            let limits = _mm_set_ps(f32::NAN, -0.0, 1.0, -1.0);
            let low = _mm_min_ps(x, limits);
            let below = _mm_cmplt_ps(x, limits);
            let unordered = _mm_cmpunord_ps(x, limits);
            let picked = _mm_and_ps(low, below);
            let bits = _mm_movemask_ps(below) | (_mm_movemask_ps(unordered) << 4);
            *value = _mm_cvtss_f32(picked).to_bits() ^ (bits as u32) ^ _mm_cvtss_f32(_mm_movehl_ps(low, low)).to_bits();
        }
    }
}

/// Float to integer conversions: rounded to nearest even and truncated,
/// with `i32::MIN` for NaN and out of range.
pub fn sse_convert(values: &mut [u32]) {
    for value in values {
        // SAFETY: SSE2 is part of x86_64.
        unsafe {
            let x = f32::from_bits(*value);
            let lanes = _mm_set_ps(x + 0.5, -x, x * 2.0, x);
            let rounded = _mm_cvtps_epi32(lanes);
            let truncated = _mm_cvttps_epi32(lanes);
            let mixed = _mm_xor_si128(rounded, _mm_slli_epi32::<1>(truncated));
            let folded = _mm_add_epi32(mixed, _mm_srli_si128::<8>(mixed));
            let folded = _mm_add_epi32(folded, _mm_srli_si128::<4>(folded));
            *value = _mm_cvtsi128_si32(folded) as u32 ^ (_mm_cvttss_si32(lanes) as u32).rotate_left(7);
        }
    }
}

/// Integer lanes: high multiplies, multiply-add, saturating packs and sums
/// of absolute differences.
pub fn sse_integers(values: &mut [u32]) {
    for value in values {
        // SAFETY: SSE2 is part of x86_64.
        unsafe {
            let x = _mm_set1_epi32(*value as i32);
            let y = _mm_set_epi16(-32768, 32767, -1, 7, 300, -300, 12345, -12345);
            let high = _mm_mulhi_epi16(x, y);
            let high_unsigned = _mm_mulhi_epu16(x, y);
            let summed = _mm_madd_epi16(x, y);
            let packed = _mm_packs_epi16(summed, high);
            let packed_unsigned = _mm_packus_epi16(high_unsigned, summed);
            let sad = _mm_sad_epu8(packed, packed_unsigned);
            let shifted = _mm_sra_epi16(high, _mm_set_epi64x(0, i64::from(*value % 20)));
            let all = _mm_xor_si128(_mm_xor_si128(sad, shifted), _mm_add_epi32(packed, packed_unsigned));
            let folded = _mm_xor_si128(all, _mm_srli_si128::<8>(all));
            let folded = _mm_xor_si128(folded, _mm_srli_si128::<4>(folded));
            *value = _mm_cvtsi128_si32(folded) as u32;
        }
    }
}

/// A mix of common SSE2 instructions: saturating adds, averages, unpacks,
/// byte compares and their mask, shuffles, conversions, shifts by a
/// register, and scalar compares.
pub fn sse_mix(values: &mut [u32]) {
    for value in values {
        // SAFETY: SSE and SSE2 are part of x86_64.
        unsafe {
            let v = *value;
            let x = _mm_set1_epi32(v as i32);
            let y = _mm_set_epi32(0x7F80_FF01, -1, 0x0102_0304, i32::MIN);
            let saturated = _mm_adds_epu8(x, y);
            let signed = _mm_subs_epi16(x, y);
            let average = _mm_avg_epu8(x, y);
            let unpacked = _mm_unpacklo_epi8(saturated, average);
            let equal = _mm_cmpeq_epi8(_mm_and_si128(x, y), y);
            let mask = _mm_movemask_epi8(equal) as u32;
            let shuffled = _mm_shuffle_epi32::<0b00_01_10_11>(_mm_xor_si128(unpacked, signed));
            let shifted = _mm_sll_epi32(shuffled, _mm_cvtsi32_si128((v % 40) as i32));
            let right = _mm_srl_epi64(shifted, _mm_cvtsi32_si128((v % 70) as i32));
            let floats = _mm_cvtepi32_ps(right);
            let doubles = _mm_set_pd(f64::from(f32::from_bits(v)), f64::from(v) * -0.75);
            let narrowed = _mm_cvtpd_epi32(doubles);
            let compared = _mm_cmpneq_ps(floats, _mm_set1_ps(f32::from_bits(v)));
            let ordered = _mm_cmpord_pd(doubles, doubles);
            let scalar = _mm_cmpge_ss(floats, _mm_set_ss(0.0));
            let all = _mm_xor_si128(_mm_castps_si128(compared), _mm_castpd_si128(ordered));
            let all = _mm_xor_si128(all, _mm_add_epi32(narrowed, _mm_castps_si128(scalar)));
            let folded = _mm_xor_si128(all, _mm_srli_si128::<8>(all));
            let folded = _mm_xor_si128(folded, _mm_srli_si128::<4>(folded));
            let truncated = _mm_cvttsd_si64(doubles) as u32;
            *value = _mm_cvtsi128_si32(folded) as u32 ^ mask ^ truncated.rotate_left(13);
        }
    }
}

#[target_feature(enable = "ssse3")]
fn reverse_ssse3(x: u32) -> u32 {
    let bytes = _mm_set1_epi32(x as i32);
    let order = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3);
    _mm_cvtsi128_si32(_mm_shuffle_epi8(bytes, order)) as u32
}

/// Runtime detection: SSSE3's byte shuffle where the host has it, and a
/// different result where it doesn't, so the GPU must follow the host.
pub fn detect_shuffle(values: &mut [u32]) {
    for value in values {
        *value = if is_x86_feature_detected!("ssse3") {
            // SAFETY: the host has SSSE3.
            unsafe { reverse_ssse3(*value) }
        } else {
            value.swap_bytes() ^ 1
        };
    }
}

#[target_feature(enable = "f16c")]
fn half_bits_f16c(x: f32) -> u32 {
    let converted = _mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_set_ss(x));
    _mm_cvtsi128_si32(converted) as u32 & 0xFFFF
}

/// F16C's float-to-half conversion where the host has it, rounding to
/// nearest even and quieting NaNs.
pub fn detect_f16c(values: &mut [u32]) {
    for value in values {
        let x = f32::from_bits(*value);
        *value = if is_x86_feature_detected!("f16c") {
            // SAFETY: the host has F16C.
            unsafe { half_bits_f16c(x) }
        } else {
            u32::from(half::f16::from_f32(x).to_bits()) | 0x1_0000
        };
    }
}

/// Pointer casts: a view whose numbers line up (an array as an array of
/// pairs), and a read that reassembles bytes (four `u16`s as a `u64`).
pub fn pointer_views(values: &mut [u64]) {
    for value in values {
        let mut halves = [*value as u16, (*value >> 16) as u16, (*value >> 32) as u16, (*value >> 48) as u16];
        // SAFETY: both are 8 bytes of plain integers; `read_unaligned`
        // needs no alignment.
        let whole = unsafe { core::ptr::read_unaligned(&halves as *const [u16; 4] as *const u64) };
        // SAFETY: `[[u16; 2]; 2]` has the layout of `[u16; 4]`.
        let pairs = unsafe { &mut *(&mut halves as *mut [u16; 4] as *mut [[u16; 2]; 2]) };
        pairs[1][0] ^= 0xFF;
        *value = whole.rotate_left(8) ^ u64::from(halves[2]);
    }
}

/// A write through a pointer to data of another type, which the kernel
/// refuses.
pub fn pointer_write(values: &mut [u64]) {
    for value in values {
        let mut halves = [0u16; 4];
        // SAFETY: both are 8 bytes of plain integers.
        unsafe { core::ptr::write_unaligned(&mut halves as *mut [u16; 4] as *mut u64, *value) };
        *value = u64::from(halves[1]);
    }
}

// 128-bit integers (code generation): wide products, division, signed
// arithmetic, float conversions and bit operations, which kernels compute
// as pairs of 64-bit halves.

/// The high half of a 64-by-64-bit product, as hash functions and
/// "fast range" reductions use it.
pub fn wide_mul_hash(values: &mut [u64]) {
    for value in values {
        let product = u128::from(*value) * 0x9E37_79B9_7F4A_7C15;
        *value = (product >> 64) as u64 ^ product as u64;
    }
}

/// A 128-bit value divided by a 64-bit parameter, which can be zero.
pub fn wide_divide(values: &mut [u64], divisor: u64) {
    for value in values {
        let wide = u128::from(*value) << 64 | 0x1234_5678;
        let quotient = wide / u128::from(divisor);
        *value = (quotient >> 32) as u64 ^ (wide % u128::from(divisor)) as u64;
    }
}

/// Signed 128-bit arithmetic: products, division by a constant, shifts.
pub fn wide_signed(values: &mut [i64]) {
    for value in values {
        let wide = i128::from(*value) * -3 + i128::MAX / 7;
        let mixed = (wide >> 70) ^ (wide << 5) ^ (wide / -1_000_003);
        *value = mixed as i64 ^ (mixed >> 64) as i64;
    }
}

/// 128-bit integers to and from floats, rounding and saturating.
pub fn wide_float(values: &mut [u64]) {
    for value in values {
        let wide = u128::from(*value) << 40 | u128::from(*value >> 7);
        let float = wide as f64 * 0.75;
        let back = float as u128;
        let signed = -(float * 1e10) as i128;
        *value = back as u64 ^ (back >> 64) as u64 ^ signed as u64 ^ ((signed >> 100) as u64).rotate_left(3);
    }
}

/// 128-bit bit counts, rotations and byte swaps.
pub fn wide_bits(values: &mut [u64]) {
    for value in values {
        let wide = u128::from(*value) << 17 ^ u128::from(*value).rotate_right(29);
        let counts = wide.leading_zeros() + wide.trailing_zeros() * 7 + wide.count_ones() * 131;
        let swapped = wide.swap_bytes() ^ u128::from_be_bytes((wide >> 3).to_le_bytes()).rotate_left(1);
        *value = u64::from(counts) ^ swapped as u64 ^ (swapped >> 64) as u64;
    }
}

// The exact intrinsics: library methods whose intrinsics the GPU builds
// from several operations.

/// `f32::round`: ties away from zero.
pub fn exact_round(values: &mut [f32]) {
    for value in values {
        *value = value.round();
    }
}

/// `f64::round` and `round_ties_even`.
pub fn exact_round_f64(values: &mut [f64]) {
    for value in values {
        *value = value.round() + value.round_ties_even() * 0.25;
    }
}

/// `copysign` of `f32` and `f64`. The signs come from negation and bits,
/// never from arithmetic on a NaN, whose sign Rust leaves unspecified.
pub fn exact_copysign(values: &mut [f32]) {
    for value in values {
        let sign = f64::from_bits(u64::from(value.to_bits()) << 32);
        let wide = 2.5f64.copysign(-sign);
        *value = (value.abs() * 0.5).copysign(-*value) + wide as f32;
    }
}

/// `f32::minimum` and `maximum` (NaN propagates; `-0.0 < 0.0`), by bits,
/// with every NaN as one value, since a NaN's bits are unspecified.
pub fn exact_minimum(values: &mut [u32]) {
    for value in values {
        let x = f32::from_bits(*value);
        let low = x.minimum(-0.0).minimum(f32::from_bits(*value ^ 0x8000_0000));
        let high = x.maximum(0.0).maximum(1.5);
        let bits = |f: f32| if f.is_nan() { 0x7FC0_0000 } else { f.to_bits() };
        *value = bits(low) ^ bits(high).rotate_left(7);
    }
}

/// `Ord::max` and `min` of integers. (`clamp` would test something else.)
#[allow(clippy::manual_clamp)]
pub fn exact_int_minmax(values: &mut [i32]) {
    for value in values {
        let wide = i64::from(*value).max(-1_000_000).min(i64::from(*value >> 3 ^ 77));
        *value = (*value).max(-5).min(1 << 20) ^ wide as i32 ^ (*value as u32).max(7) as i32;
    }
}

/// `saturating_add` and `saturating_sub` of `i32`.
pub fn exact_saturating(values: &mut [i32]) {
    for value in values {
        *value = value.saturating_add(*value >> 1).saturating_sub(1 << 30) ^ value.saturating_sub(i32::MAX / 2);
    }
}

/// Saturating `u8` and `i64`.
pub fn exact_saturating_u8(values: &mut [u8]) {
    for value in values {
        *value = value.saturating_add(100).saturating_sub(*value / 3) ^ (*value as i8).saturating_sub(-60) as u8;
    }
}

pub fn exact_saturating_i64(values: &mut [i64]) {
    for value in values {
        *value = value.saturating_add(*value).saturating_sub(i64::MAX / 3 * value.signum()) ^ (*value as u64).saturating_sub(1 << 62) as i64;
    }
}

/// `to_int_unchecked`, on values its contract allows.
pub fn exact_float_to_int(values: &mut [u32]) {
    for value in values {
        let x = f32::from_bits(*value);
        let int = if x.abs() < 2e9 { unsafe { x.to_int_unchecked::<i32>() } } else { 7 };
        let byte = if x.is_nan() { 0 } else { unsafe { x.abs().min(255.0).to_int_unchecked::<u8>() } };
        *value = int as u32 ^ u32::from(byte) << 24;
    }
}

/// `reverse_bits` of several widths.
pub fn exact_reverse(values: &mut [u32]) {
    for value in values {
        let wide = (u64::from(*value) * 0x1_0001).reverse_bits();
        let long = (u128::from(*value) << 70 | 5).reverse_bits();
        *value = value.reverse_bits() ^ (wide >> 7) as u32 ^ u32::from((*value as u8).reverse_bits()) ^ (long >> 40) as u32;
    }
}

/// `funnel_shl` and `funnel_shr`, with shifts from the data.
pub fn exact_funnel(values: &mut [u32]) {
    for value in values {
        let left = value.funnel_shl(value.rotate_left(13), *value & 31);
        let right = value.funnel_shr(!*value, (*value >> 5) & 31);
        *value = left ^ right.rotate_left(3);
    }
}

/// `carryless_mul` and `carrying_mul_add`.
pub fn exact_products(values: &mut [u64]) {
    for value in values {
        let carryless = value.carryless_mul(value.rotate_left(29) | 0x87) ^ u64::from((*value as u16).carryless_mul((*value >> 48) as u16 | 0x1021));
        let (low, high) = value.carrying_mul_add(0x9E37_79B9_7F4A_7C15, *value >> 7, 12_345);
        *value = carryless ^ low ^ high.rotate_left(17);
    }
}

/// `black_box`, and `pow`, which asks `is_val_statically_known` about its
/// base and exponent. (`hint::select_unpredictable` wraps its values in
/// `MaybeUninit`, a union, so it isn't here yet.)
pub fn exact_hints(values: &mut [u32]) {
    for value in values {
        let chosen = if *value & 1 == 0 { value.wrapping_mul(3) } else { *value ^ 0xFF };
        *value = std::hint::black_box(chosen) ^ value.wrapping_pow(*value & 7) ^ 3u32.wrapping_pow(*value >> 28);
    }
}

/// `mem::swap` of arrays (`typed_swap_nonoverlapping`) and array `==` of
/// bytes (`raw_eq`).
pub fn exact_swap_eq(values: &mut [u32]) {
    for value in values {
        let mut a = value.to_le_bytes();
        let mut b = value.rotate_left(16).to_be_bytes();
        if a[0] & 1 == 1 {
            std::mem::swap(&mut a, &mut b);
        }
        let same = u32::from(a == b) << 31 | u32::from(a == [0; 4]) << 30;
        *value = u32::from_le_bytes(a) ^ same;
    }
}

/// Pack a point's row and column into separate halves of the result.
pub fn indexed_grid(values: &mut [u64], width: usize) {
    for (index, value) in values.iter_mut().enumerate() {
        let column = index % width;
        let row = index / width;
        *value = (row as u64) << 32 | column as u64;
    }
}

/// A parallel zip numbers the common prefix from zero.
pub fn indexed_zip_rayon(values: &mut [u64], offsets: &[u64]) {
    values.par_iter_mut().zip(offsets).enumerate().for_each(|(index, (value, offset))| {
        *value = offset.wrapping_add(index as u64);
    });
}

/// Reversing the slice breaks the forward index-to-address relationship.
pub fn indexed_reverse(values: &mut [u64]) {
    for (index, value) in values.iter_mut().rev().enumerate() {
        *value = index as u64;
    }
}

// Development code for the grid structure: `noise`, whose generators the
// grid measurement ported.

/// A grid of Perlin noise, row-major, `width` values per row.
pub fn noise_grid(values: &mut [f32], width: usize, scale: f64) {
    use noise::NoiseFn;
    let perlin = noise::Perlin::new(7);
    for (i, value) in values.iter_mut().enumerate() {
        let (x, y) = (i % width, i / width);
        *value = perlin.get([x as f64 * scale, y as f64 * scale]) as f32;
    }
}

/// The same with Rayon, as a user wanting speed would write it.
pub fn noise_grid_rayon(values: &mut [f32], width: usize, scale: f64) {
    use noise::NoiseFn;
    let perlin = noise::Perlin::new(7);
    values.par_iter_mut().enumerate().for_each(|(i, value)| {
        let (x, y) = (i % width, i / width);
        *value = perlin.get([x as f64 * scale, y as f64 * scale]) as f32;
    });
}

/// Noise along a row, at the `x` coordinates the slice holds.
pub fn noise_row(values: &mut [f32], y: f64) {
    use noise::NoiseFn;
    let perlin = noise::Perlin::new(7);
    for value in values {
        *value = perlin.get([f64::from(*value), y]) as f32;
    }
}

/// Sample a grid with a seeded generator shared across calls.
pub fn noise_grid_prepared(values: &mut [f32], width: usize, scale: f64, perlin: &noise::Perlin) {
    use noise::NoiseFn;
    for (i, value) in values.iter_mut().enumerate() {
        let (x, y) = (i % width, i / width);
        *value = perlin.get([x as f64 * scale, y as f64 * scale]) as f32;
    }
}

/// Fractal noise from a generator the caller built.
pub fn noise_fbm(values: &mut [f64], fbm: &noise::Fbm<noise::Perlin>) {
    use noise::NoiseFn;
    for value in values {
        *value = fbm.get([*value, 0.5, 0.25]);
    }
}

/// Two lookup tables and a scalar, with padding and different element widths.
pub struct LookupTables {
    pub bytes: [u8; 129],
    pub weights: ([u32; 129], u32),
}

pub fn nested_lookup(values: &mut [u32], tables: &LookupTables, offsets: &[u32]) {
    for value in values {
        let index = *value as usize % 129;
        *value = tables.weights.0[index] ^ u32::from(tables.bytes[128 - index]) ^ tables.weights.1 ^ offsets[index];
    }
}

static TABLE_BUILDS: AtomicU32 = AtomicU32::new(0);

pub fn table_builds() -> u32 {
    TABLE_BUILDS.load(Ordering::Relaxed)
}

#[inline(never)]
fn build_table(seed: u32) -> [u32; 257] {
    TABLE_BUILDS.fetch_add(1, Ordering::Relaxed);
    assert!(seed != 0, "zero seed");
    std::array::from_fn(|i| (i as u32).wrapping_mul(seed))
}

/// The setup has an observable effect, even on an empty map or CPU fallback.
pub fn built_lookup(values: &mut [u32], seed: u32) {
    let table = build_table(seed);
    for value in values {
        *value = table[*value as usize];
    }
}

/// Number of calls `counted` has made, for tests.
pub fn counted_calls() -> u32 {
    CALLS.load(Ordering::Relaxed)
}

// Slices of structs and several outputs (development code): elements that
// are structs, tuples and arrays of numbers, written and read in place;
// `&mut` slices zipped together; and the refusals around them.

/// A small vector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// A particle: nested structs, an array and two number types, 32 bytes
/// with no padding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    pub position: Vec3,
    pub velocity: [f32; 3],
    pub mass: f32,
    pub id: u32,
}

/// Fields declared out of their memory order, of four widths. Rust
/// reorders them (`u32`, `u16`, `u8`, `i8` here), with no padding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Widths {
    pub small: u8,
    pub wide: u32,
    pub signed: i8,
    pub half: u16,
}

/// A field that leaves padding after it (`u8` then `u32`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Padded {
    pub flag: u8,
    pub value: u32,
}

/// A `bool` field, which not every byte is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flagged {
    pub value: f32,
    pub on: bool,
}

/// Moves each particle by its velocity, then slows it by its mass. (Indexed:
/// a loop over the array by reference is `struct_array_loop`.)
#[allow(clippy::needless_range_loop)]
pub fn struct_particles(particles: &mut [Particle], dt: f32) {
    for p in particles {
        p.position.x += p.velocity[0] * dt;
        p.position.y += p.velocity[1] * dt;
        p.position.z += p.velocity[2] * dt;
        let drag = 1.0 / (1.0 + p.mass * dt);
        for i in 0..3 {
            p.velocity[i] *= drag;
        }
    }
}

/// Refused for now: a loop over an array field by reference goes through
/// a slice iterator, whose pointer the translator can't follow yet.
pub fn struct_array_loop(particles: &mut [Particle]) {
    for p in particles {
        for v in &mut p.velocity {
            *v *= 0.5;
        }
    }
}

/// Changes one field and leaves the others as they are.
pub fn struct_one_field(particles: &mut [Particle]) {
    for p in particles {
        p.id = p.id.wrapping_mul(2_654_435_761).rotate_left(5);
    }
}

/// Whole values: each element replaced by a new one built from it.
pub fn struct_replace(values: &mut [Vec3]) {
    for v in values {
        *v = Vec3 { x: v.y - v.z, y: v.z * 2.0, z: -v.x };
    }
}

/// Fields of four widths at the offsets Rust gives them.
pub fn struct_mixed(values: &mut [Widths]) {
    for m in values {
        m.small = m.small.wrapping_add(m.signed as u8);
        m.wide = m.wide.rotate_left(3) ^ u32::from(m.half);
        m.signed = m.signed.wrapping_neg();
        m.half = m.half.wrapping_mul(3).wrapping_add(u16::from(m.small));
    }
}

/// Tuples as elements.
pub fn struct_tuples(pairs: &mut [(u32, f32)]) {
    for (count, mean) in pairs {
        *count += 1;
        *mean = *mean * 0.5 + *count as f32;
    }
}

/// Arrays as elements: RGBA pixels, brightened with saturation, alpha kept.
#[allow(clippy::needless_range_loop)]
pub fn struct_pixels(pixels: &mut [[u8; 4]], amount: u8) {
    for pixel in pixels {
        for i in 0..3 {
            pixel[i] = pixel[i].saturating_add(amount);
        }
    }
}

/// A read-only slice of structs zipped with the output.
pub fn struct_lengths(lengths: &mut [f32], vectors: &[Vec3]) {
    for (length, v) in lengths.iter_mut().zip(vectors) {
        *length = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
    }
}

/// Two outputs from one input of structs.
pub fn struct_split(xs: &mut [f32], ys: &mut [f32], vectors: &[Vec3]) {
    for ((x, y), v) in xs.iter_mut().zip(ys.iter_mut()).zip(vectors) {
        *x = v.x + v.z;
        *y = v.y - v.z;
    }
}

/// Three outputs, the second and third passed straight to `zip`.
pub fn struct_three(a: &mut [u32], b: &mut [u32], c: &mut [u64]) {
    for ((a, b), c) in a.iter_mut().zip(b).zip(c) {
        let sum = u64::from(*a) + u64::from(*b);
        *c ^= sum;
        *a = (sum >> 1) as u32;
        *b ^= *a;
    }
}

/// A second output only read, never written.
pub fn struct_read_second(values: &mut [f64], other: &mut [f64]) {
    for (value, other) in values.iter_mut().zip(other.iter_mut()) {
        *value += *other;
    }
}

/// `for_each` over structs.
pub fn struct_each(values: &mut [Vec3], scale: f32) {
    values.iter_mut().for_each(|v| {
        v.x *= scale;
        v.z -= v.y;
    });
}

/// Rayon over structs, zipped with a second output.
pub fn struct_par(values: &mut [Vec3], norms: &mut [f32]) {
    values.par_iter_mut().zip(norms.par_iter_mut()).for_each(|(v, norm)| {
        *norm = v.x.abs() + v.y.abs() + v.z.abs();
        v.y = *norm;
    });
}

/// One step of a simulation over particles, which `struct_simulate`
/// repeats.
pub fn struct_step(particles: &mut [Particle]) {
    for p in particles {
        p.position.y += p.velocity[1] * 0.125;
        p.velocity[1] -= 0.25;
    }
}

/// A repeated map over structs.
pub fn struct_simulate(particles: &mut [Particle], steps: u32) {
    for _ in 0..steps {
        struct_step(particles);
    }
}

/// Pairs divided by a second output's counts, which may hold a zero: the
/// first field is written before the division can panic.
pub fn struct_checked(pairs: &mut [(u32, u32)], counts: &mut [u32]) {
    for (pair, count) in pairs.iter_mut().zip(counts.iter_mut()) {
        pair.0 = pair.0.wrapping_add(1);
        pair.1 /= *count;
        *count += 1;
    }
}

/// Refused: the element has padding, which can't be copied as bytes.
pub fn struct_padded(values: &mut [Padded]) {
    for p in values {
        p.value += u32::from(p.flag);
    }
}

/// Refused: the element holds a `bool`.
pub fn struct_flagged(values: &mut [Flagged]) {
    for f in values {
        f.value = if f.on { f.value * 2.0 } else { f.value };
    }
}

/// Refused: a slice of structs indexed rather than zipped.
pub fn struct_table(values: &mut [f32], table: &[Vec3]) {
    for value in values {
        *value *= table[0].x;
    }
}

/// Refused: a second `&mut` slice that the loop doesn't iterate.
pub fn struct_unused_output(values: &mut [u32], other: &mut [u32]) {
    for value in values.iter_mut() {
        *value += 1;
    }
    other[0] = 1;
}

// Unions (development code): built through one field and read through
// another, `MaybeUninit`, `mem::zeroed`, partial writes that keep the other
// bytes, unions inside values, and writes through pointer casts.

/// Floats and their bits, as `glam`'s `UnionCast` and `safe_arch` pun them.
#[derive(Clone, Copy)]
pub union Cast {
    pub floats: [f32; 4],
    pub words: [u32; 4],
}

/// A wide number, its low half, and its bytes.
#[derive(Clone, Copy)]
pub union Parts {
    pub wide: u64,
    pub half: u16,
    pub bytes: [u8; 8],
}

/// `rand_chacha`'s vector storage: the same 16 bytes as words, halves of
/// 64 bits and one 128-bit number.
#[derive(Clone, Copy)]
pub union Storage {
    pub words: [u32; 4],
    pub halves: [u64; 2],
    pub whole: [u128; 1],
}

/// A union inside a struct, 8 bytes in.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Tagged {
    pub tag: u32,
    pub value: Parts,
}

/// A float's bits through a union, and back with the sign flipped.
pub fn union_cast(values: &mut [f32]) {
    for value in values {
        let cast = Cast { floats: [*value, -*value, 1.5, *value * 2.0] };
        let words = unsafe { cast.words };
        let back = Cast { words: [words[0] ^ 0x8000_0000, words[1], words[3], words[2]] };
        *value = unsafe { back.floats[0] + back.floats[3] };
    }
}

/// A partial write: the low half replaced, the other six bytes kept.
pub fn union_partial(values: &mut [u64]) {
    for value in values {
        let mut parts = Parts { wide: *value };
        parts.half = (*value >> 48) as u16;
        let bytes = unsafe { parts.bytes };
        *value = unsafe { parts.wide } ^ u64::from(bytes[7]) << 8;
    }
}

/// 128-bit storage, written as words and read as halves and whole.
pub fn union_storage(values: &mut [u64]) {
    for value in values {
        let low = *value as u32;
        let storage = Storage { words: [low, (*value >> 32) as u32, !low, low.rotate_left(7)] };
        let halves = unsafe { storage.halves };
        let whole = unsafe { storage.whole[0] };
        *value = halves[0].wrapping_add(halves[1]) ^ (whole >> 61) as u64;
    }
}

/// Words transmuted into a struct holding a union 8 bytes in.
pub fn union_transmute(values: &mut [u64]) {
    for value in values {
        let words = [*value as u32, 0, (*value >> 32) as u32, value.rotate_left(16) as u32];
        let tagged: Tagged = unsafe { std::mem::transmute(words) };
        *value = unsafe { tagged.value.wide } ^ u64::from(tagged.tag);
    }
}

/// `MaybeUninit`: written, then read.
pub fn union_maybe_uninit(values: &mut [u32]) {
    for value in values {
        let mut slot = std::mem::MaybeUninit::<[u32; 2]>::uninit();
        slot.write([*value, value.wrapping_mul(3)]);
        let pair = unsafe { slot.assume_init() };
        *value = pair[0] ^ pair[1];
    }
}

/// `mem::zeroed`, then a field set.
pub fn union_zeroed(values: &mut [u32]) {
    for value in values {
        let mut pair: (u32, f32) = unsafe { std::mem::zeroed() };
        pair.0 ^= *value;
        *value = pair.0.wrapping_add(pair.1.to_bits());
    }
}

/// A union written in one branch only, then read through the field last
/// written (the others' bytes aren't all initialized).
pub fn union_branch(values: &mut [u64]) {
    for value in values {
        let mut tagged = Tagged { tag: 0, value: Parts { wide: *value } };
        if *value & 1 == 1 {
            tagged.tag = 1;
            tagged.value = Parts { half: 0xBEEF };
        }
        *value = if tagged.tag == 1 { u64::from(unsafe { tagged.value.half }) } else { unsafe { tagged.value.wide } };
    }
}

/// A union written through a pointer to one of its fields.
pub fn union_pointer(values: &mut [u32]) {
    for value in values {
        let mut cast = Cast { words: [*value, 0, 0, 0] };
        let floats = unsafe { &mut cast.floats } as *mut [f32; 4] as *mut f32;
        unsafe { *floats.cast::<u32>() ^= 0xFF };
        *value = unsafe { cast.words[0] };
    }
}

/// Writes through a pointer cast to data of another type: a byte of a
/// number, through a view of its bytes.
pub fn union_view_write(values: &mut [u32]) {
    for value in values {
        let mut number = *value;
        let bytes = &mut number as *mut u32 as *mut [u8; 4];
        unsafe { (*bytes)[1] = 0xA5 };
        *value = number;
    }
}

/// `ultraviolet`'s wide vectors, which `wide` and `safe_arch` build on
/// `MaybeUninit` and SSE: four lengths at once, lanes summed.
pub fn union_wide(values: &mut [f32]) {
    for value in values {
        let v = ultraviolet::Vec3x4::splat(ultraviolet::Vec3::new(*value, 1.0, -2.0));
        let lengths: [f32; 4] = v.mag().into();
        *value = lengths[0] + lengths[3];
    }
}

// Pointers (development code): slice iterators over arrays and read-only
// slices, element pointers moved along an array, pointer comparisons and
// differences, byte pointers moved along a buffer, and references chosen at
// run time among an array's elements.

/// An array's elements summed through its iterator.
pub fn ptr_iter_sum(values: &mut [u32]) {
    for value in values {
        let parts = [*value, *value >> 8, *value >> 16, value.rotate_left(5)];
        *value = parts.iter().fold(0u32, |sum, part| sum.wrapping_add(*part));
    }
}

/// Each element of an array changed through its mutable iterator.
pub fn ptr_iter_mut(values: &mut [u32]) {
    for value in values {
        let mut parts = [*value, *value ^ 0xFF, value.wrapping_mul(3)];
        for part in &mut parts {
            *part = part.rotate_left(3);
        }
        *value = parts[0] ^ parts[1] ^ parts[2];
    }
}

/// Backwards through a mutable iterator.
pub fn ptr_iter_rev(values: &mut [u64]) {
    for value in values {
        let mut parts = [*value, *value >> 1, *value >> 2];
        let mut carry = 1u64;
        for part in parts.iter_mut().rev() {
            *part = part.wrapping_add(carry);
            carry = *part & 1;
        }
        *value = parts[0] ^ parts[1].rotate_left(7) ^ parts[2].rotate_left(13);
    }
}

/// A read-only slice parameter walked by its iterator inside each element.
pub fn ptr_table_fold(values: &mut [u32], table: &[u32]) {
    for value in values {
        *value = table.iter().fold(*value, |acc, &t| acc.rotate_left(1) ^ t);
    }
}

/// `as_ptr`, `add` and reads.
pub fn ptr_add(values: &mut [u32]) {
    for value in values {
        let parts = [*value, *value >> 4, *value >> 8, *value >> 12];
        let p = parts.as_ptr();
        *value = unsafe { *p.add(1) ^ *p.add(3) };
    }
}

/// Writes through `as_mut_ptr` and `add`, and the distance between two
/// pointers.
pub fn ptr_write_distance(values: &mut [u32]) {
    for value in values {
        let mut parts = [*value; 4];
        let start = parts.as_mut_ptr();
        let at = unsafe { start.add((*value & 3) as usize) };
        unsafe { *at = 0 };
        let distance = unsafe { at.offset_from(start) } as u32;
        *value = parts[0] ^ parts[1] ^ parts[2] ^ parts[3] ^ distance << 28;
    }
}

/// Pointers compared.
pub fn ptr_compare(values: &mut [u32]) {
    for value in values {
        let parts = [*value, 1, 2];
        let a = parts.as_ptr();
        let b = unsafe { a.add((*value % 2) as usize) };
        *value = u32::from(a == b) | u32::from(a < b) << 1 | u32::from(b == unsafe { a.add(1) }) << 2;
    }
}

/// Unaligned reads from a byte buffer at constant offsets, as hash
/// functions read their input.
pub fn ptr_bytes(values: &mut [u64]) {
    for value in values {
        let bytes = value.to_le_bytes();
        let p = bytes.as_ptr();
        let low = unsafe { p.cast::<u32>().read_unaligned() };
        let middle = unsafe { p.add(2).cast::<u32>().read_unaligned() };
        *value = u64::from(low) << 32 | u64::from(middle);
    }
}

/// A `u32` read at a byte offset known only at run time (0, 4, 1 or 3, from
/// the top bits): on the GPU where it falls on a group of four bytes;
/// elsewhere the GPU's check fails and the CPU reads it.
pub fn ptr_runtime_offset(values: &mut [u64]) {
    for value in values {
        let bytes = value.to_le_bytes();
        let at = [0usize, 4, 1, 3][(*value >> 62) as usize];
        let word = unsafe { bytes.as_ptr().add(at).cast::<u32>().read_unaligned() };
        *value = u64::from(word);
    }
}

/// An array split in two (`split_at`, a slice from a pointer and a length).
pub fn ptr_split(values: &mut [u32]) {
    for value in values {
        let parts = [*value, *value >> 3, *value >> 6, *value >> 9, *value >> 12];
        let (head, tail) = parts.split_at(2);
        *value = head[1] ^ tail[0] ^ tail[2].rotate_left(tail.len() as u32);
    }
}

/// A reference chosen at run time among an array's elements.
pub fn ptr_choose(values: &mut [u32]) {
    for value in values {
        let mut parts = [*value, 7, 9];
        let chosen = if *value & 1 == 0 { &mut parts[0] } else { &mut parts[2] };
        *chosen = chosen.wrapping_add(100);
        *value = parts[0] ^ parts[1] ^ parts[2];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> Vec<u32> {
        vec![0, 1, 2, u32::MAX - 1, u32::MAX]
    }

    fn map(value: u32) -> u32 {
        value.wrapping_mul(3).wrapping_add(7)
    }

    #[test]
    fn manual_iterator_keeps_its_changed_start() {
        let mut values = [42; 4];
        range_advanced(&mut values);
        assert_eq!(values, [42, 1, 2, 3]);
    }

    #[test]
    fn maps_agree() {
        let expected: Vec<u32> = input().into_iter().map(map).collect();
        for f in [
            transform,
            transform_iter_mut,
            transform_indexed,
            transform_rayon,
        ] {
            let mut values = input();
            f(&mut values);
            assert_eq!(values, expected);
        }
        let mut values = input();
        apply(&mut values, map);
        assert_eq!(values, expected);
    }

    fn mapped(f: fn(&mut [u32]), mut values: Vec<u32>) -> Vec<u32> {
        f(&mut values);
        values
    }

    #[test]
    fn composed_maps() {
        let chain = |v: u32| v.wrapping_mul(15).wrapping_add(33);
        let expected: Vec<u32> = input().into_iter().map(chain).collect();
        assert_eq!(mapped(affine_chain, input()), expected);

        let expected: Vec<u32> = input().into_iter().map(|v| v.wrapping_mul(2)).collect();
        assert_eq!(mapped(double, input()), expected);
        assert_eq!(mapped(fill, input()), [42; 5]);
        // Small inputs: `plain_ops` panics on overflow in debug builds.
        assert_eq!(mapped(plain_ops, vec![0, 1, 2]), [7, 10, 13]);
    }

    #[test]
    fn single_slice_rejections_behave_like_ordinary_rust() {
        assert_eq!(mapped(square, vec![3, 1 << 16]), [9, 0]);
        assert_eq!(mapped(clamp, vec![3, 10, 9]), [3, 9, 9]);
        assert_eq!(mapped(reciprocal, vec![1, 3, 200]), [100, 33, 0]);
        assert_eq!(mapped(with_helper, vec![1, u32::MAX]), [3, u32::MAX - 2]);
        assert_eq!(mapped(outside_factor, vec![1, 2]), [3, 6]);
        assert_eq!(mapped(two_stores, vec![0, u32::MAX]), [2, 0]);
        assert_eq!(mapped(until_zero, vec![1, 0, 2]), [3, 0, 2]);
        assert_eq!(mapped(reversed, vec![1, 2]), [3, 6]);
        assert_eq!(mapped(two_loops, vec![5, 6]), [1, 1]);
        assert_eq!(mapped(numbered, vec![10, 10, 10]), [10, 11, 12]);
        assert_eq!(mapped(reassigned, vec![1, 2]), [1, 2]);
    }

    fn passes(f: fn(u32) -> u32, passes: u32, values: Vec<u32>) -> Vec<u32> {
        values
            .into_iter()
            .map(|mut v| {
                for _ in 0..passes {
                    v = f(v);
                }
                v
            })
            .collect()
    }

    #[test]
    fn repeated_maps_behave_like_ordinary_rust() {
        let mut values = input();
        repeat_fixed(&mut values);
        assert_eq!(values, passes(map, 4, input()));

        let composed = |v| map(v).wrapping_mul(2);
        for count in [0, 1, 3] {
            let mut values = input();
            repeat_composed(&mut values, count);
            assert_eq!(values, passes(composed, count, input()));
        }

        let chain = |v: u32| v.wrapping_mul(15).wrapping_add(33);
        let mut values = input();
        repeat_named(&mut values, 3);
        assert_eq!(values, passes(chain, 3, input()));

        let mut values = input();
        repeat_helper(&mut values, 2);
        assert_eq!(values, passes(|v| v.wrapping_mul(3), 2, input()));

        let mut values = input();
        repeat_from_one(&mut values, 3);
        assert_eq!(values, passes(map, 2, input()));
        let mut values = input();
        repeat_from_one(&mut values, 0);
        assert_eq!(values, input());

        let mut values = input();
        repeat_after_first(&mut values, 3);
        assert_eq!(values, passes(map, 2, input()));

        let mut values = input();
        repeat_reassigned(&mut values, 5);
        assert_eq!(values, passes(map, 2, input()));

        let mut values = input();
        repeat_nested(&mut values, 3);
        assert_eq!(values, passes(map, 6, input()));
    }

    #[test]
    fn repeat_applies_transform_each_pass() {
        let mut values = input();
        repeat(&mut values, 3);
        let expected: Vec<u32> = input().into_iter().map(|v| map(map(map(v)))).collect();
        assert_eq!(values, expected);
    }

    #[test]
    fn add_into_stops_at_the_shortest_slice() {
        let mut output = [9; 4];
        add_into(&mut output, &[1, u32::MAX, 3], &[1, 2, 3, 4]);
        assert_eq!(output, [2, 1, 6, 9]);
    }

    #[test]
    fn reductions() {
        assert_eq!(wrapping_sum(&[u32::MAX, 2]), 1);
        assert_eq!(wrapping_sum(&[]), 0);
        assert_eq!(minimum(&[5, 3, 9]), Some(3));
        assert_eq!(minimum(&[]), None);
    }

    #[test]
    fn smooth_weights_neighbors() {
        let mut output = [0; 2];
        smooth(&[4, 8, 12, 16], &mut output);
        assert_eq!(output, [8, 12]);
    }

    #[test]
    fn rejections_behave_like_ordinary_rust() {
        let mut values = vec![1, 2, 3];
        prefix_sum(&mut values);
        assert_eq!(values, [1, 3, 6]);

        let mut values = vec![1, 2];
        checked_increment(&mut values);
        assert_eq!(values, [2, 3]);

        let mut values = vec![9, 10];
        divide(&mut values, 3);
        assert_eq!(values, [3, 3]);

        let before = counted_calls();
        let mut values = vec![1, 2];
        counted(&mut values);
        assert_eq!(values, [2, 3]);
        assert_eq!(counted_calls() - before, 2);
    }

    #[test]
    #[should_panic]
    fn divide_by_zero_panics() {
        divide(&mut [1], 0);
    }
}
