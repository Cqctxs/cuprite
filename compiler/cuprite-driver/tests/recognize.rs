//! M2 and M3: the recognizer finds the probe crate's maps and repeated maps
//! on its own, rejects everything else with a reason, and `CUPRITE_AUTO=1`
//! rewrites exactly the accepted functions, with results identical to the
//! CPU's.

mod support;

use support::{run, text, Probes, NO_PROFILE};

/// Verdicts that do not depend on the build profile.
const COMMON: &[(&str, &str)] = &[
    ("indexed_grid", "candidate: map over `[u64]` reading `width`"),
    ("indexed_zip_rayon", "candidate: map over `[u64]` zipped with `offsets`"),
    ("indexed_reverse", "rejected: iterates over something other than the slice parameter"),
    ("union_transmute", "candidate: map over `[u64]`"),
    ("ptr_runtime_offset", "candidate: map over `[u64]`"),
    ("ptr_bytes", "candidate: map over `[u64]`"),
    ("ptr_add", "candidate: map over `[u32]`"),
    ("ptr_choose", "candidate: map over `[u32]`"),
    ("ptr_compare", "candidate: map over `[u32]`"),
    ("ptr_iter_mut", "candidate: map over `[u32]`"),
    ("ptr_iter_rev", "candidate: map over `[u64]`"),
    ("ptr_iter_sum", "candidate: map over `[u32]`"),
    ("ptr_table_fold", "candidate: map over `[u32]` indexing `table`"),
    ("ptr_write_distance", "candidate: map over `[u32]`"),
    ("struct_array_loop", "candidate: map over `[Particle]`"),
    ("<Cast as std::clone::Clone>::clone", "rejected: takes `&Cast`, not a `&mut` slice"),
    ("<Parts as std::clone::Clone>::clone", "rejected: takes `&Parts`, not a `&mut` slice"),
    ("<Storage as std::clone::Clone>::clone", "rejected: takes `&Storage`, not a `&mut` slice"),
    ("<Tagged as std::clone::Clone>::clone", "rejected: takes `&Tagged`, not a `&mut` slice"),
    ("pointer_write", "candidate: map over `[u64]`"),
    ("union_branch", "candidate: map over `[u64]`"),
    ("union_cast", "candidate: map over `[f32]`"),
    ("union_maybe_uninit", "candidate: map over `[u32]`"),
    ("union_partial", "candidate: map over `[u64]`"),
    ("union_pointer", "candidate: map over `[u32]`"),
    ("union_storage", "candidate: map over `[u64]`"),
    ("union_view_write", "candidate: map over `[u32]`"),
    ("union_wide", "candidate: map over `[f32]`"),
    ("struct_checked", "candidate: map over `[(u32, u32)]` also writing `counts`"),
    ("<Flagged as std::clone::Clone>::clone", "rejected: takes `&Flagged`, not a `&mut` slice"),
    ("<Flagged as std::cmp::PartialEq>::eq", "rejected: takes `&Flagged`, not a `&mut` slice"),
    ("<Flagged as std::fmt::Debug>::fmt", "rejected: takes `&Flagged`, not a `&mut` slice"),
    ("<Padded as std::clone::Clone>::clone", "rejected: takes `&Padded`, not a `&mut` slice"),
    ("<Padded as std::cmp::PartialEq>::eq", "rejected: takes `&Padded`, not a `&mut` slice"),
    ("<Padded as std::fmt::Debug>::fmt", "rejected: takes `&Padded`, not a `&mut` slice"),
    ("<Particle as std::clone::Clone>::clone", "rejected: takes `&Particle`, not a `&mut` slice"),
    ("<Particle as std::cmp::PartialEq>::eq", "rejected: takes `&Particle`, not a `&mut` slice"),
    ("<Particle as std::fmt::Debug>::fmt", "rejected: takes `&Particle`, not a `&mut` slice"),
    ("<Vec3 as std::clone::Clone>::clone", "rejected: takes `&Vec3`, not a `&mut` slice"),
    ("<Vec3 as std::cmp::PartialEq>::eq", "rejected: takes `&Vec3`, not a `&mut` slice"),
    ("<Vec3 as std::fmt::Debug>::fmt", "rejected: takes `&Vec3`, not a `&mut` slice"),
    ("<Widths as std::clone::Clone>::clone", "rejected: takes `&Widths`, not a `&mut` slice"),
    ("<Widths as std::cmp::PartialEq>::eq", "rejected: takes `&Widths`, not a `&mut` slice"),
    ("<Widths as std::fmt::Debug>::fmt", "rejected: takes `&Widths`, not a `&mut` slice"),
    ("struct_each", "candidate: map over `[Vec3]` reading `scale`"),
    ("struct_flagged", "rejected: iterates over `[Flagged]`, whose element holds `bool`"),
    ("struct_lengths", "candidate: map over `[f32]` zipped with `vectors`"),
    ("struct_mixed", "candidate: map over `[Widths]`"),
    ("struct_one_field", "candidate: map over `[Particle]`"),
    ("struct_padded", "rejected: iterates over `[Padded]`, whose element has padding"),
    ("struct_par", "candidate: map over `[Vec3]` also writing `norms`"),
    ("struct_particles", "candidate: map over `[Particle]` reading `dt`"),
    ("struct_pixels", "candidate: map over `[[u8; 4]]` reading `amount`"),
    ("struct_read_second", "candidate: map over `[f64]` also writing `other`"),
    ("struct_replace", "candidate: map over `[Vec3]`"),
    ("struct_simulate", "candidate: `struct_step` over `[Particle]`, repeated `steps` times"),
    ("struct_split", "candidate: map over `[f32]` also writing `ys` zipped with `vectors`"),
    ("struct_step", "candidate: map over `[Particle]`"),
    ("struct_table", "rejected: takes `table`, a slice of `Vec3`, without zipping it; only slices of numbers can be indexed"),
    ("struct_three", "candidate: map over `[u32]` also writing `b`, `c`"),
    ("struct_tuples", "candidate: map over `[(u32, f32)]`"),
    ("struct_unused_output", "rejected: takes `other` as a `&mut` slice without iterating it alongside the first"),
    ("noise_grid_prepared", "candidate: map over `[f32]` indexing `perlin` reading `width`, `scale`, `perlin`"),
    ("noise_grid", "candidate: map over `[f32]` reading `width`, `scale` with host-initialized tables"),
    ("noise_grid_rayon", "candidate: map over `[f32]` reading `width`, `scale` with host-initialized tables"),
    ("noise_row", "candidate: map over `[f32]` reading `y` with host-initialized tables"),
    ("build_table", "rejected: takes `u32`, not a `&mut` slice"),
    ("table_builds", "rejected: takes no parameters; the first must be a `&mut` slice"),
    ("built_lookup", "candidate: map over `[u32]` reading `seed` with host-initialized tables"),
    ("noise_fbm", "rejected: takes `&noise::Fbm<noise::Perlin>` as `fbm`, which a kernel can't take"),
    ("nested_lookup", "candidate: map over `[u32]` indexing `tables`, `offsets` reading `tables`"),
    ("bf16_round_trip", "candidate: map over `[f32]`"),
    ("clamp_unit", "rejected: takes `&mut f32`, not a `&mut` slice"),
    ("each_affine", "candidate: map over `[u32]`"),
    ("each_counter", "rejected: passes `for_each` a closure that changes what it captures, which carries a value from one element to the next"),
    ("each_function", "candidate: map over `[f32]`"),
    ("each_saxpy", "candidate: map over `[f32]` zipped with `x` reading `a`"),
    ("each_setup", "candidate: map over `[f64]` reading `scale`"),
    ("each_then_more", "rejected: uses `core::slice::<impl [u32]>::first_mut` after the loop"),
    ("par_saxpy", "candidate: map over `[f32]` zipped with `x` reading `a`"),
    ("apply_once", "rejected: is generic"),
    ("apply_twice", "rejected: is generic"),
    ("halve", "rejected: takes `f32`, not a `&mut` slice"),
    ("closure_affine", "candidate: map over `[f32]` reading `scale`, `offset`"),
    ("closure_counter", "candidate: map over `[u32]`"),
    ("closure_generic", "candidate: map over `[f32]` reading `add`"),
    ("closure_in_body", "candidate: map over `[u32]` reading `step`"),
    ("closure_move", "candidate: map over `[i32]` reading `bias`"),
    ("closure_once", "candidate: map over `[u32]` reading `mask`"),
    ("closure_pair", "candidate: map over `[u32]` reading `other`"),
    ("closure_table", "candidate: map over `[u32]` indexing `table`"),
    ("function_item", "candidate: map over `[f32]`"),
    ("<Adjust as std::clone::Clone>::clone", "rejected: takes `&Adjust`, not a `&mut` slice"),
    ("Scale::apply", "rejected: takes `&Scale`, not a `&mut` slice"),
    ("add_bytes", "candidate: map over `[u8]` reading `amount`"),
    ("add_into", "candidate: map over `[u32]` zipped with `a`, `b`"),
    ("add_pairs", "candidate: map over `[u32]` zipped with `a`, `b`"),
    ("adjust", "candidate: map over `[f32]` reading `settings`"),
    ("adjust_by_value", "candidate: map over `[f32]` reading `settings`, `extra`"),
    ("affine_chain", "candidate: map over `[u32]`"),
    ("apply", "rejected: takes `fn(u32) -> u32` as `f`, which a kernel can't take"),
    ("asserted_halves", "candidate: map over `[u32]`"),
    ("bump", "rejected: takes `&mut f32`, not a `&mut` slice"),
    ("bump_twice", "candidate: map over `[f32]`"),
    ("checked_increment", "candidate: map over `[u32]`"),
    ("clamp", "candidate: map over `[u32]`"),
    ("clamp_range", "candidate: map over `[f32]` reading `low`, `high`"),
    ("collatz_steps", "candidate: map over `[u32]`"),
    ("conditional_scale", "candidate: map over `[f32]` reading `double`"),
    ("count_halvings", "rejected: calls `halvings`, which calls `halvings` recursively"),
    ("counted", "rejected: reads a static that can change (`CALLS`)"),
    ("counted_calls", "rejected: takes no parameters; the first must be a `&mut` slice"),
    ("cross_dot", "candidate: map over `[f32]`"),
    ("damp", "candidate: map over `[f32]`"),
    ("div_mod", "candidate: map over `[i32]` reading `divisor`"),
    ("divide", "candidate: map over `[u32]` reading `divisor`"),
    ("double", "candidate: map over `[u32]`"),
    ("fill", "candidate: map over `[u32]`"),
    ("float_rem", "rejected: uses `%` on floats, which has no exact GPU version yet"),
    ("generic_twice", "candidate: map over `[f32]`"),
    ("halves", "rejected: takes `u32`, not a `&mut` slice"),
    ("halvings", "rejected: takes `u32`, not a `&mut` slice"),
    ("hash_bytes", "candidate: map over `[u8]` reading `seed`"),
    ("invert", "rejected: iterates over `[bool]`, whose element holds `bool`"),
    ("levels", "candidate: map over `[u8]`"),
    ("lookup", "candidate: map over `[u8]` indexing `table`"),
    ("lookup_wrapped", "candidate: map over `[f32]` indexing `table`"),
    ("minimum", "rejected: takes `&[u32]`, not a `&mut` slice"),
    ("mix_wide", "candidate: map over `[i64]` reading `shift`, `bias`"),
    ("ni_div_floor", "candidate: map over `[i32]` reading `divisor`"),
    ("ni_gcd", "candidate: map over `[u32]` reading `other`"),
    // Arrays and bit reinterpretation.
    ("array_bytes", "candidate: map over `[u32]`"),
    ("array_const_table", "candidate: map over `[u32]`"),
    ("array_gradients", "candidate: map over `[f32]`"),
    ("array_histogram", "candidate: map over `[u32]`"),
    ("array_lookup", "candidate: map over `[u32]` reading `index`"),
    ("array_matrix", "candidate: map over `[u32]` reading `m`"),
    ("array_patterns", "candidate: map over `[u32]`"),
    ("array_poly", "candidate: map over `[f32]` reading `coeffs`"),
    ("float_bits", "candidate: map over `[u32]`"),
    ("float_exponent", "candidate: map over `[f64]`"),
    ("transmute_halves", "candidate: map over `[u32]`"),
    ("transmute_struct", "candidate: map over `[u64]`"),
    // Enums.
    ("<Op as std::clone::Clone>::clone", "rejected: takes `&Op`, not a `&mut` slice"),
    ("area", "rejected: takes `Shape`, not a `&mut` slice"),
    ("checked_half", "rejected: takes `u32`, not a `&mut` slice"),
    ("enum_char", "candidate: map over `[u32]`"),
    ("enum_inner_for", "candidate: map over `[u32]`"),
    ("enum_iter_sum", "candidate: map over `[u32]`"),
    ("enum_match", "candidate: map over `[f32]`"),
    ("enum_nonzero", "candidate: map over `[u32]`"),
    ("enum_option", "candidate: map over `[u32]`"),
    ("enum_ordering", "candidate: map over `[i32]` reading `limit`"),
    ("enum_partial_cmp", "candidate: map over `[f32]`"),
    ("enum_table", "candidate: map over `[u32]`"),
    ("enum_unwrap", "candidate: map over `[u32]` reading `divisor`"),
    // SIMD.
    ("detect_f16c", "candidate: map over `[u32]` with the host's CPU features"),
    ("detect_shuffle", "candidate: map over `[u32]` with the host's CPU features"),
    ("half_bits_f16c", "rejected: takes `f32`, not a `&mut` slice"),
    ("reverse_ssse3", "rejected: takes `u32`, not a `&mut` slice"),
    ("sse_convert", "candidate: map over `[u32]`"),
    ("sse_dot", "candidate: map over `[f32]`"),
    ("sse_integers", "candidate: map over `[u32]`"),
    ("sse_min_mask", "candidate: map over `[u32]`"),
    ("sse_mix", "candidate: map over `[u32]`"),
    ("pointer_views", "candidate: map over `[u64]`"),
    // 128-bit integers.
    ("wide_bits", "candidate: map over `[u64]`"),
    ("wide_divide", "candidate: map over `[u64]` reading `divisor`"),
    ("wide_float", "candidate: map over `[u64]`"),
    ("wide_mul_hash", "candidate: map over `[u64]`"),
    ("wide_signed", "candidate: map over `[i64]`"),
    // The exact intrinsics.
    ("exact_copysign", "candidate: map over `[f32]`"),
    ("exact_float_to_int", "candidate: map over `[u32]`"),
    ("exact_funnel", "candidate: map over `[u32]`"),
    ("exact_hints", "candidate: map over `[u32]`"),
    ("exact_int_minmax", "candidate: map over `[i32]`"),
    ("exact_minimum", "candidate: map over `[u32]`"),
    ("exact_products", "candidate: map over `[u64]`"),
    ("exact_reverse", "candidate: map over `[u32]`"),
    ("exact_round", "candidate: map over `[f32]`"),
    ("exact_round_f64", "candidate: map over `[f64]`"),
    ("exact_saturating", "candidate: map over `[i32]`"),
    ("exact_saturating_i64", "candidate: map over `[i64]`"),
    ("exact_saturating_u8", "candidate: map over `[u8]`"),
    ("exact_swap_eq", "candidate: map over `[u32]`"),
    ("normalize_range", "candidate: map over `[f32]` reading `low`, `high`"),
    ("normalized_y", "candidate: map over `[f32]`"),
    ("numbered", "rejected: carries a value from one element to the next"),
    ("outside_factor", "candidate: map over `[u32]`"),
    ("palette_blend", "candidate: map over `[f32]` zipped with `others`"),
    ("palette_mix", "candidate: map over `[f32]` reading `red`, `green`, `blue`"),
    ("plain_ops", "candidate: map over `[u32]`"),
    ("prefix_sum", "rejected: indexes the output with a range other than `0usize..end`"),
    ("quantize", "candidate: map over `[i16]` reading `step`"),
    ("reassigned", "rejected: reassigns its parameter `values`"),
    ("reciprocal", "candidate: map over `[u32]`"),
    ("relu", "candidate: map over `[f32]`"),
    ("repeat", "candidate: `transform` over `[u32]`, repeated `passes` times"),
    ("repeat_after_first", "rejected: computes values in the loop body"),
    ("repeat_composed", "candidate: `transform` then `double` over `[u32]`, repeated `passes` times"),
    ("repeat_damp", "candidate: `damp` then `relu` over `[f32]`, repeated `passes` times"),
    ("repeat_fixed", "candidate: `transform` over `[u32]`, repeated 4 times"),
    ("repeat_from_one", "rejected: counts passes from 1, not 0"),
    ("repeat_helper", "candidate: `with_helper` over `[u32]`, repeated `passes` times"),
    ("repeat_named", "candidate: `affine_chain` over `[u32]`, repeated `passes` times"),
    ("repeat_nested", "rejected: calls `repeat`, which is not a recognized map"),
    ("repeat_reassigned", "rejected: reassigns its parameter `passes`"),
    ("reversed", "rejected: iterates over something other than the slice parameter"),
    ("rounded_box", "candidate: map over `[f32]` reading `size`, `rounding`"),
    ("saxpy", "candidate: map over `[f32]` zipped with `x` reading `a`"),
    ("scale_offset", "candidate: map over `[f32]` reading `scale`, `offset`"),
    ("scaled", "candidate: map over `[f64]`"),
    ("scene_distances", "candidate: map over `[f32]`"),
    ("simd_roots", "candidate: map over `[f32]`"),
    ("smooth", "rejected: takes `&[u32]`, not a `&mut` slice"),
    ("soft_root", "candidate: map over `[f64]`"),
    ("square", "candidate: map over `[u32]`"),
    ("square_wide", "candidate: map over `[i64]`"),
    ("sr_divide", "candidate: map over `[u32]` reading `divisor`"),
    ("swap_halves", "candidate: map over `[u32]`"),
    ("transform", "candidate: map over `[u32]`"),
    ("transform_indexed", "candidate: map over `[u32]` for 0..len"),
    ("range_prefix", "candidate: map over `[u32]` for 0..`count` indexing `input` reading `count`"),
    ("range_fixed", "candidate: map over `[u32]` for 0..4"),
    ("range_pairs", "candidate: map over `[(u32, u32)]` for 0..len reading `bias`"),
    ("range_carried", "rejected: carries a value from one element to the next"),
    ("range_computed", "rejected: uses a computed range end"),
    ("range_advanced", "rejected: drives the range iterator manually"),
    ("range_scatter", "rejected: accesses the output outside the current range index"),
    ("range_neighbor", "rejected: accesses the output outside the current range index"),
    ("range_changed", "rejected: accesses the output outside the current range index"),
    ("range_offset", "rejected: indexes the output with a range other than `0usize..end`"),
    ("transform_iter_mut", "candidate: map over `[u32]`"),
    ("transform_rayon", "candidate: map over `[u32]`"),
    ("triple", "rejected: takes `u32`, not a `&mut` slice"),
    ("twice", "rejected: is generic"),
    ("two_loops", "rejected: contains more than one loop"),
    ("two_stores", "candidate: map over `[u32]`"),
    ("until_zero", "rejected: leaves the loop early"),
    ("uv_cross_dot", "candidate: map over `[f32]`"),
    ("uv_lengths", "candidate: map over `[f32]`"),
    ("uv_normalized_y", "candidate: map over `[f32]`"),
    ("vector_lengths", "candidate: map over `[f32]`"),
    ("weighted", "candidate: map over `[f64]` zipped with `weights`"),
    ("with_helper", "candidate: map over `[u32]`"),
    ("wrapping_sum", "rejected: takes `&[u32]`, not a `&mut` slice"),
    // Held out after the five census steps.
    ("kurbo_affine_points", "candidate: map over `[kurbo::Point]`"),
    ("kurbo_lerp_points", "candidate: map over `[kurbo::Point]`"),
    ("dasp_gain", "candidate: map over `[i16]` reading `gain`"),
    ("dasp_to_float", "candidate: map over `[f32]` zipped with `samples`"),
    ("dasp_to_i16", "candidate: map over `[i16]` zipped with `samples`"),
    ("dasp_u8_to_i16", "candidate: map over `[i16]` zipped with `samples`"),
    ("kurbo_affine", "candidate: map over `[f64]` also writing `ys`"),
    ("kurbo_cubic", "candidate: map over `[f64]` also writing `ys`"),
    ("kurbo_inside", "candidate: map over `[u8]` zipped with `xs`, `ys`"),
    ("kurbo_length", "candidate: map over `[f64]` zipped with `ys`"),
    ("oorandom_64", "candidate: map over `[u64]`"),
    ("oorandom_draws", "candidate: map over `[u32]`"),
    ("oorandom_float", "candidate: map over `[f32]` zipped with `seeds`"),
    ("oorandom_range", "candidate: map over `[u32]`"),
    ("xxh3_keys", "rejected: calls `xxhash_rust::xxh3::xxh3_64`, which makes a function pointer (`for<'a, 'b> fn(&'a [u8], u64, &'b [u8]) -> u64`)"),
];


/// rustc inlines differently in debug and release builds, which changes
/// where some refusals are found.
const DEBUG: &[(&str, &str)] = &[
    ("ptr_split", "rejected: calls `core::slice::<impl [u32]>::split_at`, which calls `core::slice::<impl [u32]>::split_at_unchecked`, which converts a pointer to `*mut ()`"),
    ("xxh32_keys", "rejected: calls `xxhash_rust::xxh32::xxh32`, which chooses between references at run time"),
    ("xxh64_keys", "rejected: calls `xxhash_rust::xxh64::xxh64`, which chooses between references at run time"),
    ("union_zeroed", "rejected: calls `std::mem::zeroed::<(u32, f32)>`, which calls `std::ptr::write_bytes::precondition_check`, which calls `std::ptr::const_ptr::<impl *const ()>::is_aligned_to`, which reinterprets bits as `usize` (a transmute)"),
    ("sr_div_rem", "candidate: map over `[u64]` reading `divisor`"),
    ("half_decode", "rejected: calls `<{closure} as std::ops::FnMut<((&mut f32, &u16),)>>::call_mut`, which calls `half::f16::to_f32`, which calls `half::binary16::arch::f16_to_f32`, which calls `half::binary16::arch::x86::f16_to_f32_x86_f16c`, which calls `std::arch::x86_64::_mm_cvtph_ps`, which uses `f16`, a number the kernel doesn't have"),
    ("half_encode", "candidate: map over `[u16]` zipped with `values` with the host's CPU features"),
    ("half_round_trip", "rejected: calls `half::f16::to_f32`, which calls `half::binary16::arch::f16_to_f32`, which calls `half::binary16::arch::x86::f16_to_f32_x86_f16c`, which calls `std::arch::x86_64::_mm_cvtph_ps`, which uses `f16`, a number the kernel doesn't have"),
    ("half_scale", "rejected: calls `half::f16::to_f32`, which calls `half::binary16::arch::f16_to_f32`, which calls `half::binary16::arch::x86::f16_to_f32_x86_f16c`, which calls `std::arch::x86_64::_mm_cvtph_ps`, which uses `f16`, a number the kernel doesn't have"),
    ("libm_atan2", "rejected: calls `libm::atan2f`, which calls `libm::atanf`, which calls `std::ptr::read_volatile::<f32>`, which calls `std::ptr::read_volatile::precondition_check`, which calls `std::ptr::const_ptr::<impl *const ()>::is_aligned_to`, which reinterprets bits as `usize` (a transmute)"),
    ("libm_cbrt", "rejected: calls `libm::cbrt`, which calls `libm::math::cbrt::cbrt_round`, which calls `<f64 as libm::math::support::float_traits::Float>::fma`, which calls `libm::fma`, which calls `libm::math::arch::x86::fma::fma`, which reads a static that can change (`libm::math::arch::x86::fma::fma::FUNC`)"),
    ("libm_exp", "rejected: calls `<{closure} as std::ops::FnMut<(&mut f64,)>>::call_mut`, which calls `libm::exp`, which calls `std::ptr::read_volatile::<f32>`, which calls `std::ptr::read_volatile::precondition_check`, which calls `std::ptr::const_ptr::<impl *const ()>::is_aligned_to`, which reinterprets bits as `usize` (a transmute)"),
    ("libm_pow", "rejected: calls `libm::powf`, which calls `libm::sqrtf`, which calls `libm::math::arch::x86::sqrtf`, which uses inline assembly"),
    ("libm_sin", "rejected: calls `libm::sinf`, which calls `std::ptr::read_volatile::<f32>`, which calls `std::ptr::read_volatile::precondition_check`, which calls `std::ptr::const_ptr::<impl *const ()>::is_aligned_to`, which reinterprets bits as `usize` (a transmute)"),
    ("ni_sqrt", "rejected: calls `<u64 as num_integer::Roots>::sqrt`, which calls `<u64 as num_integer::Roots>::sqrt::go`, which calls `num_integer::roots::karatsuba_sqrt`, which calls `<u64 as num_integer::Roots>::sqrt` recursively"),
    ("palette_linear", "rejected: calls `palette::rgb::Rgb::into_linear::<f32>`, which calls `<palette::encoding::Srgb as palette::encoding::IntoLinear<f32, f32>>::into_linear`, which calls `<bool as palette::bool_mask::LazySelect<f32>>::lazy_select::<{closure@<palette::encoding::Srgb as palette::encoding::IntoLinear<f32, f32>>::into_linear::{closure#0}}, {closure@<palette::encoding::Srgb as palette::encoding::IntoLinear<f32, f32>>::into_linear::{closure#1}}>`, which calls `<{closure@<palette::encoding::Srgb as palette::encoding::IntoLinear<f32, f32>>::into_linear::{closure#1}} as std::ops::FnOnce<()>>::call_once`, which calls `<f32 as palette::num::Powf>::powf`, which calls `std::f32::<impl f32>::powf`, which uses the intrinsic `powf32`, which isn't exact on the GPU: the CPU calls the platform's math library, whose results the GPU can't reproduce bit for bit"),
    ("palette_saturation", "rejected: calls `<palette::Hsv as palette::FromColor<palette::rgb::Rgb>>::from_color`, which calls `<palette::Hsv as palette::convert::FromColorUnclamped<palette::rgb::Rgb>>::from_color_unclamped`, which calls `std::any::TypeId::of::<bool>`, which uses a constant holding a reference"),
];
const RELEASE: &[(&str, &str)] = &[
    ("ptr_split", "candidate: map over `[u32]`"),
    ("union_zeroed", "candidate: map over `[u32]`"),
    ("sr_div_rem", "candidate: map over `[u64]` reading `divisor`"),
    ("xxh32_keys", "rejected: calls `xxhash_rust::xxh32::xxh32`, which converts a pointer to `*const std::ptr::Unaligned<u32>`"),
    ("xxh64_keys", "rejected: calls `xxhash_rust::xxh64::xxh64`, which converts a pointer to `*const std::ptr::Unaligned<u64>`"),
    ("half_decode", "rejected: calls `<{closure} as std::ops::FnMut<((&mut f32, &u16),)>>::call_mut`, which calls `half::binary16::arch::x86::f16_to_f32_x86_f16c`, which uses `f16`, a number the kernel doesn't have"),
    ("half_encode", "candidate: map over `[u16]` zipped with `values` with the host's CPU features"),
    ("half_round_trip", "rejected: calls `half::f16::to_f32`, which calls `half::binary16::arch::f16_to_f32`, which calls `half::binary16::arch::x86::f16_to_f32_x86_f16c`, which uses `f16`, a number the kernel doesn't have"),
    ("half_scale", "rejected: calls `half::f16::to_f32`, which calls `half::binary16::arch::f16_to_f32`, which calls `half::binary16::arch::x86::f16_to_f32_x86_f16c`, which uses `f16`, a number the kernel doesn't have"),
    ("libm_atan2", "rejected: calls `libm::atan2f`, which calls `libm::atanf`, which uses the intrinsic `volatile_load`, which accesses memory as volatile"),
    ("libm_cbrt", "rejected: calls `libm::cbrt`, which calls `libm::math::cbrt::cbrt_round`, which calls `<f64 as libm::math::support::float_traits::Float>::fma`, which calls `libm::fma`, which calls `libm::math::arch::x86::fma::fma`, which reads a static that can change (`libm::math::arch::x86::fma::fma::FUNC`)"),
    ("libm_exp", "rejected: calls `<{closure} as std::ops::FnMut<(&mut f64,)>>::call_mut`, which calls `libm::exp`, which uses the intrinsic `volatile_load`, which accesses memory as volatile"),
    ("libm_pow", "rejected: calls `libm::powf`, which uses inline assembly"),
    ("libm_sin", "rejected: calls `libm::sinf`, which calls `libm::math::rem_pio2f::rem_pio2f`, which calls `libm::math::rem_pio2_large::rem_pio2_large`, which indexes past the end of an array"),
    ("ni_sqrt", "candidate: map over `[u64]`"),
    ("palette_linear", "rejected: calls `palette::rgb::Rgb::into_linear::<f32>`, which calls `<palette::encoding::Srgb as palette::encoding::IntoLinear<f32, f32>>::into_linear`, which calls `<bool as palette::bool_mask::LazySelect<f32>>::lazy_select::<{closure@<palette::encoding::Srgb as palette::encoding::IntoLinear<f32, f32>>::into_linear::{closure#0}}, {closure@<palette::encoding::Srgb as palette::encoding::IntoLinear<f32, f32>>::into_linear::{closure#1}}>`, which calls `<{closure@<palette::encoding::Srgb as palette::encoding::IntoLinear<f32, f32>>::into_linear::{closure#1}} as std::ops::FnOnce<()>>::call_once`, which calls `<f32 as palette::num::Powf>::powf`, which uses the intrinsic `powf32`, which isn't exact on the GPU: the CPU calls the platform's math library, whose results the GPU can't reproduce bit for bit"),
    ("palette_saturation", "rejected: calls `<palette::Hsv as palette::FromColor<palette::rgb::Rgb>>::from_color`, which calls `<palette::Hsv as palette::convert::FromColorUnclamped<palette::rgb::Rgb>>::from_color_unclamped`, which uses a constant holding a reference"),
];

fn expected_report(profile: &[(&str, &str)]) -> String {
    let mut lines: Vec<String> = COMMON
        .iter()
        .chain(profile)
        .map(|(function, verdict)| format!("cuprite_probes::{function}: {verdict}"))
        .collect();
    lines.sort();
    lines.join("\n") + "\n"
}

fn candidates(profile: &[(&'static str, &str)]) -> Vec<&'static str> {
    COMMON
        .iter()
        .chain(profile)
        .filter(|(_, verdict)| verdict.starts_with("candidate"))
        .map(|&(function, _)| function)
        .collect()
}

/// The report with this crate's closures named without their location
/// (`{closure@probes/src/lib.rs:917:42}` becomes `{closure}`), which moves
/// whenever the probes above them change.
fn without_closure_locations(report: &str) -> String {
    let mut out = String::new();
    let mut rest = report;
    while let Some(start) = rest.find("{closure@probes") {
        out.push_str(&rest[..start]);
        out.push_str("{closure}");
        let end = rest[start..].find('}').map_or(rest.len(), |end| start + end + 1);
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

#[test]
fn the_report_matches_in_debug_and_release() {
    for (name, release, profile) in [
        ("report-debug", false, DEBUG),
        ("report-release", true, RELEASE),
    ] {
        let probes = Probes::new(name, release);
        probes.build(&["build", "--lib"]);
        assert_eq!(without_closure_locations(&probes.report()), expected_report(profile), "{name}");
    }
}

/// With `CUPRITE_AUTO=1`, exactly the candidates call the runtime.
#[test]
fn automatic_rewriting_touches_only_candidates() {
    for (name, release, profile) in [
        ("auto-debug", false, DEBUG),
        ("auto-release", true, RELEASE),
    ] {
        let probes = Probes::new(name, release)
            .with_runtime()
            .env("CUPRITE_AUTO", "1");
        probes.build(&["build", "--lib"]);
        let accepted = candidates(profile);
        for (function, _) in COMMON.iter().chain(profile) {
            let mir = probes.mir(function, "optimized");
            let prefix = mir.contains("cuprite_runtime::map_prefix");
            assert_eq!(prefix, matches!(*function, "range_prefix" | "range_fixed"), "{name}: {function}");
            let rewritten = mir.contains("cuprite_runtime::map_slice") || prefix;
            assert_eq!(rewritten, accepted.contains(function), "{name}: {function}");
            match *function {
                "range_prefix" | "indexed_grid" | "indexed_zip_rayon" | "noise_grid" | "noise_grid_rayon" | "noise_grid_prepared" => {
                    assert!(mir.contains(r"\nwrite_only yes\n"), "{name}: {function}");
                }
                "transform_indexed" | "range_fixed" | "range_pairs" | "noise_row" | "repeat" => {
                    assert!(mir.contains(r"\nwrite_only no\n"), "{name}: {function}");
                }
                _ => {}
            }
        }
    }
}

/// The checks program (`probes/src/bin/checks.rs`), built in one profile.
fn checks(name: &'static str, release: bool) -> std::path::PathBuf {
    let probes = Probes::new(name, release)
        .with_runtime()
        .env("CUPRITE_AUTO", "1");
    probes.build(&["build", "--bin", "checks"]);
    probes.exe("checks")
}

const FAILED_CHECK: &str = "-> cpu (a check failed on the GPU)";

/// Runtime calls the checks program makes.
const CHECK_CALLS: usize = 48;

/// Calls whose checks pass keep the GPU's results; calls where one fails
/// fall back to the CPU, which panics with the same message and leaves the
/// same values as plain Rust. Debug builds also check overflow, so 3 more
/// calls fail there. Includes held-out `num-integer` (floored division,
/// by a divisor and by zero, and GCDs) and `strength_reduce` (by a
/// divisor, a power of two and zero), and a closure indexing a captured
/// table, which may be empty, and an array indexed by a parameter, in
/// bounds and out, an `unwrap` that fails for a zero divisor, and a 128-bit
/// division by a parameter, which may be zero.
#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "needs an NVIDIA GPU; enable the gpu-tests feature"
)]
fn failed_checks_on_the_gpu_behave_like_the_cpu() {
    for (name, release, failed) in [("checks-debug", false, 21), ("checks-release", true, 18)] {
        let trace = run(&checks(name, release), true, &[]);
        let calls = trace.lines().filter(|line| line.starts_with("cuprite: ")).count();
        assert_eq!(calls, CHECK_CALLS, "{name}:\n{trace}");
        assert_eq!(trace.matches(FAILED_CHECK).count(), failed, "{name}:\n{trace}");
        assert_eq!(trace.matches("-> cpu (no work)").count(), 2, "{name}:\n{trace}");
        assert_eq!(trace.matches("-> cpu (range exceeds output length)").count(), 1, "{name}:\n{trace}");
        assert_eq!(trace.matches("-> gpu").count(), CHECK_CALLS - failed - 3, "{name}:\n{trace}");
    }
}

/// Without a GPU decision, every call runs the CPU code, with the same
/// outcomes.
#[test]
fn checks_match_the_cpu_when_the_runtime_declines() {
    let trace = run(&checks("checks-cpu", true), false, &[]);
    assert!(trace.lines().all(|line| line.ends_with(NO_PROFILE) || line.ends_with("-> cpu (no work)")
        || line.ends_with("-> cpu (range exceeds output length)")), "{trace}");
}

fn differential(name: &'static str) -> std::path::PathBuf {
    let probes = Probes::new(name, true)
        .with_runtime()
        .env("CUPRITE_AUTO", "1");
    probes.build(&["build", "--bin", "candidates"]);
    probes.exe("candidates")
}

/// Runtime calls the differential program makes with `passes` passes, for
/// each of its 10 lengths (`probes/src/bin/candidates.rs`): 6 repeated maps
/// with 13 passes (3 multiply-adds, `repeat_helper`, `repeat_damp` and
/// `struct_simulate`), and `repeat_fixed` with 4.
const REGIONS: [(u32, usize); 2] = [(13, 6), (4, 1)];
const LENGTHS: usize = 10;

#[test]
fn rewritten_candidates_match_the_cpu_when_the_runtime_declines() {
    let trace = run(&differential("differential-cpu"), false, &[]);
    assert!(
        trace
            .lines()
            .all(|line| line.ends_with(NO_PROFILE) || line.ends_with("-> cpu (no work)")),
        "{trace}"
    );
    // The declined repeated maps fall back to their CPU bodies, which call
    // the (rewritten) single maps, so only the counted passes are exact.
    for (passes, functions) in REGIONS {
        let calls = trace.matches(&format!("passes={passes} ")).count();
        assert_eq!(calls, functions * LENGTHS, "{passes} passes");
    }
}

/// Every non-empty call runs on the GPU, and each repeated map is one call
/// with all its passes: its CPU body, which would call the per-pass map
/// once per pass, never runs.
#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "needs an NVIDIA GPU; enable the gpu-tests feature"
)]
fn rewritten_candidates_match_the_cpu_on_the_gpu() {
    let trace = run(&differential("differential-gpu"), true, &[]);
    let non_empty = LENGTHS - 1;
    // 10 `u32` multiply-add maps; 3 repeated maps with 1 and 13 passes;
    // `repeat_fixed`; 7 general maps, `mix_wide` with 5 parameter choices,
    // 8 maps that call functions, 3 held-out `ultraviolet` maps, and
    // `repeat_helper` and `repeat_damp` with 1 and 13 passes. Then 10 maps
    // reading data, 2 of them twice; and 2 zipped with an input 3 shorter,
    // which have no work below 4 elements. Then 9 maps with closures, and
    // `ni_sqrt` (accepted in release builds). Then 5 maps with `for_each`,
    // and `par_saxpy`, zipped with an input 3 shorter. Then 11 maps with
    // arrays and bit reinterpretation, and `half`'s `bf16_round_trip`. Then 9
    // maps with enums. Then 9 with SIMD: `simd_roots`, 5 with SSE, 2 with
    // runtime feature detection, and `half`'s `half_encode`; and
    // `pointer_views`, reading through pointer casts. Then 4 with 128-bit
    // integers, and 14 with the exact intrinsics, and the held-out
    // `sr_div_rem` with 4 divisors. Then the held-out round after the census
    // steps: 4 maps with `dasp_sample`, 2 with `kurbo` and 4 with `oorandom`.
    // Then `kurbo`'s maps over two slices (one zipped with a slice 3
    // shorter) and over slices of `Point`. Then 14 maps over slices of
    // structs, tuples and arrays, and over several `&mut` slices, one of
    // them `struct_simulate` with 13 passes. Then 10 maps through unions, and
    // `pointer_write`, which writes through a pointer cast. Then 10 maps with
    // pointers and slice iterators, one of them twice (with an empty table),
    // and `struct_array_loop`.
    let with_work = LENGTHS - 3;
    let gpu_calls = 10 * non_empty + 3 * 2 * non_empty + non_empty + (7 + 5 + 8 + 3) * non_empty
        + with_work + LENGTHS + non_empty // parameter and constant ends, and conditional tuple writes
        + 2 * 2 * non_empty
        + 10 * non_empty
        + 2 * with_work
        + (9 + 1) * non_empty
        + 5 * non_empty
        + with_work
        + (11 + 1) * non_empty
        + 9 * non_empty
        + (9 + 1) * non_empty
        + 4 * non_empty
        + 14 * non_empty
        + 4 * non_empty
        + 10 * non_empty
        + 3 * non_empty
        + with_work
        + 14 * non_empty
        + 11 * non_empty
        + 12 * non_empty
        + 3 * non_empty + with_work // indexed grids at three widths and the shorter parallel zip
        + 6 * 5 + 1; // prepared generators, constructor maps, and the nested lookup
    assert_eq!(trace.matches("-> gpu").count(), gpu_calls, "{trace}");
    for (function, expected) in [("noise_grid_prepared", 15), ("noise_grid", 5), ("noise_grid_rayon", 5), ("noise_row", 5)] {
        let prefix = format!("cuprite: cuprite_probes::{function} ");
        let launches = trace.lines().filter(|line| line.starts_with(&prefix) && line.ends_with("-> gpu")).count();
        assert_eq!(launches, expected, "{function}");
    }
    for (passes, functions) in REGIONS {
        let calls = trace.matches(&format!("passes={passes} -> gpu")).count();
        assert_eq!(calls, functions * non_empty, "{passes} passes");
    }
    assert!(
        trace
            .lines()
            .all(|line| line.ends_with("-> gpu") || line.ends_with("-> cpu (no work)")),
        "{trace}"
    );
}

#[test]
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "needs an NVIDIA GPU; enable the gpu-tests feature"
)]
fn the_probe_tests_pass_with_every_candidate_on_the_gpu() {
    let output = Probes::new("auto-probe-tests", true)
        .with_runtime()
        .env("CUPRITE_AUTO", "1")
        .env("CUPRITE_GPU", "1")
        .env("CUPRITE_TRACE", "1")
        .build(&["test", "--lib", "--", "--nocapture"]);
    assert!(text(&output.stderr).contains("-> gpu"));
}
