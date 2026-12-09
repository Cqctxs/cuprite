//! Compare the same Perlin grids built by Cargo and by cargo cuprite.
use std::{hint::black_box, time::Instant};

type Grid = fn(&mut [f32], usize, f64);

fn main() {
    println!("Rayon threads: {}", rayon::current_num_threads());
    for width in [256, 1024, 2048] {
        let mut pixels = vec![0.0; width * width];
        let grids: [(&str, Grid); 2] = [
            ("serial", cuprite_probes::noise_grid),
            ("rayon", cuprite_probes::noise_grid_rayon),
        ];
        for (label, grid) in grids {
            grid(&mut pixels, width, 0.037);
            let mut samples = [std::time::Duration::ZERO; 9];
            for sample in &mut samples {
                let start = Instant::now();
                grid(black_box(&mut pixels), black_box(width), black_box(0.037));
                *sample = start.elapsed();
                black_box(&pixels);
            }
            samples.sort_unstable();
            let checksum = pixels.iter().fold(0u64, |hash, v| {
                hash.rotate_left(11) ^ u64::from(v.to_bits())
            });
            let micros = samples[samples.len() / 2].as_secs_f64() * 1e6;
            println!("{width} {label} {micros:.1} us {checksum:016x}");
        }
    }
}
