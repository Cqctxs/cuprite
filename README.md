# Cuprite

Cuprite is an experimental compiler that finds work in ordinary Rust programs that can run on an NVIDIA GPU. A loop that updates each particle in a simulation is a good example. If each update is independent, the GPU can handle many particles at once. Cuprite generates the GPU code and keeps the original Rust function available so the program can choose where to run it.

## What works so far

The [compiler](compiler/) can recognize and rewrite loops over slices, including loops that read several slices together or update a slice of structs. It also recognizes indexed grids and can run a constructor once on the CPU before sharing its lookup tables across GPU threads. The recognition tests cover 187 functions that qualify in both debug and release builds. The [compiler tests](compiler/cuprite-driver/tests/recognize.rs) compare rewritten functions with their CPU versions and check that failures such as out-of-bounds accesses still behave as expected.

Moving data to and from the GPU can cost more time than a loop saves. Cuprite can keep data on the device across repeated updates, and its runtime uses timings from the host machine to estimate which processor will finish a call sooner. The [benchmarks](measure/) also compare hand-written GPU versions of workloads such as noise generation and particle simulation with single-threaded and parallel Rust, counting the time spent moving data both ways.

## What I’m working on now

My current test case is 2D Perlin noise from the `noise` crate. Cuprite now runs both the ordinary Rust grid loop and its Rayon version on the GPU, with bit-identical output. I’m measuring when that pays off against a multicore CPU.

## Benchmarks

**December 8, 2026.** Release builds on an Intel Core Ultra 9 275HX with 24 Rayon threads and an NVIDIA GeForce RTX 5070 Ti Laptop GPU, driver 616.92, on Windows and AC power. Timed suites ran one at a time. Application timings include transfers back to the CPU. Kernel-only timings appear in the backend comparison.

### Compiler-generated GPU code

On this machine, generating a 1024 × 1024 Perlin grid took 1.52 ms on the GPU, 10.50 ms in serial Rust and 0.62 ms with Rayon. Work per element also mattered. The GPU ran the long Collatz calculation about 87× faster than serial Rust, while the simpler scale-and-offset map finished sooner on the CPU.

2D Perlin noise from the ordinary Rust grid functions, in milliseconds. Each call constructs the seed-7 generator and fills the grid at scale 0.037. Entries are medians of three process medians, with one warm-up and nine timed calls per process. All four paths produced the same output checksum at each size. [Perlin benchmark](compiler/probes/examples/perlin_grid.rs)

| Grid | Plain serial | Plain Rayon | GPU from serial loop | GPU from Rayon loop |
| --- | --- | --- | --- | --- |
| 256 × 256 | 0.6552 | 0.0975 | 0.1669 | 0.1703 |
| 1024 × 1024 | 10.5 | 0.6161 | 1.519 | 1.521 |
| 2048 × 2048 | 42.93 | 2.09 | 5.7 | 5.661 |

Single-pass maps, in milliseconds. The CPU baseline is the original single-threaded function. Each entry is the best of five warm calls. Collatz includes restoring its input before each call. All modes produced matching reported checksums. At the default size, `soft_root` requested 134,217,732 bytes against a 134,217,728-byte budget. Its GPU-requested time includes the attempt and CPU fallback. The smaller size ran on the GPU. [General-map benchmark](compiler/probes/src/bin/general_demo.rs)

| Function | Elements | Plain serial | Forced CPU | GPU requested | Executed on request | Serial / GPU |
| --- | --- | --- | --- | --- | --- | --- |
| `collatz_steps` | 16,777,216 | 2048.34 | 2121.81 | 23.63 | GPU | 86.68× |
| `scale_offset` | 16,777,216 | 3.08 | 3.20 | 18.22 | GPU | 0.17× |
| `soft_root` | 16,777,216 | 14.70 | 14.48 | 33.62 | CPU fallback | — |
| `collatz_steps` | 8,388,608 | 998.47 | 1024.28 | 12.39 | GPU | 80.59× |
| `scale_offset` | 8,388,608 | 2.06 | 1.53 | 9.15 | GPU | 0.23× |
| `soft_root` | 8,388,608 | 7.32 | 8.76 | 18.63 | GPU | 0.39× |

<details>
<summary>Repeated multiply-add · warm calls and first GPU call</summary>

Each pass applies a wrapping multiply-add to every integer. The compiled region keeps the intermediate values on the device. Times are milliseconds. Each process makes ten checked calls. Columns report the median across three fresh processes. [Repeated-map benchmark](compiler/probes/src/bin/repeat_demo.rs)

| Elements | Passes | Plain serial | Forced CPU | Forced GPU | First GPU call | Serial / GPU |
| --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 1 | 0.0001 | 0.0001 | 0.0313 | 112.8 | 0.00× |
| 1,000 | 8 | 0.0005 | 0.0006 | 0.0299 | 112.9 | 0.02× |
| 1,000 | 32 | 0.0017 | 0.0021 | 0.0403 | 111.2 | 0.04× |
| 1,000 | 128 | 0.0069 | 0.0091 | 0.0302 | 111.3 | 0.23× |
| 65,536 | 1 | 0.0035 | 0.0034 | 0.1405 | 111.5 | 0.02× |
| 65,536 | 8 | 0.0259 | 0.0259 | 0.1476 | 111 | 0.18× |
| 65,536 | 32 | 0.1022 | 0.1033 | 0.1412 | 114.5 | 0.72× |
| 65,536 | 128 | 0.408 | 0.4127 | 0.1415 | 110.3 | 2.88× |
| 262,144 | 128 | 1.663 | 1.69 | 0.3418 | 112.9 | 4.87× |
| 1,048,576 | 1 | 0.2543 | 0.2966 | 1.256 | 114.3 | 0.20× |
| 1,048,576 | 8 | 1.104 | 1.011 | 1.277 | 113.5 | 0.86× |
| 1,048,576 | 32 | 3.235 | 3.044 | 1.29 | 114.4 | 2.51× |
| 1,048,576 | 128 | 11.46 | 11.05 | 1.24 | 113.6 | 9.24× |
| 4,194,304 | 32 | 13.92 | 14.24 | 4.631 | 124.8 | 3.01× |
| 4,194,304 | 128 | 53.76 | 51.91 | 4.626 | 120.1 | 11.62× |
| 16,777,216 | 1 | 4.424 | 4.052 | 18.57 | 147.7 | 0.24× |
| 16,777,216 | 8 | 29.85 | 30.13 | 18.49 | 148.4 | 1.61× |
| 16,777,216 | 32 | 118.7 | 119.5 | 18.6 | 156.7 | 6.38× |
| 16,777,216 | 128 | 480.3 | 472.5 | 18.28 | 160 | 26.27× |

</details>

<details>
<summary>Automatic CPU/GPU selection · total time including startup</summary>

Totals sum time inside the checked calls in each fresh process, in milliseconds. The policy uses a profile calibrated on this machine. Ten-call rows use the median of three process totals per mode. Hundred-call rows use one process per mode. A ratio above one means the policy took longer than the faster of plain Rust and forced GPU.

| Calls | Elements | Passes | Plain serial | Forced CPU | Forced GPU | Policy | Policy / faster fixed choice |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 1,000 | 1 | 0.002 | 0.0315 | 113.1 | 0.1516 | 75.80× |
| 10 | 1,000 | 8 | 0.006 | 0.0348 | 113.3 | 0.154 | 25.67× |
| 10 | 1,000 | 32 | 0.0185 | 0.0494 | 111.6 | 0.1703 | 9.21× |
| 10 | 1,000 | 128 | 0.0698 | 0.121 | 111.7 | 0.2784 | 3.99× |
| 10 | 65,536 | 1 | 0.0364 | 0.0607 | 112.8 | 0.1909 | 5.24× |
| 10 | 65,536 | 8 | 0.2597 | 0.29 | 112.4 | 0.4418 | 1.70× |
| 10 | 65,536 | 32 | 1.029 | 1.072 | 115.8 | 1.217 | 1.18× |
| 10 | 65,536 | 128 | 4.12 | 4.166 | 111.6 | 4.401 | 1.07× |
| 10 | 262,144 | 128 | 16.78 | 17.04 | 116.1 | 17.19 | 1.02× |
| 10 | 1,048,576 | 1 | 2.587 | 2.935 | 126.3 | 2.894 | 1.12× |
| 10 | 1,048,576 | 8 | 10.96 | 10.29 | 125 | 9.872 | 0.90× |
| 10 | 1,048,576 | 32 | 32.35 | 30.35 | 126.1 | 33.27 | 1.03× |
| 10 | 1,048,576 | 128 | 114.9 | 110.8 | 125 | 208 | 1.81× |
| 10 | 4,194,304 | 32 | 143.7 | 142.4 | 166.6 | 135.5 | 0.94× |
| 10 | 4,194,304 | 128 | 548.2 | 520.7 | 162.4 | 214.1 | 1.32× |
| 10 | 16,777,216 | 1 | 44.39 | 43.02 | 314 | 42.51 | 0.96× |
| 10 | 16,777,216 | 8 | 309.4 | 309.7 | 315.9 | 412.9 | 1.33× |
| 10 | 16,777,216 | 32 | 1195 | 1222 | 324.4 | 320 | 0.99× |
| 10 | 16,777,216 | 128 | 4965 | 4789 | 327.4 | 316.6 | 0.97× |
| 100 | 65,536 | 128 | 41.07 | 41.54 | 124.1 | 42.95 | 1.05× |
| 100 | 262,144 | 128 | 166.7 | 169 | 145.1 | 170 | 1.17× |
| 100 | 1,048,576 | 32 | 305.7 | 297.3 | 236.1 | 382.6 | 1.62× |
| 100 | 1,048,576 | 128 | 1119 | 1121 | 250.7 | 325.3 | 1.30× |
| 100 | 4,194,304 | 32 | 1511 | 1408 | 607 | 692.2 | 1.14× |
| 100 | 16,777,216 | 8 | 3219 | 3255 | 2031 | 2067 | 1.02× |
| 100 | 16,777,216 | 32 | 12760 | 12070 | 2024 | 1994 | 0.98× |

</details>

<details>
<summary>Calibration · 32 CPU and GPU timings</summary>

The selection profile measures a general multiply-add across eight sizes and four pass counts. The measured GPU cold start was 121.7 ms. These are calibration samples for the policy. The repeated-loop benchmark above measures the application itself. [Calibration code](compiler/cuprite-runtime/src/calibrate.rs)

| Elements | Passes | CPU µs | GPU µs |
| --- | --- | --- | --- |
| 1,024 | 1 | 0.1 | 28.6 |
| 1,024 | 4 | 0.4 | 40.9 |
| 1,024 | 16 | 1.7 | 117.9 |
| 1,024 | 64 | 6.8 | 455.4 |
| 4,096 | 1 | 0.4 | 23.5 |
| 4,096 | 4 | 1.7 | 46.3 |
| 4,096 | 16 | 6.6 | 128.0 |
| 4,096 | 64 | 26.4 | 467.7 |
| 16,384 | 1 | 1.6 | 39.6 |
| 16,384 | 4 | 6.6 | 55.3 |
| 16,384 | 16 | 26.3 | 132.2 |
| 16,384 | 64 | 105.1 | 475.6 |
| 65,536 | 1 | 6.6 | 139.6 |
| 65,536 | 4 | 26.3 | 143.3 |
| 65,536 | 16 | 105.2 | 235.3 |
| 65,536 | 64 | 420.7 | 550.7 |
| 262,144 | 1 | 26.3 | 315.1 |
| 262,144 | 4 | 105.1 | 319.9 |
| 262,144 | 16 | 420.8 | 451.3 |
| 262,144 | 64 | 1687.5 | 738.6 |
| 1,048,576 | 1 | 177.7 | 1197.5 |
| 1,048,576 | 4 | 717.1 | 1225.4 |
| 1,048,576 | 16 | 2122.5 | 1381.1 |
| 1,048,576 | 64 | 7518.4 | 1980.7 |
| 4,194,304 | 1 | 1336.4 | 4671.1 |
| 4,194,304 | 4 | 4358.8 | 4745.7 |
| 4,194,304 | 16 | 11047.9 | 5277.0 |
| 4,194,304 | 64 | 39420.0 | 7030.1 |
| 16,777,216 | 1 | 5615.9 | 18474.6 |
| 16,777,216 | 4 | 23133.4 | 22409.0 |
| 16,777,216 | 16 | 88023.3 | 24941.3 |
| 16,777,216 | 64 | 331419.7 | 35451.0 |

</details>

### GPU research benchmarks

The memory and backend benchmarks exercise individual Cuprite components. The hand-written ports measure workloads being evaluated for compiler support. For example, the exact 65,536-body f32 simulation took 27.7 ms on the GPU and 292.3 ms with multicore brute force. The approximate multicore Barnes–Hut method took 28.9 ms.

<details>
<summary>Hand-written GPU benchmarks · 66 workloads and 11 comparison cases</summary>

These GPU kernels are hand-written Rust ports. CPU times use the source crates. The GPU column includes transfers and returns a completed result to the host. All 66 outputs matched the CPU bit for bit. The harness warms up each case and reports its median, or one timed sample when warm-up takes over 1.5 seconds. [Grid and all-pairs harness](measure/src/bin/grid.rs)

| Workload | Size | One CPU thread | All CPU cores | GPU | All cores / GPU | First kernel load |
| --- | --- | --- | --- | --- | --- | --- |
| perlin 2D | 512x512 | 3.0 ms | 657 µs | 1.2 ms | 0.6× | 648.1 ms |
| simplex 2D | 512x512 | 2.9 ms | 580 µs | 1.3 ms | 0.5× | 571.8 ms |
| worley 2D | 512x512 | 8.3 ms | 1.1 ms | 1.3 ms | 0.8× | 547.2 ms |
| fbm&lt;simplex&gt; 2D, 6 octaves | 512x512 | 28.6 ms | 2.3 ms | 2.0 ms | 1.1× | 553.8 ms |
| fbm&lt;perlin&gt; 3D, 6 octaves | 512x512 | 53.6 ms | 3.5 ms | 2.1 ms | 1.6× | 549.3 ms |
| ridged&lt;perlin&gt; 3D, 6 octaves | 512x512 | 53.8 ms | 3.5 ms | 2.4 ms | 1.5× | 546.6 ms |
| perlin 2D | 2048x2048 | 46.6 ms | 3.8 ms | 17.5 ms | 0.2× | — |
| simplex 2D | 2048x2048 | 45.4 ms | 4.2 ms | 18.7 ms | 0.2× | — |
| worley 2D | 2048x2048 | 100.0 ms | 7.2 ms | 21.7 ms | 0.3× | — |
| fbm&lt;simplex&gt; 2D, 6 octaves | 2048x2048 | 433.2 ms | 25.8 ms | 27.2 ms | 0.9× | — |
| fbm&lt;perlin&gt; 3D, 6 octaves | 2048x2048 | 448.4 ms | 24.7 ms | 28.4 ms | 0.9× | — |
| ridged&lt;perlin&gt; 3D, 6 octaves | 2048x2048 | 468.4 ms | 26.1 ms | 29.9 ms | 0.9× | — |
| perlin 2D | 4096x4096 | 186.0 ms | 12.2 ms | 85.2 ms | 0.1× | — |
| simplex 2D | 4096x4096 | 176.0 ms | 14.3 ms | 118.3 ms | 0.1× | — |
| worley 2D | 4096x4096 | 381.9 ms | 23.5 ms | 90.0 ms | 0.3× | — |
| fbm&lt;simplex&gt; 2D, 6 octaves | 4096x4096 | 1.58 s | 86.0 ms | 114.4 ms | 0.8× | — |
| fbm&lt;perlin&gt; 3D, 6 octaves | 4096x4096 | 1.46 s | 79.0 ms | 111.4 ms | 0.7× | — |
| ridged&lt;perlin&gt; 3D, 6 octaves | 4096x4096 | 1.52 s | 83.5 ms | 115.5 ms | 0.7× | — |
| fbm&lt;perlin&gt; 3D, 12 octaves, seamless | 512x512 | 670.2 ms | 34.3 ms | 10.4 ms | 3.3× | — |
| fbm&lt;perlin&gt; 3D, 12 octaves, seamless | 2048x2048 | 8.75 s | 431.1 ms | 143.4 ms | 3.0× | — |
| rotate 0.5235988 rad, nearest | 1024x1024 | 2.6 ms | 864 µs | 4.4 ms | 0.2× | 555.7 ms |
| rotate 0.5235988 rad, bilinear | 1024x1024 | 20.5 ms | 1.6 ms | 4.5 ms | 0.4× | — |
| perspective warp, bilinear | 1024x1024 | 20.5 ms | 1.6 ms | 3.2 ms | 0.5× | — |
| lens distortion k=9.536743e-7, bilinear | 1024x1024 | 18.9 ms | 1.5 ms | 3.2 ms | 0.5× | — |
| huerotate 45 degrees | 1024x1024 | 3.9 ms | 950 µs | 3.4 ms | 0.3× | 549.3 ms |
| rotate 0.5235988 rad, nearest | 4096x4096 | 71.2 ms | 7.6 ms | 59.1 ms | 0.1× | — |
| rotate 0.5235988 rad, bilinear | 4096x4096 | 353.7 ms | 18.9 ms | 58.7 ms | 0.3× | — |
| perspective warp, bilinear | 4096x4096 | 326.8 ms | 18.2 ms | 59.1 ms | 0.3× | — |
| lens distortion k=5.9604645e-8, bilinear | 4096x4096 | 330.7 ms | 16.8 ms | 58.9 ms | 0.3× | — |
| huerotate 45 degrees | 4096x4096 | 63.4 ms | 7.5 ms | 44.2 ms | 0.2× | — |
| sdf sphere | 64^3 | 449 µs | 274 µs | 756 µs | 0.4× | 546.1 ms |
| sdf machined part (CSG) | 64^3 | 2.7 ms | 402 µs | 774 µs | 0.5× | 550.2 ms |
| sdf 8 metaballs (smooth union) | 64^3 | 5.5 ms | 653 µs | 864 µs | 0.8× | 543.4 ms |
| sdf wireframe: 12 capsules + torus | 64^3 | 7.1 ms | 888 µs | 820 µs | 1.1× | 551.0 ms |
| sdf sphere | 128^3 | 3.4 ms | 1.3 ms | 4.5 ms | 0.3× | — |
| sdf machined part (CSG) | 128^3 | 20.8 ms | 1.9 ms | 4.5 ms | 0.4× | — |
| sdf 8 metaballs (smooth union) | 128^3 | 43.6 ms | 3.3 ms | 4.7 ms | 0.7× | — |
| sdf wireframe: 12 capsules + torus | 128^3 | 56.3 ms | 4.4 ms | 5.3 ms | 0.8× | — |
| sdf sphere | 256^3 | 27.0 ms | 5.6 ms | 42.4 ms | 0.1× | — |
| sdf machined part (CSG) | 256^3 | 166.1 ms | 11.7 ms | 42.3 ms | 0.3× | — |
| sdf 8 metaballs (smooth union) | 256^3 | 347.8 ms | 21.3 ms | 45.1 ms | 0.5× | — |
| sdf wireframe: 12 capsules + torus | 256^3 | 450.2 ms | 29.8 ms | 42.7 ms | 0.7× | — |
| sha-256 search, 40-byte messages (1 block) | 1.0M hashes | 67.8 ms | 3.7 ms | 2.1 ms | 1.7× | 546.4 ms |
| sha-256 search, 120-byte messages (3 blocks) | 1.0M hashes | 113.4 ms | 5.8 ms | 3.8 ms | 1.5× | — |
| sha-512 search, 40-byte messages (1 block) | 1.0M hashes | 171.0 ms | 9.5 ms | 5.2 ms | 1.8× | 546.3 ms |
| sha-256 search, 40-byte messages (1 block) | 16.8M hashes | 1.07 s | 47.1 ms | 27.2 ms | 1.7× | — |
| sha-256 search, 120-byte messages (3 blocks) | 16.8M hashes | 1.75 s | 73.6 ms | 54.4 ms | 1.4× | — |
| sha-512 search, 40-byte messages (1 block) | 16.8M hashes | 2.74 s | 146.6 ms | 75.6 ms | 1.9× | — |
| sha-256 digests, 40-byte messages (1 block) | 1.0M hashes | 73.5 ms | 5.1 ms | 20.2 ms | 0.3× | — |
| sha-256 digests, 40-byte messages (1 block) | 4.2M hashes | 292.8 ms | 17.3 ms | 72.4 ms | 0.2× | — |
| n-body 3D f32 | 1024 bodies | 1.4 ms | 301 µs | 657 µs | 0.5× | 552.2 ms |
| n-body 3D f32 | 4096 bodies | 22.1 ms | 1.8 ms | 1.2 ms | 1.4× | — |
| n-body 3D f32 | 16384 bodies | 351.4 ms | 18.7 ms | 3.8 ms | 4.9× | — |
| n-body 3D f32 | 65536 bodies | 5.59 s | 292.3 ms | 27.7 ms | 10.6× | — |
| n-body 3D f64 | 1024 bodies | 2.4 ms | 405 µs | 2.1 ms | 0.2× | 547.9 ms |
| n-body 3D f64 | 4096 bodies | 36.8 ms | 2.4 ms | 7.7 ms | 0.3× | — |
| n-body 3D f64 | 16384 bodies | 575.4 ms | 27.0 ms | 55.5 ms | 0.5× | — |
| n-body 2D f32 | 4096 bodies | 18.9 ms | 1.4 ms | 1.2 ms | 1.1× | 547.1 ms |
| n-body 2D f32 | 16384 bodies | 301.6 ms | 15.9 ms | 3.9 ms | 4.1× | — |
| n-body 3D f32, 655 massive | 65536 bodies | 60.1 ms | 6.9 ms | 4.6 ms | 1.5× | — |
| n-body 3D f32, softened | 16384 bodies | 345.1 ms | 19.6 ms | 4.2 ms | 4.7× | — |
| psdm SNP distance matrix | 256 genomes x 29903 bp | 357.5 ms | 74.6 ms | 65.1 ms | 1.1× | 549.7 ms |
| psdm SNP distance matrix | 1024 genomes x 29903 bp | 5.08 s | 484.8 ms | 270.4 ms | 1.8× | — |
| linfa-nn 8-nearest, 16 dims | 1024 queries x 16384 points | 325.0 ms | 18.7 ms | 14.7 ms | 1.3× | 552.0 ms |
| linfa-nn 8-nearest, 16 dims | 1024 queries x 65536 points | 1.79 s | 174.2 ms | 54.9 ms | 3.2× | — |
| linfa-nn 8-nearest, 3 dims | 1024 queries x 65536 points | 1.55 s | 162.5 ms | 11.9 ms | 13.7× | — |

For nearest-neighbor search, using the GPU’s top-eight selection algorithm on the CPU reverses the apparent speedup over the library. Both CPU implementations returned the same neighbors.

| Workload | Size | GPU | All cores, same selection | CPU / GPU |
| --- | --- | --- | --- | --- |
| linfa-nn 8-nearest, 16 dims | 1024 queries x 16384 points | 14.7 ms | 9.7 ms | 0.7× |
| linfa-nn 8-nearest, 16 dims | 1024 queries x 65536 points | 54.9 ms | 37.8 ms | 0.7× |
| linfa-nn 8-nearest, 3 dims | 1024 queries x 65536 points | 11.9 ms | 11.0 ms | 0.9× |

The following multicore n-body methods use approximations. Their timings show the trade-off available to a caller willing to accept different accelerations.

| Bodies | Exact GPU | CPU method | CPU time | CPU / GPU |
| --- | --- | --- | --- | --- |
| 1024 | 657 µs | parallel BruteForceSIMD&lt;8&gt; | 82 µs | 0.1× |
| 1024 | 657 µs | parallel BarnesHut theta 0.5 | 353 µs | 0.5× |
| 4096 | 1.2 ms | parallel BruteForceSIMD&lt;8&gt; | 403 µs | 0.3× |
| 4096 | 1.2 ms | parallel BarnesHut theta 0.5 | 1.2 ms | 1.0× |
| 16384 | 3.8 ms | parallel BruteForceSIMD&lt;8&gt; | 4.9 ms | 1.3× |
| 16384 | 3.8 ms | parallel BarnesHut theta 0.5 | 6.6 ms | 1.7× |
| 65536 | 27.7 ms | parallel BruteForceSIMD&lt;8&gt; | 78.2 ms | 2.8× |
| 65536 | 27.7 ms | parallel BarnesHut theta 0.5 | 28.9 ms | 1.0× |

</details>

<details>
<summary>GPU buffer residency · 32 comparisons and 5 transfer breakdowns</summary>

Each strategy starts with CPU input and finishes with CPU output. The resident path uploads once, runs every pass on the GPU and downloads once. Raw CUDA uses preallocated buffers. Each strategy is checked against the CPU before timing. [Memory benchmark](crates/cuprite-memory/src/cuda/bench.rs)

**Add seven to each integer**

| Elements | Passes | One thread | Rayon | Raw CUDA | Resident | Allocate each job | Round trip per pass | Rayon / resident |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 0.0 µs | 0.0 µs | 20.6 µs | 19.2 µs | 24.8 µs | 21.4 µs | 0.00× |
| 1 | 8 | 0.0 µs | 0.1 µs | 79.9 µs | 69.6 µs | 69.6 µs | 206.0 µs | 0.00× |
| 1 | 32 | 0.0 µs | 0.1 µs | 224.9 µs | 237.2 µs | 250.3 µs | 827.4 µs | 0.00× |
| 1 | 128 | 0.2 µs | 0.4 µs | 863.1 µs | 886.5 µs | 845.9 µs | 3.34 ms | 0.00× |
| 257 | 1 | 0.0 µs | 0.0 µs | 34.7 µs | 21.5 µs | 24.3 µs | 19.5 µs | 0.00× |
| 257 | 8 | 0.1 µs | 0.1 µs | 64.5 µs | 74.6 µs | 78.9 µs | 218.1 µs | 0.00× |
| 257 | 32 | 0.3 µs | 0.3 µs | 216.1 µs | 235.6 µs | 235.6 µs | 832.5 µs | 0.00× |
| 257 | 128 | 1.1 µs | 1.4 µs | 895.9 µs | 866.1 µs | 876.6 µs | 3.37 ms | 0.00× |
| 4,096 | 1 | 0.1 µs | 0.1 µs | 24.7 µs | 21.6 µs | 28.3 µs | 23.8 µs | 0.00× |
| 4,096 | 8 | 0.9 µs | 0.9 µs | 68.4 µs | 67.2 µs | 74.0 µs | 209.7 µs | 0.01× |
| 4,096 | 32 | 3.4 µs | 3.5 µs | 222.5 µs | 237.6 µs | 240.9 µs | 834.6 µs | 0.01× |
| 4,096 | 128 | 13.5 µs | 13.9 µs | 890.9 µs | 913.1 µs | 879.1 µs | 3.31 ms | 0.02× |
| 65,536 | 1 | 3.1 µs | 28.7 µs | 123.8 µs | 127.6 µs | 156.1 µs | 128.9 µs | 0.22× |
| 65,536 | 8 | 25.7 µs | 167.2 µs | 134.0 µs | 142.4 µs | 172.0 µs | 1.02 ms | 1.17× |
| 65,536 | 32 | 97.1 µs | 747.1 µs | 315.7 µs | 292.4 µs | 336.9 µs | 4.11 ms | 2.56× |
| 65,536 | 128 | 393.4 µs | 2.64 ms | 1.05 ms | 1.03 ms | 1.09 ms | 16.31 ms | 2.57× |
| 1,048,576 | 1 | 76.1 µs | 42.7 µs | 834.5 µs | 1.18 ms | 2.31 ms | 1.18 ms | 0.04× |
| 1,048,576 | 8 | 589.8 µs | 324.1 µs | 923.8 µs | 1.29 ms | 2.43 ms | 9.69 ms | 0.25× |
| 1,048,576 | 32 | 2.64 ms | 1.41 ms | 1.22 ms | 1.65 ms | 2.77 ms | 41.60 ms | 0.86× |
| 1,048,576 | 128 | 9.54 ms | 5.92 ms | 2.35 ms | 2.74 ms | 3.92 ms | 154.43 ms | 2.16× |
| 16,777,216 | 1 | 3.89 ms | 989.7 µs | 12.02 ms | 18.26 ms | 35.84 ms | 18.45 ms | 0.05× |
| 16,777,216 | 8 | 30.29 ms | 7.44 ms | 13.64 ms | 20.54 ms | 38.22 ms | 147.20 ms | 0.36× |
| 16,777,216 | 32 | 118.16 ms | 31.59 ms | 23.16 ms | 25.78 ms | 46.45 ms | 630.78 ms | 1.22× |
| 16,777,216 | 128 | 467.25 ms | 116.30 ms | 40.34 ms | 45.99 ms | 64.12 ms | 2.48 s | 2.53× |

**64 multiply-adds per element per pass**

| Elements | Passes | One thread | Rayon | Raw CUDA | Resident | Allocate each job | Round trip per pass | Rayon / resident |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4,096 | 1 | 52.2 µs | 52.2 µs | 26.6 µs | 27.7 µs | 80.4 µs | 43.6 µs | 1.88× |
| 4,096 | 8 | 414.0 µs | 414.0 µs | 81.5 µs | 87.9 µs | 79.1 µs | 219.7 µs | 4.71× |
| 65,536 | 1 | 829.2 µs | 248.4 µs | 324.6 µs | 160.9 µs | 192.8 µs | 327.9 µs | 1.54× |
| 65,536 | 8 | 6.63 ms | 2.00 ms | 248.7 µs | 237.7 µs | 256.3 µs | 2.58 ms | 8.43× |
| 1,048,576 | 1 | 13.29 ms | 974.6 µs | 1.05 ms | 1.48 ms | 2.73 ms | 1.45 ms | 0.66× |
| 1,048,576 | 8 | 106.27 ms | 7.39 ms | 1.44 ms | 1.60 ms | 2.94 ms | 12.21 ms | 4.63× |
| 16,777,216 | 1 | 212.98 ms | 10.53 ms | 24.33 ms | 30.75 ms | 51.18 ms | 30.89 ms | 0.34× |
| 16,777,216 | 8 | 1.70 s | 76.11 ms | 14.94 ms | 21.57 ms | 50.15 ms | 156.28 ms | 3.53× |

**Phases of a resident eight-pass add**. Upload and finish include Cuprite’s staging work. Raw transfers use a preallocated buffer. Bandwidth is in decimal GB/s.

| Elements | Host copy | Raw upload | Cuprite upload | 8 kernels | Raw download | Cuprite finish | Upload GB/s | Download GB/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0 µs | 7.2 µs | 7.4 µs | 61.4 µs | 8.4 µs | 8.7 µs | 0.0 | 0.0 |
| 4,096 | 0.9 µs | 8.9 µs | 8.8 µs | 40.1 µs | 11.3 µs | 30.5 µs | 1.8 | 1.4 |
| 65,536 | 16.7 µs | 32.9 µs | 38.9 µs | 166.6 µs | 49.6 µs | 66.9 µs | 8.0 | 5.3 |
| 1,048,576 | 195.6 µs | 436.1 µs | 564.5 µs | 247.1 µs | 455.8 µs | 641.1 µs | 9.6 | 9.2 |
| 16,777,216 | 3.15 ms | 5.42 ms | 8.52 ms | 2.88 ms | 6.33 ms | 9.30 ms | 12.4 | 10.6 |

</details>

<details>
<summary>Code generation · three backends on the same GPU</summary>

Kernel time per launch excludes transfers. The benchmark warms the GPU, rotates backend order over seven rounds and reports the median. The inputs were 32,768 bodies, 2,048 sequences of 4,096 bytes, and a 2048² grid of eight-octave value noise. All three backends produced identical outputs and matched the CPU samples. Rustc compiled the three reference kernels together in 161 ms. Driver JIT is the observed module load time. [Backend benchmark](compiler/cuprite-kernel/examples/backends/main.rs)

| Kernel | Backend | Compile ms | Driver JIT ms | Kernel ms | Range ms | rustc / backend |
| --- | --- | --- | --- | --- | --- | --- |
| n-body f32 3D | rustc | (whole file) | 32.9 | 8.802 | 8.800–9.092 | 1.00× |
| n-body f32 3D | direct PTX | 0.11 | 15.8 | 9.679 | 9.665–9.977 | 0.91× |
| n-body f32 3D | LLVM | 1312.88 | 18.2 | 9.098 | 8.814–9.102 | 0.97× |
| SNP distances | rustc | (whole file) | 27.1 | 36.361 | 36.200–36.389 | 1.00× |
| SNP distances | direct PTX | 0.06 | 16.1 | 36.085 | 36.068–36.130 | 1.01× |
| SNP distances | LLVM | 54.07 | 10.5 | 36.225 | 36.155–36.239 | 1.00× |
| fbm value noise | rustc | (whole file) | 26.9 | 0.242 | 0.231–0.253 | 1.00× |
| fbm value noise | direct PTX | 0.11 | 10.6 | 0.231 | 0.218–0.234 | 1.05× |
| fbm value noise | LLVM | 47.74 | 9.9 | 0.244 | 0.235–0.257 | 0.99× |

</details>

<details>
<summary>Original terrain survey · single-threaded CPU baseline</summary>

The original survey times one release-build call to the `noise` crate’s `PlaneMapBuilder` with `Fbm::<Perlin>::new(7)`, six octaves and default bounds. Timing covers building the map. Its checksum is read afterward.

| Grid | CPU ms | ns per pixel |
| --- | --- | --- |
| 512 × 512 | 21.1 | 81 |
| 1024 × 1024 | 74.2 | 71 |
| 2048 × 2048 | 276.8 | 66 |
| 4096 × 4096 | 1067.8 | 64 |

</details>

<details>
<summary>Reproduce the benchmarks</summary>

Use the pinned toolchain for each directory. In `repeat_demo`, the arguments are element count, pass count, and warm samples after one cold call. Use 9 for ten calls or 99 for a hundred. To time CPU fallback, run the rewritten binary with `CUPRITE_GPU=0`. To verify dispatch, set `CUPRITE_TRACE=1` for a separate run.

```powershell
# From the repository root, in PowerShell
$env:RAYON_NUM_THREADS = '24'
cargo test --locked --release -p cuprite-memory --features cuda --lib residency -- --ignored --nocapture
cd measure
cargo run --locked --release --bin grid
cd ../compiler
cargo run --locked --release -p cuprite-kernel --example backends
cargo build --locked -p cuprite-driver
$cuprite = (Resolve-Path ./target/debug/cargo-cuprite.exe).Path

# Plain Rust, then the same sources built with Cuprite
cargo run --locked --release -p cuprite-probes --example perlin_grid
cargo run --locked --release -p cuprite-probes --bin general_demo
cargo run --locked --release -p cuprite-probes --bin repeat_demo -- 1048576 32 9
$env:CUPRITE_GPU = '1'
& $cuprite cuprite run --locked --release -p cuprite-probes --example perlin_grid
& $cuprite cuprite run --locked --release -p cuprite-probes --bin general_demo
& $cuprite cuprite run --locked --release -p cuprite-probes --bin general_demo -- 8388608
& $cuprite cuprite run --locked --release -p cuprite-probes --bin repeat_demo -- 1048576 32 9

# Let the calibrated policy choose the device
$env:CUPRITE_GPU = $null
& $cuprite cuprite calibrate ./target/bench-profile.txt
$env:CUPRITE_PROFILE = (Resolve-Path ./target/bench-profile.txt).Path
& $cuprite cuprite run --locked --release -p cuprite-probes --bin repeat_demo -- 1048576 32 9
$env:CUPRITE_PROFILE = $null
```

</details>
