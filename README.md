# Cuprite

Cuprite is an experimental compiler that finds work in ordinary Rust programs that can run on an NVIDIA GPU. A loop that updates each particle in a simulation is a good example. If each update is independent, the GPU can handle many particles at once. Cuprite generates the GPU code and keeps the original Rust function available so the program can choose where to run it.

## What works so far

The [compiler](compiler/) can recognize and rewrite loops over slices, including loops that read several slices together or update a slice of structs. The recognition tests list 179 examples expected to qualify in both debug and release builds. The [compiler tests](compiler/cuprite-driver/tests/recognize.rs) compare rewritten functions with their CPU versions and check that failures such as out-of-bounds accesses still behave as expected.

Moving data to and from the GPU can cost more time than a loop saves. Cuprite can keep data on the device across repeated updates, and its runtime uses timings from the host machine to estimate which processor will finish a call sooner. The [benchmarks](measure/) also compare hand-written GPU versions of workloads such as noise generation and particle simulation with single-threaded and parallel Rust, counting the time spent moving data both ways.

## What I’m working on now

I’m extending the compiler to recognize grids, where a loop uses each element’s position to work out its row and column. Cuprite now recognizes that pattern in a plain Rust loop and can follow the index through a parallel loop over two slices. My current test case is a grid of Perlin noise, a function often used to generate terrain. Cuprite recognizes the grid loop, but part of the noise library’s setup code still prevents it from translating the whole function.
