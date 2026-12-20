# L2 Vector Norm

The L2 norm measures the length of a vector. It appears in gradient clipping, where the length determines whether an entire gradient needs to be scaled down. Computing it in parallel requires separating the work that each tile can finish on its own from the work that needs the whole vector.

## Why the square comes first

For a vector $x$ with $N$ entries, the Euclidean length is a single nonnegative number.

$$
\texttt{out}[0] = \sqrt{\sum_{i=0}^{N-1} x[i]^2}
$$

The square removes the sign of each contribution. For $[3,-4]$, the contributions are $9$ and $16$, giving a length of $\sqrt{25}=5$. Adding the two entries first would let opposite signs cancel.

There is a second ordering constraint. If two programs each took the square root of their own contribution and added the results, they would produce $3+4=7$. The square root must wait until both contributions have been added.

## How a reduction crosses tile boundaries

A reduction combines several values into one. Here each tile contributes a sum of squares. Every partial sum uses the same units, so it can be added directly to the running total.

For a small trace, use $x=[1,2,2,-1,3]$ and a tile width of four. The input has five values, so two programs cover it.

| Program | Valid positions | Squares | Partial sum |
|---|---|---|---|
| 0 | 0 through 3 | 1, 4, 4, 1 | 10 |
| 1 | 4 | 9 | 9 |

The second program has only one valid position. Giving the three inactive positions the value zero leaves the partial sum at nine. A large negative placeholder would become a large positive contribution after squaring.

The two programs may finish in either order. Starting from zero, the shared total can go through $0,10,19$ or $0,9,19$. Both orders give a length of $\sqrt{19}\approx4.3589$.

## Why the shared total needs an atomic update

A regular read followed by a write can lose another program’s contribution. Two programs could both read zero, compute their own new totals and store 10 and 9. The last store would erase the earlier one.

An atomic addition combines the read, addition and update for one address so that competing additions do not overwrite one another. It protects each update. It does not tell a program when every other program has finished.

This distinction matters for the square root. Even a program with the largest ID can finish early. Reading the total immediately after its own addition could give a perfectly valid intermediate total and a wrong final norm.

## Where the square root runs

The **host** is the CPU running the Python launcher. The **device** is the GPU holding the input, the one-element scratch buffer and the output. A line of Python can request work on the GPU even when the result has only one element.

The starter queues the following work on the same CUDA stream.

1. A one-element buffer on the GPU is initialized to zero.
2. The Triton programs add their partial sums to this buffer.
3. PyTorch computes the square root of the CUDA tensor and copies the result into the provided output.

Operations in the same stream run in order. The square root sees the completed reduction even if the CPU has already moved on to issuing later work. No partial sum has to travel back to the CPU.

Extracting the value as a Python number would change this behavior. The CPU would need to wait for the value and receive it before doing arithmetic. Keeping a CUDA tensor throughout avoids that dependency.

## What combining operations saves

A separate squaring pass would read each input, write a temporary vector and then read the temporary vector during reduction. For float32, those three transfers account for twelve bytes per element before the final accumulation.

Squaring values as the tile is reduced removes the temporary vector. The input contributes four useful bytes per element, with roughly one multiplication and one addition per value. That gives a simple estimate of half a floating-point operation per byte, excluding the updates to the shared total.

For one million elements, the temporary vector alone would occupy four million bytes. The combined approach still needs a scratch value, but its size stays fixed as the input grows. Contiguous input tiles also let neighboring threads read nearby addresses.

A separate cost comes from contention. At a tile width of 1,024, a million elements produce 977 partial sums. Combining once per tile limits updates to the shared address. For much larger grids, a second reduction over stored partial sums can reduce contention at the cost of additional storage and another launch.

## Why answers can differ slightly

Float32 has limited precision. Adding a very small square to a large total may round away some of its contribution. Different orders of atomic additions can produce slightly different low bits even when every tile contributes exactly once.

The problem bounds the input so that the sum of squares fits in float32. The comparison tolerates ordinary rounding differences. A missing tile or a square root applied to each partial changes the mathematical result and needs a different fix.

## Common mistakes to avoid

- **Squaring the tile sum.** The square of a sum includes products between different entries.
- **Including inactive positions.** Any nonzero value in a padded position increases the sum of squares.
- **Reusing a stale total.** An atomic addition preserves whatever value was already present, so the starting value must be zero.
- **Taking the root too early.** A completed update from one program says nothing about how many programs still have work left.