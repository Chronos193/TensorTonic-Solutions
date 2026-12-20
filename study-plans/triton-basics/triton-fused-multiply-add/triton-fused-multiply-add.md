# Fused Multiply-Add

A weighted update combines a scaled value with a value already at the same position. For example, a vector of corrections can be scaled by a learning rate before being added to a vector of parameters. Each position needs just two input values and one shared scale.

## Which values belong together

Let $x$ and $y$ be vectors of length $N$ and let $a$ be the scale. The product uses $x$ and the scale. The value from $y$ is added afterwards, so changing the scale leaves the contribution from $y$ unchanged.

The scale travels as a single number. Applying the same number across the tile is called **broadcasting**. There is no need to build an additional vector of $N$ copies. With $a=0$, every output should equal the corresponding value of $y$. This gives a quick way to spot a mix-up between the two inputs.

## How the work divides into tiles

A tile groups adjacent positions so that one Triton program can process several values together. A program can finish its own tile without waiting for the other programs because no output uses an earlier output. The compiler distributes the tile's work among GPU threads. A tile with 1,024 positions does not require 1,024 threads.

For a small example, take $a=2.5$ and split six positions into tiles of four. The product column shows the arithmetic before addition. It does not require a separate tensor.

| Position | Program | $x$ | $y$ | Product | Result |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 1 | 10 | 2.5 | 12.5 |
| 1 | 0 | 2 | 20 | 5 | 25 |
| 2 | 0 | 3 | 30 | 7.5 | 37.5 |
| 3 | 0 | 4 | 40 | 10 | 50 |
| 4 | 1 | 5 | 50 | 12.5 | 62.5 |
| 5 | 1 | 6 | 60 | 15 | 75 |

The second program covers positions 4 through 7. Its last two positions have no corresponding elements in either input. A **mask** identifies the valid positions so the program can skip both reads and the write for each invalid position. Protecting only the write would still allow reads beyond the end of both vectors.

The same reasoning applies when the whole vector fits inside a single tile. For three values and a tile of four, the first tile is also the partial tile. At exactly four values, all positions are valid and there is no second tile.

## Where the bytes go

Each float32 value occupies four bytes. Count the useful bytes read from the two vectors and written to the output. This count excludes the scalar argument and any unused space in a hardware memory transaction.

| Program | Read from $x$ | Read from $y$ | Write to output | Total bytes |
| --- | --- | --- | --- | --- |
| 0 | 16 | 16 | 16 | 48 |
| 1 | 8 | 8 | 8 | 24 |
| Both | 24 | 24 | 24 | 72 |

Now split the work between two kernels. The first writes six products to a temporary vector, and the second reads those products back. That adds 24 bytes in each direction. The useful traffic rises from 72 to 120 bytes, even though the number of multiplications and additions stays the same.

In general, combining the work in one kernel reduces the count from 20 to 12 bytes per position. **Kernel fusion** saves the intermediate write and read as well as a second launch. A local name for a product inside a kernel does not by itself create a temporary vector in global memory.

## What fusion means for rounding

A second kind of fusion happens inside the arithmetic unit. A hardware fused multiply-add rounds the result once after the addition. Separate floating-point multiplication and addition can round twice. This distinction matters most when the product and the added term nearly cancel.

For a decimal illustration, use three significant digits and take $1.23$ times $4.56$, then add $-5.60$. The exact product is $5.6088$. Rounding it first gives $5.61$, leaving $0.01$ after addition. Keeping the full product through addition leaves $0.0088$. Float32 uses binary digits, but the same issue arises when the intermediate product needs more precision than the format provides.

A compiler can combine eligible operations into one instruction. Even if the arithmetic uses two instructions, a single kernel can still save the temporary vector. The instruction count and the number of tensor transfers answer different questions.

## How much work each byte supports

Counting one multiply and one addition gives two floating-point operations per 12 useful bytes, or about 0.17 operations per byte. Compared with vector addition, the extra multiply doubles the arithmetic while keeping the same vector traffic. For large streaming inputs, moving data often takes more time than doing the arithmetic.

Adjacent positions help the GPU combine nearby memory requests. Actual traffic to device memory also depends on alignment, cache hits and the size of each transaction. For very short vectors the time to launch a kernel can dominate. A 40% reduction in useful bytes therefore does not imply a 40% reduction in elapsed time.

## Common mistakes to avoid

* Scaling the sum changes the coefficient of $y$. A nonzero $y$ and a scale different from one expose this error.
* Giving every program the first tile leaves later positions unwritten, even if every individual calculation is correct.
* Skipping an incomplete tile drops valid positions. In the six-element example, the last two results would be missing.
* Writing into one of the input vectors changes values that other computations may still need. The supplied output owns the results.