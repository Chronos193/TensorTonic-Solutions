# Single-Pass Mean and Variance

The vectors $[3,3,3]$ and $[1,3,5]$ both have a mean of 3. Their values are spread out differently. **Population variance** measures this spread by averaging the squared distances from the mean. The first vector has variance zero. In the second, the squared distances are 4, 0 and 4, so the variance is $8/3$.

The definition presents a problem for a parallel program. A program that sees only the first part of a long vector cannot know the final mean. It can still collect everything it needs from its part of the input in one pass.

## Two totals describe the whole vector

Let $N$ be the number of values, $x_i$ the value at position $i$ and $\mu$ the mean. Expanding one squared distance gives

$$
(x_i-\mu)^2=x_i^2-2\mu x_i+\mu^2.
$$

When we average the middle term across all positions, the average of $x_i$ is $\mu$. The middle term therefore contributes $-2\mu^2$. The last term contributes $\mu^2$, leaving the average of the squares minus the square of the mean.

Call the sum of the values $S$ and the sum of their squares $Q$. The population variance $\sigma^2$ and the mean can now be written as

$$
\mu=\frac{S}{N},\qquad \sigma^2=\frac{Q}{N}-\mu^2.
$$

Both totals use the same input values. A program can contribute to each total without waiting for any other program to finish. Only the calculation that turns those totals into the final statistics depends on the entire vector.

## Why move the origin?

Subtracting a common reference $a$ from every value moves the mean by exactly the same amount. Each distance from the mean stays the same.

$$
(x_i-a)-(\mu-a)=x_i-\mu
$$

For example, the vectors $[1,2,3,4,5]$ and $[0,1,2,3,4]$ have means 3 and 2. Both have variance 2. The first element is a convenient reference because it is available before we know the mean. When the values are close together, shifting them puts their squares on a much smaller scale.

## How two tiles combine

Take $[1,2,3,4,5]$ and use a tile width of four to make the boundary easy to see. A tile is the group of positions handled by one Triton program. The first program sees four real values and the second sees one.

With the first element, 1, as the reference, the second program sees a difference of 4. If it used its own first value as the reference, it would see zero and lose the gap between the tiles.

| Tile | Differences from 1 | Sum | Sum of squares |
| --- | --- | --- | --- |
| First | 0, 1, 2, 3 | 6 | 14 |
| Second | 4 | 4 | 16 |
| Combined | All five differences | 10 | 30 |

The mean difference is $10/5=2$, giving an original mean of $1+2=3$. The variance is $30/5-2^2=2$. The squared distances from 3 are 4, 1, 0, 1 and 4. Averaging them gives the same answer.

The two tiles have different lengths. Averaging their means of 2.5 and 5 would give 3.75, giving the last value as much weight as the first four together. Combining the sums before dividing gives every input the same weight.

Tile variances also lose information about how far apart the groups are. The tiles $[1,1]$ and $[3,3]$ each have variance zero. Together they have mean 2, and every value is one unit away from it. Their combined variance is one.

## Why a partial tile matters

The starter uses tiles of 1,024 positions. A vector of length 1,025 needs a second program for just one value. That value can still dominate the result. If the first 1,024 entries are zero and the last entry is 10, the last tile contributes the entire sum of 10 and the entire sum of squares of 100.

A mask keeps positions beyond the end of the vector from reading memory. It is the difference that must be zero for an inactive position. A padded input of zero with a reference of 5 would otherwise contribute $-5$ to one total and 25 to the other. The denominator remains 1,025. Counting the unused positions would dilute the mean and change the variance.

## How programs share the totals

The launcher provides two buffers initialized to zero. Each holds one float64 number. A program forms its two contributions locally before updating those shared destinations.

Consider two programs adding 10 and 5 to the same total. With ordinary reads and writes, both might read zero before either writes. One could then store 10 and the other 5. Whichever write finishes last would replace the other contribution.

An **atomic addition** makes each update indivisible with respect to competing updates at that address. In this example, the two additions leave 15 regardless of which arrives first. The sums and squared sums have separate destinations. Once the reduction kernel finishes, the launcher can use both completed totals.

The order of additions still matters for floating-point values. Adding several small contributions together before combining them with a large number can preserve information that would be rounded away if they arrived individually.

## Why the arithmetic uses float64

Variance can be much smaller than either of the two quantities being subtracted. For $[5000,5001]$, the mean is $5000.5$. The following values are exact in ordinary arithmetic.

| Quantity | Value |
| --- | --- |
| Average of the squares | 25,005,000.50 |
| Square of the mean | 25,005,000.25 |
| Difference | 0.25 |

Near 25 million, adjacent float32 values are two units apart. Both numbers in the first two rows can round to the same value. Subtracting them would give zero and erase the entire spread.

Converting the input to float64 before squaring preserves more of the product. Widening a square after it has already been rounded cannot recover those lost digits. The launcher also keeps the totals in float64 through the subtraction and converts the two final outputs to float32.

Even float64 has finite precision. When the values are tightly clustered around a very large mean, subtracting two nearly equal numbers can still lose significant digits. This loss is called **cancellation**.

For $[50000000,50000000,50000004]$, the raw squares are around $2.5\times10^{15}$. Shifting by the first value gives $[0,0,4]$. The variance is $16/3-(4/3)^2=32/9$, about 3.56. Rounding the original mean to float32 before computing the spread would discard the fractional offset. The mean written to the output can round to the first value even though the variance is positive.

If the first value is far from the rest, the shift may help less. A two-pass method can first estimate the mean and then average squared distances from that estimate. This avoids subtracting two large averages, although the mean and the distances still have rounding error. Welford's algorithm offers another option by updating a running mean and a measure of spread together.

## What one pass saves

One million float32 values occupy 4 million bytes. If two separate reductions each read the entire input, they request 8 million bytes of input data in total. A combined reduction can use each loaded value for both calculations.

| Work for one million values | Two separate reductions | Combined reduction |
| --- | --- | --- |
| Values in full scans | 2 million | 1 million |
| Bytes in full scans | 8 MB | 4 MB |
| Reduction kernel launches | 2 | 1 |

The table counts full scans only. Each tile also needs the common reference, and the launcher reads it again for the mean. Initializing buffers and turning the two totals into the output statistics also take time. A single pass over the input can therefore involve several GPU operations.

A second read might find some values in cache. The combined kernel still has to convert the inputs, square them, reduce both quantities and update both shared totals. More programs can work on different tiles at once, but they can also contend for the same two destinations.

The compiler decides how to distribute the reductions across threads and where to keep intermediate values. Holding two partial results at once can increase register use. The effect depends on the compiled kernel and the GPU. Eliminating a full scan alone cannot predict the speedup.

For a fair comparison, time both approaches on the same GPU with the same inputs and precision. Include the same setup and final calculations in both measurements. A short vector may spend much of its time launching work, while a longer one can expose the cost of moving data or performing float64 arithmetic.

## Checks for common mistakes

* **One value.** The mean is the value itself and the population variance is zero. A divisor of $N-1$ would be undefined here.
* **A constant vector.** Every distance from the mean is zero. A large positive variance can indicate that the sum of squares and the square of the sum were confused.
* **A shifted vector.** Adding 10 to every input increases the mean by 10 and leaves the mathematical variance unchanged. A large change in the computed variance is a reason to check where rounding occurs.
* **An incomplete last tile.** A single nonzero value at the end should affect both totals. Missing that tile can leave a plausible mean while seriously changing the variance.