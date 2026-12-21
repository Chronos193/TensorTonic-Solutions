# Block-Pointer Matmul

A matrix product contains many dot products that share the same data. Every entry in a given output row uses the same row of the left matrix. Every entry in a given output column uses the same column of the right matrix. A tile groups nearby outputs so the program can reuse pieces of both inputs.

A block pointer describes a rectangular region of a larger tensor. It keeps the tensor layout and the current tile position together. This makes it possible to reason about a tile in row and column coordinates even when its rows are separated by a large distance in memory.

## Which data belongs to one program?

Let $A$ have shape $(M,K)$ and $B$ have shape $(K,N)$. An output at row $i$ and column $j$ depends on the entire row $i$ of $A$ and the entire column $j$ of $B$. The shared index $k$ pairs the column of the first matrix with the row of the second.

For a region of the output, the row range picks a horizontal strip of $A$ and the column range picks a vertical strip of $B$. A program can consume the strips a piece at a time. For a piece covering $b$ positions along $K$, a tile of $h$ output rows and $w$ output columns needs these regions.

| Matrix | Tile shape | What stays fixed as the sum grows |
| --- | --- | --- |
| $A$ | $h\times b$ | Output row range |
| $B$ | $b\times w$ | Output column range |
| $C$ | $h\times w$ | Both output ranges |

All $h\times w$ sums belong to the same program throughout. Neighboring programs may read overlapping data, but they own separate output regions. No other program has to finish these sums.

## How the pointer describes a tile

The full shape sets the limits of the matrix. The tile shape gives the size of the rectangle a program works with at once. A $64\times32$ rectangle can lie partly outside a matrix with only seventeen rows. The rectangle stays the same size even though only seventeen rows contain real data.

The offsets locate the top left corner of the rectangle within the matrix. The strides describe how a step in each logical direction changes the memory location. For row stride $s_r$ and column stride $s_c$, the distance in elements from the base to position $(r,c)$ is

$$
r\,s_r+c\,s_c.
$$

In a contiguous row-major matrix with eleven columns, moving down one row advances eleven elements. A tile only three columns wide still uses that full row stride. Starting at row two and column four gives offset $26$. The element directly below it sits at offset $37$. Using the width of the tile as the stride would land at offset $29$, in the original row.

The layout order describes which dimension changes fastest in memory. Consecutive columns are adjacent in this example. The order helps describe the layout to the compiler, while the actual instructions depend on the target device and the compiled kernel.

## Following one sum across two pieces

For a small arithmetic example, take a row of $A$ containing $[2,3,-1,4,5]$ and a column of $B$ containing $[1,2,6,3,-2]$. Group the five pairs into pieces of three to see how the final piece works. The supplied kernel uses a wider tile.

| Shared positions | Products | Partial sum | Running sum |
| --- | --- | --- | --- |
| 0, 1, 2 | $2,6,-6$ | 2 | 2 |
| 3, 4, padding | $12,-10,0$ | 2 | 4 |

The second piece begins three columns farther right in $A$ and three rows farther down in $B$. Both moves cover the same distance in the shared index. Their distances in memory differ because one follows columns and the other follows rows.

The last position of that second piece has no pair. Its contribution must be zero. Repeating the last valid pair would add another $-10$ to the sum, even though the output position itself is perfectly valid.

## Boundary checks and padding answer different questions

A boundary check determines whether a position lies inside the original matrix. On a load, a checked position outside the matrix has no input element to read. The calculation still consumes a rectangular tile, so it also needs a defined value in that position. With no explicit padding choice, a checked load can leave the value undefined.

For multiplication, zero padding on both inputs supplies a known zero product. Zero on one side alone is unsafe if the other side is undefined. For example, floating-point multiplication of zero by a NaN still produces a NaN. A single such product can contaminate the entire sum.

The output has a different requirement. A position beyond the final row or column has no destination. Skipping the write protects neighboring memory. Writing a zero there would still be an invalid access.

## A corner tile in the supplied layout

Take $M=65$, $N=129$ and $K=33$. The launcher assigns $64\times64$ output tiles and groups the shared dimension into pieces of thirty-two. Two row groups and three column groups cover the output. The bottom right tile begins at row $64$ and column $128$ with zero-based indexing. Only one position in that tile belongs to the result.

| Part of the calculation | Valid data in the corner program |
| --- | --- |
| First input pair of tiles | 32 values from the last row of $A$ and 32 from the last column of $B$ |
| Second input pair of tiles | One value from each matrix at shared index 32 |
| Output tile | One sum at $(64,128)$ |

The second pass still has thirty-two positions along the shared dimension. Thirty-one of them lie outside the matrix. Checking the final store alone would save the one valid sum even if those positions had already corrupted it. This explains why output protection and input padding are both essential.

## Reuse within a full tile

For a full piece, the program requests $64\cdot32$ entries of $A$ and $32\cdot64$ entries of $B$. Together these support $64\cdot64\cdot32$ scalar products. Each input entry participates in sixty-four products within that piece. This is a count of mathematical reuse. Cache behavior and the instructions generated for the device determine the actual memory traffic.

The corner program does far less useful arithmetic than a full tile. A larger tile can improve reuse on a large, regular matrix while wasting work on a narrow edge. Matrix shape matters when comparing tile sizes.

## Diagnosing an incorrect product

* **Only the first piece is correct.** Advancing a block pointer gives a new position. Reusing the original pointer causes the same input region to be read again.
* **Full tiles work but shorter sums fail.** Check how missing terms enter the dot product. A valid output index says nothing about the validity of every input pair.
* **Values shift between rows.** Check the full matrix strides and the starting offsets independently. A correct first row can hide a stride error.
* **Only the last output row or column is missing.** A partially filled tile still owns real entries. Dropping the whole tile loses those results.