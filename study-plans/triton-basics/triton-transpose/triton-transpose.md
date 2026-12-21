# Tiled Transpose

A transpose exchanges the rows and columns of a matrix. If a dataset has one row per sample, its transpose has one row per feature. This can help a later operation read all the samples for one feature together. The challenge on a GPU is that values close together in the input can land far apart in the output.

## The same values in a different order

Take three samples with four features each. The first column holds the same feature for all three samples.

| Sample | Feature 0 | Feature 1 | Feature 2 | Feature 3 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5 | 8 | 2 | 6 |
| 1 | 9 | 4 | 7 | 1 |
| 2 | 3 | 0 | 8 | 5 |

Reading down the first column gives 5, 9 and 3. Those values become the first row below. The other features follow the same rule.

| Feature | Sample 0 | Sample 1 | Sample 2 |
| --- | ---: | ---: | ---: |
| 0 | 5 | 9 | 3 |
| 1 | 8 | 4 | 0 |
| 2 | 2 | 7 | 8 |
| 3 | 6 | 1 | 5 |

The value 7 moves from row 1, column 2 to row 2, column 1. Transposing a second time sends it back to its original position. This works for every element because exchanging the two coordinates twice restores the starting pair.

## How a position becomes an address

A **stride** tells you how many elements to move in memory when a coordinate increases by one. In a packed row-major matrix, moving one column to the right advances by one element. Moving one row down advances by the width of the matrix.

The sample matrix has four columns. Starting at offset zero, the second row starts at offset 4, and the 7 sits two places farther along at offset 6. The output has three columns. Its third row starts at offset 6, so the 7 goes to offset 7.

The offsets below count elements from the start of their respective buffers.

| Value | Input offset | Output offset |
| ---: | ---: | ---: |
| 9 | 4 | 1 |
| 4 | 5 | 4 |
| 7 | 6 | 7 |
| 1 | 7 | 10 |

Each input step advances by one, but each output step advances by three. A rectangular example makes it easy to see why the output needs its own row stride. With a square matrix, using the input width for both rows can hide this mistake.

Some libraries expose a transpose as a view. They change the shape and strides used to interpret the original storage. Here a separate output buffer must contain the rearranged values, so each value needs a destination in that buffer.

## What one program owns

A tile groups nearby entries into a rectangle. A program that owns two input rows and three input columns has six positions to move. Those positions occupy three output rows and two output columns. Both the tile's location in the matrix and the positions inside the tile change orientation.

For the sample matrix, divide the input into tiles with two rows and three columns. The top left tile contains the first three features of samples 0 and 1. Its output occupies the first two columns of feature rows 0 through 2. The value 7 belongs to this tile.

The bottom right tile contains only the last feature of sample 2. Its one valid entry is 5. A tile can be partial along either axis or both, and its valid entries still have to reach the output.

Every valid position has exactly one destination. Two programs working on disjoint input tiles cannot write the same output element because reversing the destination coordinates would then give the same input position. With separate buffers, programs can finish in any order.

## Why a mask needs both coordinates

The starter uses tiles of 32 rows and 32 columns. For a matrix with 35 rows and 50 columns, four programs cover the input.

| Input tile | Valid rows | Valid columns | Entries |
| --- | ---: | ---: | ---: |
| Top left | 32 | 32 | 1,024 |
| Top right | 32 | 18 | 576 |
| Bottom left | 3 | 32 | 96 |
| Bottom right | 3 | 18 | 54 |

The counts add up to $1,750$, exactly $35\times50$. Each valid position contributes one output value. A mask marks which positions belong to the matrix, keeping the others from reading or writing memory.

A flat offset alone can be misleading. In a packed matrix of width 50, row 0, column 50 gives the same offset as row 1, column 0. The first coordinate pair is outside the matrix, even though the address is inside the allocation. This is why checking each axis matters.

## Why nearby accesses matter

A GPU can combine nearby memory requests from threads in a group. This is called **coalescing**. To see how spacing affects that opportunity, take 32 consecutive float32 values from a packed input row. Together they occupy 128 bytes.

If the output row has 64 elements, consecutive values from that input row land 256 bytes apart in the output. A group of threads writing those values together would touch 32 separate output rows. A group writing consecutive positions within a single output row would touch a much smaller address range.

The tile gives the compiler a rectangle of values to distribute across threads. A different distribution can make neighboring threads write neighboring columns, but rearranging the values may require communication between threads. Some implementations use shared memory to stage that exchange. The benefit depends on the compiled layout and the cost of moving values within the program.

## What a bandwidth measurement tells you

Let $M$ be the number of input rows and $N$ the number of columns. Each float32 value accounts for four bytes read and four bytes written. The useful data volume is $8MN$ bytes. The 35 by 50 matrix therefore accounts for 14,000 bytes.

Dividing useful bytes by elapsed kernel time gives effective bandwidth. Cache hits can reduce traffic to device memory, while scattered accesses can transfer extra bytes. Address spacing alone cannot tell you the elapsed time or a fraction of peak bandwidth.

For a useful comparison, time a copy and a transpose of the same data on the same GPU after warmup. Both move the same useful volume. Try several matrix sizes because launch overhead can dominate small operations, and repeated runs on a small input may reuse cached data.

## Common mistakes to avoid

* **Reshaping the buffer.** Changing a packed matrix's dimensions while keeping its flat order leaves the first three values as 5, 8 and 2. The first output row needs 5, 9 and 3.
* **Moving whole tiles only.** A tile can reach the right region while its entries still have the input orientation.
* **Masking only reads.** A placeholder for a missing input has no valid output destination. Writing it can overwrite another tile's result.