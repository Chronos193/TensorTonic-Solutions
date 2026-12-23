# Rotary Position Embedding

The same word can occur twice in a sentence. Its features can be similar at both occurrences, yet its distance from another word depends on which occurrence we mean. Rotary Position Embedding, often shortened to RoPE, gives attention a way to use that distance.

RoPE treats two channels as coordinates of a point in a plane. Moving to a new token position changes the angle through which those coordinates rotate. Each pair can have its own rate of rotation.

## What a rotation changes

Take the point $(3,4)$. Its distance from the origin is five. Turning it a quarter turn counterclockwise gives $(-4,3)$, still five units from the origin. The direction changed while the length stayed the same.

For a general angle, the cosine tells us where the original horizontal direction projects onto the horizontal axis, and the sine tells us how much of it points upward. The vertical direction turns by the same angle. Its horizontal component points left for a small positive turn, which accounts for the minus sign in the first output coordinate.

A cosine of $0.6$ and a sine of $0.8$ give a useful intermediate example. Both input coordinates contribute to both outputs.

| Contribution from | Horizontal | Vertical |
| --- | --- | --- |
| Original horizontal coordinate, 3 | $3(0.6)=1.8$ | $3(0.8)=2.4$ |
| Original vertical coordinate, 4 | $-4(0.8)=-3.2$ | $4(0.6)=2.4$ |
| Combined point | $-1.4$ | $4.8$ |

The new squared length is $1.96+23.04=25$. This length check works when the squared cosine and sine sum to one, up to rounding. It cannot tell us whether the turn went in the right direction. A clockwise turn also preserves length, so a sign check needs a point with a known destination.

## Why relative position matters

Attention compares a query with a key using a dot product. For two unit vectors the dot product is the cosine of the angle between them. Turning both through the same additional angle preserves that difference.

Take a query and a key that both start at $(1,0)$, with a rotation rate of 30 degrees per token position for this pair.

| Query position | Key position | Query angle | Key angle | Dot product |
| --- | --- | --- | --- | --- |
| 0 | 2 | 0° | 60° | 0.5 |
| 1 | 3 | 30° | 90° | 0.5 |
| 1 | 4 | 30° | 120° | 0 |

Moving both positions forward by one leaves their separation unchanged. Moving only the key changes the comparison. With different starting vectors, their original directions and lengths also influence the score. The part of the angular difference contributed by position still depends on the distance between the tokens when the pair rotates at a fixed rate.

The full attention score combines contributions from many pairs. A slowly turning pair can change little over several tokens while a faster pair changes substantially. The supplied tables already encode the turns for this exercise.

## Following one token through memory

A token row with six channels contains three adjacent pairs. Each pair needs one cosine and one sine. The input and output therefore advance by six values per row, while each table advances by three.

For the second token, row 1 in zero-based indexing, the positions in the flattened tensors are as follows.

| Pair | Input positions | Position in each table | Output positions |
| --- | --- | --- | --- |
| 0 | 6 and 7 | 3 | 6 and 7 |
| 1 | 8 and 9 | 4 | 8 and 9 |
| 2 | 10 and 11 | 5 | 10 and 11 |

Table position 4 belongs to the middle pair. If the program uses the input row width to find the start of the table row, it starts at 6 instead of 3. The first token can still look correct because its starting offset is zero in every tensor.

Some implementations group the first half of a row with the second half. For six channels that would pair channel 0 with channel 3. The adjacent convention used here pairs channel 0 with channel 1. Both conventions can describe rotations, but switching between them changes which features interact.

## When a tile has a spare position

The starter assigns one program to each row. The row's three pairs fit into a tile of width four. The fourth position has neither a pair of channels nor an angle. Its reads and writes must all be suppressed.

A missing mask can cause a subtle error on an interior row. The next two values in memory might be valid channels of the next token. Writing there could interfere with the program responsible for that token. On the final row the same indexing mistake can go beyond the allocation.

Each valid pair needs both original coordinates until both results have been calculated. Replacing the first coordinate with its rotated value too early changes the vertical contribution. In the worked example, using $-1.4$ in place of $3$ would produce $-1.4(0.8)+4(0.6)=1.28$ instead of $4.8$.

## Counting the data for a pair

One rotation reads two features and two table entries, then writes two features. Both output coordinates share the same angle, so we count each table entry once.

| Data | Values per pair | Float32 bytes per pair |
| --- | --- | --- |
| Input channels | 2 | 8 |
| Cosine and sine together | 2 | 8 |
| Output channels | 2 | 8 |

The tables supply **half of the values read** because two of four inputs come from the tables. Including the two output writes changes the denominator. The tables now account for **one third of all values read or written**.

For a six-channel row, the same count gives 24 bytes of input features, 24 bytes from the tables and 24 bytes of output. These 72 bytes describe useful data. Actual device memory traffic depends on caching and how the GPU groups memory accesses. A count of useful bytes alone cannot predict the time required to rotate a row.