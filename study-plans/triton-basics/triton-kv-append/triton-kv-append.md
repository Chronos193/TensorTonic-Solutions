# KV Cache Append

During decoding, an attention layer needs the keys and values of earlier tokens. Keeping them in a cache lets the layer reuse them without computing them again. The current token contributes one new key vector and one new value vector. Both belong at the same token position in their respective caches.

## What changes in one append

Given new vectors $k_\text{new}, v_\text{new} \in \mathbb{R}^{D}$ and pre-allocated caches $K_\text{cache}, V_\text{cache} \in \mathbb{R}^{T_\text{max} \times D}$, the kernel writes

$$
K_\text{cache}[\text{pos}, :] \leftarrow k_\text{new}, \quad V_\text{cache}[\text{pos}, :] \leftarrow v_\text{new}
$$

The two caches already have space for up to $T_{\text{max}}$ tokens. Each row holds $D$ features. The integer $\text{pos}$ selects the destination row. Appending here means writing to that row in place. The buffers keep their original shapes and every other row keeps its contents.

For example, a cache with room for 512 tokens can hold a sequence of length 19. The next token belongs at position 19 because the first 19 tokens occupy positions 0 through 18. Using the capacity as the next position would send the write past the end of the cache.

## One launch can update two caches

A launch starts a grid of programs. Each program owns a range of feature columns and copies that range for both the key and the value. The two vectors have the same width and use the same row number, so a program can reuse its column positions and boundary checks.

Count the launches for one token in a model with 32 attention layers. Assume each layer appends once and each launch covers the whole feature width.

| How a layer writes its new vectors | Append launches per layer | Append launches per token |
| --- | --- | --- |
| Separate kernels for the key and the value | 2 | 64 |
| One kernel for both vectors, as in this exercise | 1 | 32 |

A layer with 2,048 features and tiles of width 1,024 needs two programs in its grid. Those two programs still start with a single launch. Changing the number of tiles changes the grid size. Splitting the two writes into separate kernels changes the launch count.

The table counts only dedicated append kernels. If the operation that produces the keys and values writes directly into the cache, it can remove the separate append launch entirely. The data still has to reach both destinations.

## Finding a position in a flat buffer

In a contiguous row-major cache, every row contains $D$ consecutive values. To reach the start of row $r$, skip $r$ complete rows. A column $j$ in that row therefore lies at element offset $rD+j$. The key and value buffers have separate starting addresses even though their offsets match.

The new vectors contain just one row each. Column $j$ in a source vector is already at offset $j$. Applying the destination row offset to the source would skip values that do not exist.

## A partial tile at the row boundary

Take four rows of six features each. Position 2 selects the third row. Use a tile width of four so that the final program has two extra positions.

| Row | Flat offsets | Required change |
| --- | --- | --- |
| 0 | 0 through 5 | Preserve |
| 1 | 6 through 11 | Preserve |
| 2 | 12 through 17 | Replace in both caches |
| 3 | 18 through 23 | Preserve |

The first program handles columns 0 through 3. It copies the first four entries of each vector into offsets 12 through 15 of the corresponding cache. The second program covers columns 4 through 7. Only columns 4 and 5 exist, so the last valid writes go to offsets 16 and 17.

Offsets 18 and 19 are real addresses inside the cache. Writing there may finish without an error while quietly damaging the next row. The boundary that matters is the width of the selected row. The same check protects the two input reads because there are only six source values.

If the selected position were 3, the valid destination offsets would be 18 through 23. The same mistake would now reach past the entire allocation. Checking the last row and a middle row exposes two different consequences of a missing boundary check.

## How much data moves

Each feature requires a key read, a value read and two writes. With four bytes per float32 value, the useful traffic is $16D$ bytes. At $D=128$ that is 2,048 bytes, regardless of how many rows the cache can hold. Copying the whole cache on each append would make the work grow with capacity even though only one row changes.

Combining the writes saves a launch while keeping the same useful byte count. For a short vector, the time to dispatch a kernel can be large compared with the copy itself. The actual savings depend on the GPU and how the surrounding computation is scheduled.

## When several tokens arrive together

During prompt processing, several tokens may be available at once. Each token needs its own row. Programs can divide the work across tokens as well as feature columns, provided they agree on which row belongs to each token. If two programs attempt to replace the same cache entry with different values, there is no reliable final value.

## Checks for a correct append

* **Preserve the history.** A row full of zeros can hide accidental clearing. Start with distinct values in the surrounding rows and check that they survive.
* **Keep the two vectors separate.** A key and a value can have identical shapes while carrying different information. Copying the key twice can leave both shapes correct and the attention result wrong.
* **Keep the row stride separate from the tile width.** The row starts depend on the stored feature count. Changing the tile width should never move a token to another row.