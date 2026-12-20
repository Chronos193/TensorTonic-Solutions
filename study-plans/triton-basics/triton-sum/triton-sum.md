# Sum Reduction

A reduction combines many values into a smaller result. A sum over a vector produces one number, even when the vector is much larger than a single program can process at once. The important difference from a pointwise operation is that many programs now contribute to the same destination.

## How partial sums fit together

Take ten values and group them into tiles of four. Each tile has a total that describes its entire contribution to the final sum.

| Program | Indices | Values | Partial sum |
| --- | --- | --- | --- |
| 0 | 0 through 3 | $4, -1, 2, 3$ | 8 |
| 1 | 4 through 7 | $-5, 1, -2, 0$ | $-6$ |
| 2 | 8 through 9 | $7, -4$ | 3 |

The result is $8 + (-6) + 3 = 5$. Once the second program has computed its contribution of $-6$, the other programs do not need to see the four individual values that produced it.

The groups must cover every input exactly once. A useful check is to change just one value. Increasing the value at index 8 by two should raise the last partial sum by two and raise the final total by two. An unchanged total suggests a missing position, while a change of four suggests double counting. Small integers make this check easy to interpret.

## How a tile combines its values

The first tile can form two independent pairs. One pair gives $4 + (-1) = 3$ and the other gives $2 + 3 = 5$. Combining the two results gives eight.

Both additions in the first round can happen in parallel. Adding the four numbers in a single running total would require three successive additions, each waiting for the previous result. Pairing takes the same three additions but puts them in two dependent rounds.

For eight values the pairwise pattern takes three rounds. For 1,024 values it takes ten rounds. These are dependency counts for a balanced tree. Actual GPU instructions also have to move partial results between the threads that own them.

The compiler can keep some intermediates in registers and exchange others between threads. The exact layout and communication depend on the tile and compilation choices. A single reduction in a Triton program can involve multiple hardware instructions.

## Why a missing value needs a numerical contribution

The last tile has two valid positions. Bounds checks protect the input, but a reduction also needs a value for each position included in its arithmetic.

| Values combined in the last tile | Partial sum | Overall sum |
| --- | --- | --- |
| $7, -4, 0, 0$ | 3 | 5 |
| $7, -4, 1, 1$ | 5 | 7 |
| $7, -4, 7, -4$ | 6 | 8 |

Zero is the **additive identity** because adding it leaves a value unchanged. The same rule works for a tile of entirely negative inputs. Using an arbitrary value for a missing position can change the result even if the corresponding address was never read.

A length of 1,025 is especially useful with the starter's tile width of 1,024. The second tile contains one real value. Its entire contribution must be exactly that value.

## How simultaneous updates can lose a total

Two programs have contributions of eight and negative six. The destination starts at zero. With separate reads and writes, both programs could read zero before either stores its new value.

| Event | Destination |
| --- | --- |
| Both programs read zero | 0 |
| The first writes its computed value | 8 |
| The second writes its computed value based on the old zero | $-6$ |

The correct result after both contributions is two. In this schedule, the second write erased the first contribution. A different schedule could lose the second contribution or happen to give the right answer.

An **atomic addition** makes the update indivisible with respect to other atomic additions to that address. Each contribution takes effect once. The order can vary, but the updates no longer overwrite each other based on stale reads.

The initial value matters too. If the destination already holds nine, adding the three partial sums from the first table produces fourteen. The starter clears the destination once before any program contributes. Clearing it again inside a program could erase work from a program that ran earlier.

## Why grouping changes float32 results

For ordinary finite float32 values, adding two numbers is commutative. Swapping the two operands gives the same sum. **Associativity** asks a different question. Can we change which pair gets added first and still obtain the same result?

Float32 represents numbers with limited precision. Near one hundred million, neighboring representable numbers are eight units apart. Adding one to one hundred million rounds back to one hundred million under the usual rounding rule.

Take $a = 100000000$, $b = -100000000$ and $c = 1$. Both expressions below use the same three values in the same order.

| Grouping | Rounded intermediate | Final result |
| --- | --- | --- |
| $(a+b)+c$ | $a+b=0$ | 1 |
| $a+(b+c)$ | $b+c=-100000000$ | 0 |

In the second row, the small contribution disappears before the large values cancel. That is why float32 addition is not associative. Changing the tile width, reduction tree or order of atomic updates can change which additions round first. Atomic updates protect contributions from concurrent overwrites, but each addition still has finite precision.

## Why combine values locally

At one million elements, tiles of 1,024 positions give 976 complete tiles and a final tile with 576 values. A single update from each program means 977 updates to the shared destination. Updating it separately for every input would send one million updates to that same location.

Local reduction keeps most of the work independent. The remaining updates still compete for one address. A different design can write a separate partial sum per program and combine those in another kernel, trading contention for temporary storage and another launch.

## Diagnosing a surprising total

* **Only the final few values are missing.** Check whether a partial tile contributes its valid positions.
* **A previous result appears in the next total.** Check where the destination gets its initial value.
* **Whole tiles disappear on some runs.** Check for overlapping writes before blaming rounding.
* **Grouping affects the last digits.** Look for large values of opposite signs alongside small contributions.