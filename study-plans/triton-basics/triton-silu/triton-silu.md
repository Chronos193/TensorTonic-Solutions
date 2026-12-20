# SiLU

SiLU changes the magnitude of each number according to the number itself. It is an elementwise map, so a GPU can work on different parts of a vector independently. The interesting question is how much work each value needs between its arrival from memory and the write back to the output.

## How the sigmoid weight changes the input

For a single input $z$, the sigmoid weight is

$$
\sigma(z)=\frac{1}{1+e^{-z}}.
$$

The output is $z\,\sigma(z)$. The weight lies between zero and one in exact arithmetic. It determines what fraction of the original value survives.

* A large positive input receives a weight close to one. The output stays close to the input.
* At zero the weight is exactly one half. Multiplying zero by that weight still gives zero.
* A negative input receives a weight below one half. The result remains negative and moves closer to zero.

For a concrete example, take $z=-1.5$. The exponent is positive, so the exponential is about $4.4817$. The denominator grows to about $5.4817$, leaving a weight of roughly $0.1824$. The output is about $-0.2736$.

| Input | Exponential | Sigmoid weight | SiLU |
| ---: | ---: | ---: | ---: |
| $-4$ | 54.5982 | 0.0180 | $-0.0719$ |
| $-1.5$ | 4.4817 | 0.1824 | $-0.2736$ |
| $0$ | 1 | 0.5000 | 0 |
| $1.5$ | 0.2231 | 0.8176 | 1.2264 |
| $4$ | 0.0183 | 0.9820 | 3.9281 |

The table uses unrounded intermediate values to calculate the final column. Notice that $-4$ gives an output closer to zero than $-1.5$ does. On that part of the curve, the weight falls fast enough to outweigh the growth in input magnitude. This is why sorting numbers before applying SiLU can give a different order from sorting them afterward.

## What happens near zero

ReLU discards every negative value. SiLU changes smoothly as the input passes through zero. A small change around zero shifts both the input and its weight, so the output changes gradually.

For instance, the weights at $-0.1$ and $0.1$ are about $0.475$ and $0.525$. The outputs are approximately $-0.0475$ and $0.0525$. Both are close to half the original input. This gives a useful mental estimate for checking small values without evaluating an exponential by hand.

For opposite inputs there is also a useful identity. The two weights add to one, since $\sigma(-z)=1-\sigma(z)$. Consequently,

$$
\operatorname{SiLU}(z)-\operatorname{SiLU}(-z)=z.
$$

The two outputs for $1.5$ and $-1.5$ differ by exactly $1.5$ before rounding. A kernel that erases negative values would lose this relationship for those inputs.

## Which program owns each value

A Triton program works on a tile, a group of positions in the input vector. Each position within a tile has its own value and its own sigmoid weight. No position needs a value from a neighboring tile, and no two programs need to write the same position.

Take a length-ten vector and a teaching tile of four positions. The last program covers only two real inputs.

| Program | Positions assigned | Valid positions |
| ---: | --- | --- |
| 0 | 0 through 3 | 0 through 3 |
| 1 | 4 through 7 | 4 through 7 |
| 2 | 8 through 11 | 8 and 9 |

The last two positions of program 2 fall outside the vector. Protecting the read prevents access beyond the input allocation. Protecting the write independently prevents an update beyond the output allocation. The same positions are valid for both because the two vectors have the same length.

The starter uses a tile width of 1,024. For 1,025 inputs, the second program has just one valid position. That last value needs the same activation as every other value. The program can finish before or after the first one because the two sets of writes are disjoint.

## Keeping intermediate values local

The input and output vectors live in GPU memory. A float32 value takes four bytes. Reading one input and writing one output therefore accounts for eight useful bytes per element. Consecutive positions occupy consecutive addresses, so hardware can often combine nearby requests into fewer memory transactions.

A separate sigmoid kernel could write its weights to another vector. A second kernel would then need both the weights and the original inputs. Counting the values requested by those kernels shows what fusion can save.

| Computation | Float32 reads | Float32 writes | Useful bytes per element |
| --- | ---: | ---: | ---: |
| Produce a weight | 1 | 1 | 8 |
| Multiply using the saved weight | 2 | 1 | 12 |
| Both stages together | 3 | 2 | 20 |
| Fused activation | 1 | 1 | 8 |

In the fused version the intermediate values can stay in registers. No other program needs them. These byte counts describe the data needed by each approach. Caches and the size of individual memory transactions affect how much data actually travels to device memory.

## How much time does the exponential take?

Writing the activation as $z/(1+e^{-z})$ involves negating the input, evaluating the exponential, adding one and dividing. Writing it as a sigmoid weight times $z$ expresses the same mathematics. Counting an extra multiplication after the quotient would apply the input twice.

A GPU compiler can implement a division using several instructions. The exact sequence depends on the target and compiler settings. The number of symbols in the formula therefore cannot tell us how many cycles it takes.

Within one position the denominator depends on the exponential. While a group of GPU threads waits for a result, another group with ready inputs can make progress. How often this happens depends on how many groups are available and how many registers they need. A larger tile gives a program more independent values but may also increase register use.

For a large vector, both memory throughput and the rate of exponential operations can affect performance. Comparing elapsed times on the same GPU and input size helps determine whether fusion improved this particular workload.

## Common mistakes to avoid

* A reversed exponent makes large positive inputs shrink toward zero. Check a positive value where most of the input should survive.
* Returning the weight alone gives a positive value even for a negative input. Check the sign of the result.
* Using the sign of the input to decide whether to store can leave valid negative positions unwritten. Bounds depend on position alone.