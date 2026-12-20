# Dropout (Inverted Scaling)

Dropout is a training technique that randomly removes some activations during a forward pass. A model then has to learn with different subsets of its activations available. In this exercise the decisions have already been made, so the GPU’s job is to apply them consistently and scale the surviving values.

## What the mask represents

Each entry in the supplied mask describes one position in the input vector $x$. A one means the value survives and a zero means the output at that position is zero. The mask and input both contain $N$ float32 entries. The drop probability $p$ is a single number shared by the vector.

$$
\texttt{out}[i] = x[i] \cdot \texttt{mask}[i] \cdot \frac{1}{1 - p}
$$

The probability describes how the mask would normally be sampled. Once the mask has been supplied, it completely determines which positions survive. Two calls with the same input, mask and probability should produce the same output.

For example, a probability of $0.5$ does not guarantee exactly two surviving entries in every group of four. A particular group can keep all four, lose all four or have any number in between. Counting the ones to estimate a new probability would change the operation.

## Why kept values get larger

Take a single activation with value 6 and a drop probability of $0.25$. The chance of keeping it is $0.75$. If a kept value stayed at 6, the average over many independent masks would be only $0.75\times6=4.5$.

Inverted dropout scales a kept value to $6/0.75=8$. The two possible outcomes now have the following contributions to the average.

| Outcome | Probability | Output | Contribution |
|---|---|---|---|
| Dropped | 0.25 | 0 | 0 |
| Kept | 0.75 | 8 | 6 |

For a general input value $x[i]$, the expected output under random sampling is

$$
p\cdot 0+(1-p)\frac{x[i]}{1-p}=x[i].
$$

This equality describes an average over repeated random masks. Any particular output can differ substantially from the input. Near $p=1$, the surviving values are especially large. For example, a kept value is multiplied by 100 at $p=0.99$.

## Training and evaluation

During training, a layer typically samples a fresh mask for each forward pass. The backward pass needs the same keep decisions to determine which gradients can pass through. A saved mask is one way to make those decisions available again.

In standard evaluation mode, inverted dropout returns the input unchanged. The scaling already happened during training. For the activation of 6 above, evaluation returns 6 every time. Returning either 0 or 8 would still be applying dropout.

The supplied mask in this problem separates the arithmetic from random number generation. A fixed mask makes the result reproducible, while the operation itself remains the training transformation.

## Two different decisions at the end of a tile

A program handles a contiguous tile. At each position it needs to answer two questions.

- **Does this position exist?** The vector length determines whether reading or writing memory is safe.
- **Should the activation survive?** The supplied mask determines the value to write at a valid position.

For a six-element vector and tiles of four, the second program covers positions 4 through 7. Let $p=0.5$ and let the last two inputs be 5 and 6, with mask values 1 and 0.

| Position | In bounds | Mask | Action |
|---|---|---|---|
| 4 | Yes | 1 | Write 10 |
| 5 | Yes | 0 | Write 0 |
| 6 | No | Unavailable | Skip |
| 7 | No | Unavailable | Skip |

Position 5 is the important distinction. Skipping its store could leave an old value in the output buffer. At positions 6 and 7, even loading the dropout mask would access memory beyond the vector.

## What each program moves

Each output uses one activation and one mask entry from the same index. The two arrays occupy separate memory, so each needs its own read. Nearby positions in each array can be read together efficiently. No program needs the output from a neighboring tile.

With float32 data, the two reads and one write account for twelve useful bytes per position. Applying the mask and multiplying by a shared scale costs about two multiplications per position. For large vectors, the amount of data moved can matter more than the arithmetic.

A separate masking pass would write a temporary vector that a scaling pass would have to read again. Combining the two operations saves those transfers. A compact mask could reduce traffic further, but it would also change the input format and require decoding. Here the caller supplies ordinary float32 entries.

## Common mistakes to avoid

- **Drawing a second mask.** This loses the exact keep decisions the caller supplied.
- **Dividing by the drop probability.** The scale depends on the probability of keeping a value. At $p=0$, that probability is one.
- **Skipping dropped outputs.** A zero in the mask represents a real output position with a required value.
- **Using the observed keep fraction.** Even a tile with a single survivor uses the same scale as every other tile.