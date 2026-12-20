# Row-Wise LogSumExp

LogSumExp combines a row of scores into a single number. It appears in log probabilities and cross entropy whenever a model needs the logarithm of a normalization factor. The central difficulty is that exponentiating a score can overflow even when the final logarithm would be small enough to represent.

## What the result means

For an input $x$ with $M$ rows and $N$ columns, the output is a vector of length $M$. Its entry for row $i$ is

$$
\texttt{out}[i] = \log \sum_{j=0}^{N-1} \exp(x[i, j])
$$

For a single score $a$, the result is $a$ because the logarithm reverses the exponential. For two equal scores $a$, the sum doubles and the answer becomes $a+\log 2$. Duplicating a score changes the result, which is why an accidental extra column matters.

The link to softmax comes from taking the logarithm of a probability. For column $j$, its log probability is $x[i,j]-\texttt{out}[i]$. All columns share the same normalization term. This exercise stops after computing that term.

## Moving a large factor outside the sum

Let $m$ be the maximum of the current row. Every exponential can be written as $\exp(m)$ times the exponential of a difference. Taking the logarithm turns the common factor into a simple addition.

$$
\log\sum_j\exp(x[i,j])=m+\log\sum_j\exp(x[i,j]-m).
$$

The largest shifted score is zero, giving a weight of one. No other weight can exceed one, so the sum lies between one and $N$ for nonempty rows of finite values. This gives a useful check on the final result.

$$
m\le\texttt{out}[i]\le m+\log N.
$$

For example, if the largest score is 7 and the row has four entries, an answer of 2 cannot be right. The shifted logarithm alone describes the extra amount above the maximum. The maximum is still part of the answer.

## When direct exponentiation fails

Float32 can represent $\exp(20)$ and $\exp(50)$. The overflow threshold for a single exponential is near $88.72$. A sum of several large finite exponentials can also overflow before the logarithm is applied.

For the row $[100,101]$, the direct exponentials exceed the float32 range. Subtracting 101 gives $[-1,0]$. The new sum is approximately $1.3679$, so the answer is $101+\log(1.3679)\approx101.3133$.

For $[-201,-200]$, both direct exponentials round to zero. Taking a logarithm of that sum would give negative infinity. Subtracting the maximum again yields $[-1,0]$, this time giving a result of about $-199.6867$.

The shifted sums in the two examples are identical. Their final answers differ by 301, exactly the difference between their row maxima. This is a useful contrast with softmax, where a common shift cancels.

## How padding changes a reduction

A row of three values fits into a tile of width four. The extra position has no input score. Its contribution must be neutral both when finding the maximum and when adding the shifted exponentials.

Take the row $[0,1,2]$. Its maximum is 2. The following table shows what happens to the fourth position.

| Position | Score | Shifted score | Weight |
|---|---|---|---|
| 0 | 0 | $-2$ | 0.1353 |
| 1 | 1 | $-1$ | 0.3679 |
| 2 | 2 | 0 | 1 |
| Padding | $-\infty$ | $-\infty$ | 0 |

The three real entries contribute about $1.5032$ in total, giving a final value of about $2.4076$. Padding with a score of zero would duplicate the first entry and add another $0.1353$. Its contribution would be $\exp(0-2)$.

More generally, if zero is included as a score and the maximum used for the shift is $m'$, that position contributes $\exp(-m')$. It contributes one only when $m'=0$. In an all-negative row such as $[-3,-2,-1]$, a padded zero also changes the maximum from $-1$ to zero. Both the shift and the set of weights have now changed.

## How the row fits on the GPU

One program owns one row. It needs the input values for two related operations, a maximum reduction and a sum of shifted exponentials. Keeping a tile available across both avoids a second pass over the input in global memory. A final logarithm and addition produce one scalar.

For $N$ float32 columns, the useful data moved is $4N$ bytes of input and four bytes of output per row. A separate array of exponentials would add a write and a read for every column. The fused design also avoids launching another kernel just to reduce that array.

The row width determines how much data a program must keep available. A width just above a power of two can leave nearly half of a tile inactive. Those positions have no real input, yet the compiled tile still needs resources. The actual cost depends on the compiler’s layout and how many warps can run together.

## Common mistakes to avoid

- **Omitting the maximum.** The shifted logarithm alone gives the same answer for rows that differ by a constant.
- **Treating zero as an absent score.** Zero is a real input with a positive exponential weight.
- **Taking logarithms before the sum.** A sum of logarithms describes a product, which is a different operation.
- **Writing an entire row.** The output contains one number per input row.