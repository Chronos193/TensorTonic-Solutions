# Scaled Dot-Product Attention

A query determines how much each value row contributes to one output row. The keys provide the features used to make that choice. The values provide the information that gets combined. Changing a value can change the output even when every attention weight stays the same.

## Reading the score matrix

A query and a key each have $D$ features. Their dot product pairs the features at matching positions and adds the products. For query $i$ and key $j$, the scaled score is

$$
S_{ij} = \frac{1}{\sqrt{D}}\sum_{d=0}^{D-1} Q_{id}K_{jd}.
$$

The transpose in $QK^\top$ expresses which features to pair. The original key matrix already holds a complete key in each row. A separate transposed copy is unnecessary.

Fix a query index and read across its score row. A larger score gives that key more influence relative to the other keys in the row. Reading down a column answers a different question about how several queries score the same key. Each query needs its own distribution over keys, so normalizing down columns would mix unrelated decisions.

| Quantity | Row identifies | Column identifies |
| --- | --- | --- |
| Query matrix | Query | Feature |
| Score or weight matrix | Query | Key |
| Value matrix | Key position | Value feature |
| Output matrix | Query | Value feature |

The first multiplication sums over features. The last multiplication sums over keys. This distinction is easy to miss when the feature count happens to equal the sequence length.

## Why scale the scores?

When independent feature products have mean zero and variance one, the sum of $D$ such products has variance $D$. Dividing by $\sqrt D$ brings its variance back to one under these assumptions. Actual features can be correlated, but the calculation explains why a wider head can produce more extreme scores.

Softmax turns differences in scores into ratios of weights. A gap of one gives the higher score about $2.72$ times the weight of the lower score. A gap of four makes that ratio about $54.6$. Scaling therefore changes how strongly the largest score dominates. Dividing the final output by the same factor would only shrink its magnitude.

## From three scores to one feature

Take $N=3$ and $D=16$. For one query, let the three dot products be $8$, $4$ and $0$. Dividing by four gives the scores $2$, $1$ and $0$. The first feature of the three value rows is $3$, $6$ and $9$, respectively.

Subtracting the same number from all scores multiplies every exponential by the same factor. That factor cancels in the ratio. Choosing the row maximum $m$ keeps every shifted score at or below zero and gives at least one exponential equal to one.

$$
P_{ij}=\frac{\exp(S_{ij}-m)}{\sum_{k=0}^{N-1}\exp(S_{ik}-m)},\qquad m=\max_{0\le k<N}S_{ik}.
$$

| Key | Score | Shifted score | Exponential | Weight |
| --- | --- | --- | --- | --- |
| First | 2 | 0 | 1 | 0.6652 |
| Second | 1 | $-1$ | 0.3679 | 0.2447 |
| Third | 0 | $-2$ | 0.1353 | 0.0900 |

The exponential sum is about $1.5032$. Using unrounded weights, the output for this feature is about $4.2744$. The other fifteen features use the same weights with their own three values. Each output feature lies between the smallest and largest corresponding input values, up to rounding.

## When a row is shorter than its tile

A tile holding four scores has one spare position in the example. A real score of zero already belongs to the third key. Filling the fourth position with another zero and including it in the reduction would give that position an exponential of $e^{-2}$ too. The denominator would increase even if the extra position were never stored.

More generally, an included zero contributes $e^{-m}$ after the shift, where $m$ is the maximum used for that row. This equals one only when $m=0$. If all real scores are negative, the extra zero can even become the maximum. A large shift can then cause every real exponential to underflow.

Negative infinity lies below every finite score. After subtraction of the finite row maximum, its exponential is zero. A fixed negative constant lacks this guarantee for scores below that constant. Every query in this exercise has at least one valid key, so a finite row of real scores always supplies a maximum.

The role of padding changes once the weights are available. An absent key has no value to add to the weighted sum. Zero is the neutral contribution for that addition. Carrying negative infinity into multiplication could instead produce an invalid result.

## How work is shared across the three stages

The supplied launch groups keys in sets of sixteen for score computation. With $N=35$, three programs cover each query. Their key ranges contain sixteen, sixteen and three real keys. Each program can compute its scores independently because it has all the features for each pair.

The softmax stage needs a common denominator across all thirty-five scores. Normalizing each group independently would create three distributions, each summing to one. Combining them directly would give the row a total weight of three. The full score row in scratch memory lets a single program see the entire comparison.

The final stage can process keys in groups again. The weights already share a denominator, so partial weighted sums can be added across groups. One program owns the output row and can keep its running sums across those groups.

## The cost of storing scores

At $N=512$, the scratch matrix holds $262{,}144$ float32 entries, or one MiB. The score stage writes it, softmax reads and overwrites it, and the final stage reads the weights. These four logical passes account for four MiB of scratch accesses before counting the input and output tensors. Caching can change the actual traffic to device memory.

Doubling the sequence length quadruples the number of score entries. This growth motivates attention algorithms that track partial normalization statistics while processing smaller groups of keys.

## Checks for common mistakes

* **Equal scores** give equal weights. The result should be the mean of the value rows, regardless of the common score.
* **A single key** has weight one. Its value row should pass through unchanged.
* **Identical values** should survive any distribution of weights. A smaller output near a tile boundary can indicate that padded positions took some probability.
* **Changing one query** can affect its own output row only. Changes elsewhere suggest that normalization crossed query boundaries.