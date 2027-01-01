# Triton Row-Wise Softmax

Each attention query assigns scores to a set of possible keys. Softmax turns one row of scores into a probability distribution over those keys. A very large score in a different row belongs to another query and must have no influence on this distribution.

## What a score difference means

Softmax gives each score an exponential weight. Increasing a score by one multiplies its weight by about 2.72 relative to an unchanged neighbor. Adding one to every score multiplies all the weights by the same factor, leaving the probabilities unchanged.

Consider the rows [1002, 1000, 1002] and [2, 0, 2]. Their score differences are identical, so they should give the same result. Directly computing the exponential of 1002 would overflow in float32.

| Quantity | First position | Second position | Third position |
| --- | --- | --- | --- |
| Score relative to the row maximum | 0 | −2 | 0 |
| Exponential weight | 1 | 0.1353 | 1 |
| Probability | 0.4683 | 0.0634 | 0.4683 |

Both rows have a total shifted weight of about 2.1353. At least one position has weight one, so a nonempty row of finite scores always has a positive denominator. Very small weights may round to zero without causing division by zero.

## What a row must share

Every column needs the same maximum and the same sum of weights. These are reductions, operations that combine many values into a single result. The maximum establishes a safe numerical range. The sum determines how much of the total weight belongs to each column.

A program that can keep the row on the chip can reuse these intermediate values without repeatedly sending the row to global memory. A very wide row also puts pressure on the storage available to the program. Having fewer memory transfers does not guarantee that every row width runs equally fast.

## Inactive positions and negative scores

A program may have room for more columns than the row contains. Those extra positions must contribute nothing to either reduction.

Take a row with two scores of −4 and room for four positions. The two valid probabilities should each be one half. If two fictional zeros enter the distribution, the zeros receive much more weight than either real score. The real probabilities then add up to only about 0.018.

Negative infinity is useful because it cannot exceed any finite score and its exponential weight is zero. A zero weight and a score of zero have very different meanings.

## Logical width and row spacing

A matrix containing three columns may have five storage locations between the beginnings of successive rows. The remaining two locations are padding. They affect the starting address of the next row but do not represent scores.

The width determines which values compete for probability. The row stride determines where the next competition begins. Treating them as interchangeable can produce a correct first row followed by incorrect later rows.

Three checks reveal different mistakes. Equal scores should receive equal probability, a single-column row should return one, and shifting an entire row by a constant should preserve its distribution within rounding error.