# Exercise 07: Neural Bigram

## Intro

In Exercise 06, a program learned what comes after **one** word, `How`. Now it
learns what comes after **every** word. You will build your first small
**neural network**.

There is a catch. The model may not store a big table with every pair of words.
Each word gets only **32 numbers**, and the predictions must be computed from
them:

1. **Look up** the word's 32 numbers in a table called `E`.
2. **Score** every possible next word, using a second table called `U`.
3. **Softmax** turns the scores into probabilities, as in Exercise 06.

That is the whole network: two tables of numbers, and a recipe for using them.

Here is the recipe with small numbers. Imagine only 2 numbers per word, and
only 3 possible next words:

```text
1. look up   Monica = [2, 1]

2. score     is   has [1, 1]    2×1 + 1×1    =  3
             do   has [0, -1]   2×0 + 1×(-1) = -1
             the  has [1, -2]   2×1 + 1×(-2) =  0

3. softmax   is 0.94   do 0.02   the 0.05     (rounded)
```

Both tables start with random numbers, so at first the model knows nothing. It
learns with the loop from Exercise 06: guess, measure, move.

The 32 numbers of a word are its **learned vector**. In Exercise 05 you made
such vectors by counting. This time, training has to find them.

You need Exercises 04 (test text and perplexity), 05 (similar words) and 06
(gradient descent).

## Input

**Dataset:** the same file as in Exercises 02 to 06,
[Friends transcripts](https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt).
If you don't have it yet:

```bash
mkdir -p data
curl -L -o data/friends.txt \
  https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt
```

Use the whole file, unchanged, and the usual token rule. Keep Exercise 05's
1,000 most frequent tokens. **Every other token becomes `<unk>`**, for
"unknown":

```python
import re
from collections import Counter
import numpy as np

text = open("data/friends.txt", encoding="utf-8").read()
tokens = re.findall(r"\w+|[^\w\s]", text)

freq = Counter(tokens)
vocab = sorted(freq, key=lambda w: (-freq[w], w))[:1000] + ["<unk>"]
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)                                         # 1001
ids = np.array([idx.get(w, V - 1) for w in tokens])    # the text as numbers

cut = int(len(ids) * 0.9)      # the first 90% is for training
```

**Libraries:** NumPy. If you want to draw the learning curve, matplotlib too:

```bash
pip install numpy matplotlib
```

*Transcripts from [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

## Task

### 1. Count, to have something to compare with

Write `pair_counts(seq)`. It returns a table `C` with `V` rows and `V` columns,
where `C[a, b]` says how often token `b` comes right after token `a`.

`np.add.at(C, (rows, columns), 1)` adds 1 to `C` at each of the given places,
even if a place is listed more than once.

```python
C = pair_counts(ids[:cut])             # training pairs
C_test = pair_counts(ids[cut - 1:])    # test pairs
N = C.sum()
```

The test part starts one token early, so that the first test token has a token
before it.

Now the **counted model**. It mostly uses the counted shares, and mixes in 5% of
how common each token is in general, so that no pair gets probability 0:

```python
unigram = (C.sum(axis=0) + 1) / (N + V)
counted = 0.95 * C / C.sum(axis=1, keepdims=True) + 0.05 * unigram
```

Compute its perplexity on the test pairs: take the average of `−ln` of the
probability over all test pairs, then `e` to the power of that. This is the
score your network has to compete with.

It is a strong opponent: 0.95 was the best of seven values tried on the test
text itself.

### 2. Start with random numbers

| Table | Shape | What it holds |
|---|---|---|
| `E` | 1001 rows, 32 columns | One row per token: its 32 numbers. |
| `U` | 32 rows, 1001 columns | One column per possible next token, for its score. |

Write `start(d=32, seed=0)`, which returns `(E, U)`:

```python
rng = np.random.default_rng(seed)
E = rng.normal(0, 0.1, (V, d))      # first E
U = rng.normal(0, 0.1, (d, V))      # then U
```

"Random" numbers with the same seed are the same every time, if you draw them
in the same order. So your numbers will match the answers below.

Then write two functions:

- `predict(E, U)` returns `softmax(E @ U)`, with softmax applied to **each row**.
  `E @ U` computes all the scores at once. Row `a` of the result says how likely
  each token is after token `a`.
- `loss(E, U, counts=C)` returns the average of `−ln` of the predicted
  probability, over all pairs. In words: average surprise.

```text
loss = −sum of counts[a, b] · ln P[a, b] / sum of counts     only where counts > 0
```

What is the loss before any training?

### 3. Find the gradients, and check them

In Exercise 06 the gradient was *predicted minus real*. It still is, now for
every pair of tokens:

```text
predicted count[a, b] = P[a, b] · (how often a occurs as the first token)

D  = (predicted count − C) / N
dU = E.T @ D
dE = D @ U.T
```

`D` is the mistake at the end of the model: which scores are too high, and which
are too low. But the model has two tables, so which numbers caused it? To find
out, pass the mistake **back**, last table first:

1. `U` comes last, so it gets the mistake directly: `dU = E.T @ D`.
2. `E` comes before `U`, so the mistake must go back through `U` to reach it:
   `dE = D @ U.T`.

This is called **backpropagation**. Here it is with the small numbers from the
intro. Suppose that `do` really came after `Monica`:

```text
forward    Monica [2, 1]  →  × U  →  is 0.94   do 0.02   the 0.05

mistake D  predicted − real          is +0.94  do −0.98  the +0.05
U comes last, so it gets the mistake directly:
  do's numbers  −0.98 × [2, 1]                    = [−1.97, −0.98]
then back through U, to reach E:
  Monica         0.94×[1, 1] − 0.98×[0, −1] + 0.05×[1, −2]
                                                   = [0.98, 1.83]
```

These gradients point uphill, so both tables move the other way: `do`'s numbers
in `U` go up, and Monica's go down. After one step with learning rate 0.5, `do`
has gone from 0.02 to 0.47.

**Backpropagation is not gradient descent.** Backpropagation *finds* the
gradient. Gradient descent *uses* it to take the step. In Exercise 06 there was
only one list of numbers, so there was nothing to pass back. In
[Exercise 09](../09-window-of-vectors/) you will do the same through more layers.

You don't have to derive the formulas, because you can check them.

Write `gradients(E, U)`, which returns `(dE, dU)`. Then nudge single numbers up
and down by `ε = 1e-5` and measure the slope, as in Exercise 06. Compare:

- `dE[idx["How"], 0]`, the first number of `How`;
- `dU[0, idx["do"]]`, the first number that makes the score of `do`.

### 4. Train

Write `train(E, U, steps, lr=10)`. In each step:

1. compute **both** gradients;
2. then move both tables: `E = E - lr * dE` and `U = U - lr * dU`.

Start from `start()` and train for 1,500 steps. Print the training loss and the
test perplexity after 10, 100, 500, 1,000 and 1,500 steps. This takes between a
few seconds and a minute.

### 5. Look inside

Write `neighbours(E, word, k=5)`: the `k` tokens whose rows in `E` have the
highest cosine similarity with the word's row, as in Exercise 05. Leave out the
word itself, and put ties in alphabetical order.

After 1,500 steps, print:

- the 5 most likely tokens after `How`;
- the neighbours of `Monica`, `two` and `coffee`.

## Check your answers

Use your code to answer:

1. How many training pairs are there, and how many different ones? How often
   does `do` come after `How`? What share of the training tokens is `<unk>`?
   What is the test perplexity of the counted model?
2. What are the first three numbers of `E`? What is the loss before training,
   and why?
3. What are the two gradients, by formula and measured?
4. How do the training loss and the test perplexity develop? Does the network
   beat the counted model?
5. What does the trained model expect after `How`? Which words are closest to
   `Monica`, `two` and `coffee`?

<details>
<summary>Answers</summary>

1. 1,152,582 pairs, 62,128 different ones. `do` comes after `How` 83 times. If
   you got 0, rows and columns are swapped. `<unk>` is 10.45% of the training
   tokens. The counted model has a test perplexity of 33.49.
2. 0.012573, −0.013210 and 0.064042. The loss is 6.9104, almost the same as
   `ln 1001 = 6.9088`. With small random numbers, all tokens are about equally
   likely.
3. Both ways agree:

   | Number | Formula | Measured |
   |---|---|---|
   | `dE[idx["How"], 0]` | −1.014031e-05 | −1.014033e-05 |
   | `dU[0, idx["do"]]` | 5.864925e-05 | 5.864926e-05 |

   The last digits of the measured values may differ a little on your computer.
4. The network gets close to the counted model's 33.49, but doesn't beat it:

   | Steps | Training loss | Test perplexity |
   |---|---|---|
   | 10 | 6.5197 | 647.56 |
   | 100 | 4.4403 | 77.70 |
   | 500 | 3.7843 | 42.41 |
   | 1,000 | 3.6831 | 39.19 |
   | 1,500 | 3.6062 | 36.40 |

   **Your numbers up to step 100 should match. After that they may differ.** With
   learning rate 10, some steps are a little too big, so the perplexity keeps
   jumping up and down. Tiny rounding differences between computers then grow.
   After 1,500 steps, anything from about 35 to 40 is fine.
5. The last digits may differ here too. After `How`: `do` 0.106, `did` 0.086, `are` 0.085, `about` 0.061 and `'`
   0.059. The closest words:

   | Word | Neighbours |
   |---|---|
   | `Monica` | `Ross` 0.969, `Chandler` 0.963, `Joey` 0.940, `Rachel` 0.935, `Phoebe` 0.934 |
   | `two` | `three` 0.895, `most` 0.848, `those` 0.841, `these` 0.831, `Two` 0.823 |
   | `coffee` | `kitchen` 0.889, `room` 0.873, `bathroom` 0.870, `floor` 0.864, `funny` 0.857 |

</details>

## What you have seen

**The model found the friends by itself.** Nobody told it that `Monica` and
`Ross` are alike. It only tried to guess the next token. But with 32 numbers per
word it can't remember every word separately, so words that are followed by
similar tokens end up with similar numbers.

**It needs far fewer numbers.** A table of all pairs has 1,001 × 1,001 =
1,002,001 entries. `E` and `U` together have 64,064, about 15 times fewer.

**It still doesn't beat counting.** There are two reasons. First, the training
isn't finished: the loss is about 3.6, and the lowest one possible for any bigram
model is 3.3868. Second, and more important, both models see only **one token**.
One token doesn't say much about the next, however you find the numbers.

*Don't compare these perplexities with Exercise 04's. There the model had to
choose between 23,256 tokens, here only between 1,001.*

## So why not just count?

Because counting breaks down when a model should look further back. This is how
many numbers each kind of model needs:

| Tokens it sees | Counted table | Network like yours |
|---|---|---|
| **1 (this exercise)** | **1 million** | **64,064** |
| 2 | 1 billion | 96,096 |
| 3 | 1 trillion | 128,128 |

*(The network looks up 32 numbers for each token it sees, all in the same `E`.
Only `U` grows, by 32 rows per token.)*

The table explodes, and almost all of it stays empty, as you saw in Exercise 04.
The network grows only a little.

It can also **share what it learns**. `Monica` and `Rachel` get similar numbers,
so what the model learns about one helps with the other. A table learns about
every word separately.

That is why GPT models are networks. Here you built one on a problem small
enough to check against counting.

## How long are the vectors?

You saw this table in [Exercise 05](../05-word-vectors/). Here is where your
network fits in:

| Model | Numbers per token |
|---|---|
| **Yours, in this exercise** | **32** |
| Yours, in Exercise 05 | 64 |
| [Tiny GPT, Exercise 11](../11-tiny-gpt/) | 128 |
| GPT-2 small (2019) | 768 |
| GPT-3 175B (2020) | 12,288 |
| Qwen3.5 9B (2026) | 4,096 |

In Exercise 05 the vectors came from counting. Now yours are **learned**, as in
the GPT models: they start random, and training shapes them. The vector of a
token is its row in `E`.

*Sources: the [GPT-2 small configuration](https://huggingface.co/openai-community/gpt2/blob/main/config.json) (`n_embd`), the
[GPT-3 paper](https://arxiv.org/abs/2005.14165) and the
[Qwen3.5 9B configuration](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) (`hidden_size`).*

## Watch it explained

[Backpropagation, intuitively](https://www.youtube.com/watch?v=Ilg3gGewQ5U)
by 3Blue1Brown shows with pictures how a mistake is passed back. It takes about
13 minutes and is optional. Two things are different there:

- **The model has more layers** and reads handwritten digits. Yours has two
  tables, so the mistake goes back only one step.
- **The loss is called "cost".**

It is chapter 3 of the series. Chapter 2 is the video in
[Exercise 06](../06-gradient-descent/).

## Where next

Our words have a problem. 1,820 of the test tokens never occur in the training
text, and `<unk>` hides 10% of everything that is said.
[Exercise 08: Tokens from Pieces](../08-bpe/) cuts the text into better pieces.

After that, [Exercise 09: A Window of Vectors](../09-window-of-vectors/) gives the
network what it needs most: more context.

## Extra exercises

- **E1. How many numbers?** Train with 16, 32 and 64 numbers per word. The
  perplexity jumps up and down, so compare the median of the last 50 steps, not
  only the last one. With 16 it is about 37, and with 32 about 36. What do you get
  with 64? Is it worth twice as many numbers?
- **E2. Momentum.** Let the steps pick up speed, like a ball rolling downhill.
  For each table, keep `v`, which starts at 0. In each step, compute
  `v = 0.9 * v + gradient`, then move the table by `−lr * v`. With learning rate
  3, the test perplexity after 1,500 steps is 33.82 with 16 numbers, 32.66 with
  32 and 32.27 with 64. That is level with counting, or slightly ahead. Why
  does it help?
- **E3. Two maps.** Use `place` from Exercise 05 to draw the same words twice:
  once with the vectors from Exercise 05, and once with the rows of `E`, scaled to
  length 1. What is different?
