# Exercise 04: More Context

## Intro

In Exercise 03 greedy text got stuck on `I ' s , I ' s ,`. The model looks at
only **one** token to guess the next, so after `'` it has forgotten everything
before it.

Now the model looks at the last 1, 2, 3 or 4 tokens. A run of `n` neighbouring
tokens is called an **n-gram**: the bigrams of Exercise 02 are 2-grams, and a
model with 4 tokens of context counts 5-grams.

More context should help. But how much? To find out, you will do something new:
**measure** how good a model is, on text it has never seen.

## Input

**Dataset:** the same file as in Exercises 02 and 03,
[Friends transcripts](https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt).
If you don't have it yet:

```bash
mkdir -p data
curl -L -o data/friends.txt \
  https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt
```

Use the whole file, unchanged. The token rule is the same too, and upper and
lower case stay as they are:

```python
tokens = re.findall(r"\w+|[^\w\s]", text)
```

You should have 1,280,648 tokens. You need no libraries.

*Transcripts from [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

## Task

The rules in each step decide the exact answers, so follow them closely.

### 1. Split

A model that is tested on the text it learned from can simply remember the
answers. So hide the last 10% of the tokens while counting:

```python
cut = int(len(tokens) * 0.9)
train = tokens[:cut]
```

The **test tokens** are the ones from position `cut` to the end: the last
episodes. They begin with `an inhospitable environment !`.

From here on, **count only in `train`**.

### 2. Count, and check the coverage

Write `count_ngrams(tokens, n)`. It returns a `Counter` of all runs of `n`
neighbouring tokens, as tuples. Count the n-grams of `train` for `n` = 1 to 5.

Then write `coverage(n)`: the share of test tokens whose n-gram was seen in
training. The n-gram of a test token is the token together with the `n − 1`
tokens before it. For the first few test tokens it reaches back into `train`,
and that is fine.

### 3. Score

Good models give a high probability to the token that really comes next. The
usual score for this is **perplexity**:

```text
perplexity = exp(−average of ln P(test token | the tokens before it))
```

The average runs over all test tokens, and `ln` is the natural logarithm
(`math.log`). You can read the score as the number of tokens the model is torn
between at each step. A model that picks between 100 equally likely tokens has
a perplexity of 100. **Lower is better.**

First, score the simplest model, which looks at no context at all:

```text
P1(w) = (c(w) + 1) / (len(train) + V + 1)
```

Here `c(w)` is how often `w` occurs in `train`, and `V` is the number of
distinct tokens in `train`. The `+ 1` gives a small chance to tokens that never
occur in training.

Then think about the bigram model from Exercise 02, `count(a, b) / count(a)`.
What is its perplexity on the test tokens? How many of their probabilities are
0, and what is `ln 0`?

### 4. Mix, and compare

One zero ruins the whole score. The fix is to never trust a long context
completely, and to mix in the guess of the shorter one. Write
`prob(history, word, n, lam=0.6)`:

```text
if c(h) > 0:
    P_n(w | h) = λ · c(h, w) / c(h) + (1 − λ) · P_(n−1)(w | shorter h)
if c(h) = 0:
    P_n(w | h) = P_(n−1)(w | shorter h)
```

- `h` is the last `n − 1` tokens of the history. The shorter `h` leaves out
  its oldest token.
- `c(h, w)` is the count of the n-gram, and `c(h)` is the number of training
  n-grams that start with `h`: the sum of `c(h, w)` over all `w`.
- `λ` (`lam`) is 0.6.

In plain words: trust the long context 60%, and the shorter one with the rest.
If the long context was never seen, use only the shorter one.

Write `perplexity(n, lam=0.6)` and compare `n` = 1 to 5. **Before you run it,
guess which one wins.**

### 5. Generate

Write `greedy(start, n, k=25)`. It returns a list of tokens: `start`, then up
to `k` more. Each one is the most frequent next token after the last `n − 1`
tokens.

- Use the raw counts of order `n`, without mixing.
- If two counts are equal, take the alphabetically first token, as in
  Exercise 03.
- Stop early if the context has no next token.
- `start` needs at least `n − 1` tokens.

Print 25 tokens for each of these:

| `n` | `start` |
|---|---|
| 2 | `Joey` |
| 3 | `Joey :` |
| 4 | `Joey : Hey` |

Does more context get the model out of the loop?

## Check your answers

Use your code to answer:

1. How many training and test tokens are there? How many test tokens never
   occur in training?
2. How many distinct n-grams does `train` have for `n` = 1 to 5? What is the
   coverage for `n` = 2 to 5?
3. What is the perplexity with no context? For how many test tokens does the
   plain bigram model, without mixing, give a probability of 0?
4. What is the perplexity for `n` = 1 to 5? How much context works best?
5. What are the three greedy texts?

<details>
<summary>Answers</summary>

1. 1,152,583 training tokens and 128,065 test tokens. 1,820 of the test tokens
   never occur in training.
2. The longer the sequence, the more often it is new:

   | n | Distinct n-grams in training | Test n-grams seen in training |
   |---|---|---|
   | 1 | 21,978 | |
   | 2 | 183,406 | 87.4% |
   | 3 | 495,972 | 63.5% |
   | 4 | 764,203 | 39.9% |
   | 5 | 943,072 | 21.9% |

   Almost four out of five 5-token test sequences were never seen.
3. With no context the perplexity is 366.9.

   The plain bigram model gives 16,140 test tokens a probability of 0. `ln 0`
   is minus infinity, so the average is too, and the perplexity is
   **infinite**. A single zero would be enough. (Python's `math.log(0)` raises
   an error instead.)
4. Two tokens of context work best:

   | Context | n | Perplexity |
   |---|---|---|
   | none | 1 | 366.9 |
   | 1 token | 2 | 95.3 |
   | 2 tokens | 3 | **70.8** |
   | 3 tokens | 4 | 74.3 |
   | 4 tokens | 5 | 82.2 |

   If you get 360.0 for `n` = 1, you forgot `+ V + 1`.
5. The texts are:

   ```text
   n = 2: Joey : ( He ' s , I ' s , I ' s , I ' s , I ' s , I ' s
   n = 3: Joey : ( entering ) Hey ! Rachel : Oh , I ' m sorry , I ' m sorry , I ' m sorry , I
   n = 4: Joey : Hey ! Joey : ( entering ) Hey ! Monica : ( entering ) Hey ! Monica : ( entering ) Hey ! Monica : (
   ```

   The sentences get better, but greedy still ends in a loop, only a longer
   one.

</details>

## What the scores say

**More context helps, then hurts.** The second token of context improves the
score a lot. After that, most of the longer sequences were never seen. Even
when a 4-token context was seen, in almost a third of the cases it occurred only
once or twice, and the model still trusts it 60%.

**The exact turning point depends on the mixing.** We chose `λ = 0.6`, and
other values move it. With 0.5, 3 tokens of context are a little better than 2
(70.7 against 71.8). With 0.8, 2 tokens still win (79.3), but 3 and 4 tokens do
worse than a single one (100.1 and 126.3 against 87.5). The pattern is the
lesson, not the exact number: at some point, counting runs out of text.

**LLMs get past this ceiling.** They use thousands of tokens of context. They
can, because they don't look up exact sequences. They turn tokens into lists
of numbers, called vectors, and combine those, so a sequence they have never
seen can still resemble ones they have.

## Where next

Counting can't use long contexts, because almost every long sequence is new.
But many new sequences are *like* old ones. If the program knew that `two` and
`three` are alike, a sequence never seen with `three` could borrow from the
same sequence seen with `two`.

How can a program measure "alike"?
[Exercise 05: Words as Vectors](../05-word-vectors/) gives every word a vector
for that. Vectors alone will hardly improve today's score. They are the
material that later models are built from.

## Extra exercises

- **E1. Tune λ.** Try 0.5, 0.7 and 0.8. Why does a high λ punish long contexts
  the most? Why is it cheating to choose λ on the test text, and what could you
  do instead?
- **E2. Sample, don't loop.** Change `sample` from Exercise 03 so that it uses
  2 tokens of context, and keep its `temperature`. Do the loops go away? Then
  use 4 tokens of context. Why does the temperature change so little now, and
  how much of the text is copied straight from the transcripts?
- **E3. Characters.** Repeat the exercise with characters as tokens, as in
  Exercise 01. How long can the context get before the coverage collapses? Why
  is that so different from words?
- **E4. How much text would we need?** Count only the first half of `train` and
  compare the coverage of 5-grams with 21.9%. Guess how it would grow with ten
  times more text.
