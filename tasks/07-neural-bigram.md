# Task: Exercise 07, "Neural bigram"

## Goal

Add Exercise 07 to both tracks of the site:

- **Conventional:** `docs/conventional/07-neural-bigram/`
- **Gamified:** `docs/gamified/07-neural-bigram/`

Exercise 06 learned the next-token probabilities after **one** word, `How`,
by gradient descent. This exercise learns them after **every** word at once.
It has one twist that changes everything: the model may not store a full
table. Each word gets only **32 numbers**, and the next-token scores must be
computed from them. Those 32 numbers are the word's **learned vector**, the
same idea as Exercise 05's vectors, but now found by training instead of by
counting and SVD.

This exercise merges the "neural bigram" and "learned vectors" steps of the
earlier plan, so the numbering stays: 08 is BPE tokens, 09 a window of
vectors, 10 attention, 11 the tiny GPT.

What students should take away:

1. **A neural network is a table of numbers and a recipe.** Here: `E` gives
   every word 32 numbers, `U` turns 32 numbers into a score for every next
   word, and softmax turns scores into probabilities.
2. **Training is Exercise 06, many times over.** The gradient is still
   predicted minus real, now for every pair of words, and it flows back into
   both `E` and `U`. This is **backpropagation**: introduce the word here. See
   "Backpropagation" in Part 2.
3. **Random start.** The model starts knowing nothing: loss 6.9104, almost
   exactly `ln 1001`. The same seed always gives the same numbers.
4. **Learning gets about as far as counting, not further.** On the test text
   the trained model reaches perplexity 36.4; a well-tuned counted bigram has
   33.5; and better training (extra E2) reaches 32.7. One token of context
   only says so much, however the numbers are found. More context is the way
   forward (Exercise 09). **Don't write that the model beats counting.**
5. **The vectors make sense.** Nobody tells the model which words are alike,
   yet `Monica`'s nearest words become `Ross`, `Chandler`, `Joey`, `Rachel`
   and `Phoebe`.

Needs Exercises 04 (split, perplexity), 05 (vocabulary, cosine, neighbours) and
06 (gradient descent).

## Part 1: Data and definitions

Every number depends on these rules. State them in the exercise text.

- **Text and tokens:** the pinned *Friends* transcript, whole, with the token
  rule `re.findall(r"\w+|[^\w\s]", text)`.
- **Split:** Exercise 04's: `cut = int(len(tokens) * 0.9)`. Training tokens are
  `tokens[:cut]`, test tokens are the rest.
- **Vocabulary:** Exercise 05's 1,000 words (most frequent in the whole text,
  ties alphabetical), then `<unk>` as number 1,000. Every other token becomes
  `<unk>`: 10.45% of the training tokens. **All perplexities in this exercise
  are on these 1,001 tokens**, so they can't be compared with Exercise 04's
  table, which uses all 23,256 tokens.
- **Pair counts:**
  - `C[a, b]` counts how often token `b` follows token `a` in the training
    tokens: 1,152,582 pairs, 62,128 different.
  - `C_test` counts the pair ending at every test token, including the first
    one, whose previous token is the last training token: 128,065 pairs.
- **Baseline, the counted bigram** on the same tokens:
  - `P = 0.95 · C[a, b] / C[a].sum() + 0.05 · unigram[b]`, with
    `unigram = (C.sum(axis=0) + 1) / (N + 1001)`.
  - Test perplexity **33.49**. The weight isn't Exercise 04's 0.6: with only
    1,001 tokens the counts are more reliable, and 0.6 gives a poor 40.05.
    0.95 was the best of seven values tried on the test text, so this is a
    strong baseline. Say so.
  - The lowest training loss any model can reach is 3.3868.
- **Model:** `E` has shape (1001, 32) and `U` has shape (32, 1001).
  `P = softmax(E @ U)`, row by row; row `a` gives the probabilities of the
  next token after `a`.
- **Start:** `rng = np.random.default_rng(0)`, then
  `E = rng.normal(0, 0.1, (1001, 32))` and **then**
  `U = rng.normal(0, 0.1, (32, 1001))`. The order matters.
- **Loss:** `−Σ C[a, b] · ln P[a, b] / N`, over the pairs with `C[a, b] > 0`,
  where `N` is the number of training pairs. Test perplexity is `exp` of the
  same with `C_test`.
- **Gradients:** `D = (P · C.sum(axis=1, keepdims=True) − C) / N`, then
  `dE = D @ U.T` and `dU = E.T @ D`. In words: predicted count minus real
  count, for every pair.
- **Step:** compute both gradients first, then `E -= 10 · dE` and
  `U -= 10 · dU`. Plain gradient descent, learning rate 10, as in 06.
- **Neighbours:** cosine similarity of rows of `E`, ties alphabetical, the
  word itself left out, as in Exercise 05.

## Part 2: The exercise

### Functions

| Function | Returns |
|---|---|
| `pair_counts(seq)` | Array (1001, 1001). |
| `start(d=32, seed=0)` | `(E, U)`, as defined. |
| `loss(E, U, counts=C)` | Python float. |
| `gradients(E, U)` | `(dE, dU)`. |
| `neighbours(E, word, k=5)` | List of `(word, similarity)`. |

### Steps and answers

1. **Count.** 1,001 tokens; 1,152,582 training pairs, 62,128 different;
   `<unk>` is 10.45% of the training tokens. Counted bigram, test perplexity
   33.49.
2. **Start.** `E[0, :3]` = 0.012573, −0.013210, 0.064042. Loss 6.9104; ln 1,001
   = 6.9088. A random model is as unsure as a uniform guess.
3. **Check the gradient**, as in 06, with `ε = 1e-5`:

   | Number | Formula | Measured |
   |---|---|---|
   | `E[176, 0]` (row of `How`) | −1.014031e-05 | −1.014033e-05 |
   | `U[0, 46]` (column of `do`) | 5.864925e-05 | 5.864926e-05 |
4. **Train.** Training loss and test perplexity:

   | Steps | Training loss | Test perplexity |
   |---|---|---|
   | 10 | 6.5197 | 647.56 |
   | 100 | 4.4403 | 77.70 |
   | 500 | 3.7843 | 42.41 |
   | 1,000 | 3.6831 | 39.19 |
   | 1,500 | 3.6062 | **36.40** |

   It gets close to the counted bigram's 33.49 but doesn't pass it. The
   training loss is still above 3.3868, the lowest possible: training isn't
   finished, and 32 numbers per word can't store the whole table.
5. **Look at what it learned** after 1,500 steps:
   - After `How`: `do` 0.106, `did` 0.086, `are` 0.085, `about` 0.061, `'`
     0.059. Compare with Exercise 03's counts: `do` 0.112, `about` 0.081.
     Similar words share, so the shares move.
   - Neighbours of `Monica`: `Ross` 0.969, `Chandler` 0.963, `Joey` 0.940,
     `Rachel` 0.935, `Phoebe` 0.934.
   - `two`: `three` 0.895, `most`, `those`, `these`, `Two`.
   - `coffee`: `kitchen` 0.889, `room`, `bathroom`, `floor`, `funny`.

   Compare with Exercise 05. The groups are similar, made by a different
   method: here the vectors are whatever helps predict the next word.

### Backpropagation

Explain it in both tracks, at step 3, before the gradient check:

- **Two different things.** Backpropagation finds the gradient. Gradient
  descent uses it to take the step. Exercise 06 had only one layer of numbers,
  so there was nothing to pass back.
- **Two lines, last table first.** `D` is the error at the output, predicted
  minus real. `dU = E.T @ D` uses it directly, because `U` comes last.
  `dE = D @ U.T` passes it back through `U` to reach `E`.
- **Where it leads.** Exercise 09 does the same through more layers.

At the end, link this optional video:
[Backpropagation, intuitively](https://www.youtube.com/watch?v=Ilg3gGewQ5U) by
3Blue1Brown, chapter 3 of the series whose chapter 2 is linked in Exercise 06.
As there, say what is different: its network has more layers and reads
handwritten digits, and it says "cost" where we say "loss".

Reference: `_solutions/07-neural-bigram/solution.py` (local only, already
written). It prints every answer above:
`python3 _solutions/07-neural-bigram/solution.py data/friends.txt`. It takes
about 11 s natively.

**Measured in headless Chrome** with Pyodide v314.0.8: the same numbers to every
printed digit, including the random start. 100 steps take 9.0 s, so 1,500
take about 2 minutes. **The checks therefore stop at 100 steps**, and the full
training happens in the panel.

**Extra exercises:**

- **E1. How many numbers?** Train with 16 numbers per word: after 1,500 steps
  the test perplexity is 39.18 (32 numbers: 36.40). Try 64. When does adding
  numbers stop helping on test text?
- **E2. Momentum.** Keep a running average of the gradient and step along
  it: `v = 0.9 · v + g`, then `E -= lr · v`. With learning rate
  3, the test perplexity after 1,500 steps is 33.82 with 16 numbers, 32.66
  with 32 and 32.27 with 64: level with counting, or slightly ahead. Why
  does it help?
- **E3. Two maps.** Put the same words on a 2-D map with Exercise 05's
  `place`, once with 05's vectors and once with these. What's different?

### Conventional track

`docs/conventional/07-neural-bigram/`: README and `index.html` shell, with the
usual sections and the answers in collapsed `<details>` blocks. Needs NumPy;
matplotlib is optional, for the loss curves.

### Gamified track

`docs/gamified/07-neural-bigram/index.html`, on the shared runtime, with
`packages: ["numpy"]`. The run takes about 11 s in the browser. Set
`timeLimitMs` to 30000. The starter runs on the first try and has five planted
bugs, each breaking its own check first. Verify this. None may crash the
run. Suggestions:

| Bug | Check it breaks first |
|---|---|
| `pair_counts` counts `(b, a)` instead of `(a, b)` | 1. Count (the counted perplexity changes) |
| `start` draws `U` before `E` | 2. Start |
| `gradients` forgets to divide by `N` | 3. Gradient check |
| The step updates `E` but not `U` | 4. Train |
| `neighbours` uses the dot product, not cosine | 5. Neighbours |

Checks:
1. The pair counts and the counted test perplexity.
2. `E[0, :3]` and the loss at the start.
3. The two gradient checks, relative difference below 1e-4.
4. The training loss (4.4403) and test perplexity (77.70) after 100 steps.
5. The neighbours of `Monica` after 100 steps: `Chandler` 0.926, `Ross` 0.924,
   `Joey` 0.888, `Phoebe` 0.874, `Rachel` 0.866. These were measured in
   Pyodide. Confirm them with the reference code stopped at 100 steps.

### "Train it yourself" panel

Unlocks when all checks pass, and locks again when the code changes. Uses
`keepVariables` and `Level.callCode`. It continues from the learner's model
after 100 steps, using the learner's own `gradients`.

- **Train to 1,500:** about 2 minutes, run in chunks of 25 steps so the page
  stays responsive. Show progress and a Stop button.
- **Chart:** test perplexity against steps, with a line at the counted bigram's
  33.49. The curve comes close and flattens out above it. Say why: one token
  of context.
- **Neighbours:** a box for any vocabulary word, default `Monica`. It updates
  after every chunk, so the learner sees the groups form.
- **After a word:** bars of the 5 most likely next tokens after a chosen
  word, default `How`.

## Other pages

- Add a 07 card to both track pages and update the counts on the home page.
  The "coming later" note becomes 08–10.
- Exercise 06 ends pointing to 07; 07 ends pointing to 08: "our words have a
  problem: 1,820 test words were never seen, and `<unk>` hides 10% of the
  text".
- The two versions of 07 link to each other.

## Done when

- The reference solution prints every answer above, and both tracks show the
  same numbers.
- In headless Chrome:
  - the starter fails all five checks;
  - fixing the bugs one at a time turns them green in order;
  - the panel trains to 1,500 steps, ends at 36.40 and stops when asked;
  - an endless loop is stopped;
  - step-through works.
- The other levels still pass.
- No page shows errors, and no local link is broken.
- Neither `data/` nor `_solutions/` appears in `git status`.
