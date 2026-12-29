# Task: Exercise 09, "A window of vectors"

## Goal

Add Exercise 09 to both tracks of the site:

- **Conventional:** `docs/conventional/09-window-of-vectors/`
- **Gamified:** `docs/gamified/09-window-of-vectors/`

Two lines of the course meet here. Exercise 04 showed that more context helps,
until counting runs out of data after 2 tokens. Exercises 05 and 07 gave tokens
vectors, but with one token of context they predict no better than counting.
This exercise puts them together: the model reads the vectors of the last **8
tokens**. This is the first model in the course that beats Exercise 04's best counting
model.

What students should take away:

1. **Vectors make long context usable.** Almost every run of 8 tokens is new,
   so it can't be looked up. Its vectors can still be combined.
2. **A hidden layer mixes the inputs.** Multiply by a table, then bend with
   `tanh`. Without the bend, two tables in a row are no better than one.
3. **Backpropagation is Exercise 07's gradient, walked back through more
   steps.** The gradient check still proves it right.
4. **The score improves**, in bits per character on the whole test text (lower
   is better):

   | Model | Score |
   |---|---|
   | Counting, 2 tokens of context (04) | 1.805 |
   | **Window of 8 tokens (09)** | **1.719** |
   | Attention, 64 tokens (10) | 1.619 |
   | Tiny GPT (11) | 1.549 |

5. **Training takes time.** A minute in the browser gets the learner's own
   model from 3.74 to about 2.3. Beating counting took us about 5 minutes with
   PyTorch and a bigger model.

**Be honest:** learners train a small model themselves, then load a bigger one
that we trained. Say clearly which is which.

Needs Exercises 04, 07 and 08.

## Part 1: Data and definitions

State these in the exercise text.

- **Tokens:** the 2,000 BPE tokens of Exercise 08, with the given `encode` and
  `decode`.
- **Bits per character:** the sum of `−log2 P` over the tokens, divided by the
  number of characters. Explain why it replaces perplexity: tokens now have
  different lengths, so perplexities per token can't be compared.
- **Text for the learner's training:** `text[3198335:4198335]`, the last
  million characters of the training text, 318,759 tokens.
- **Text for the score:** `text[4419277:4429277]`, the first 10,000 test
  characters, the same as in Exercise 11. The first token isn't scored.
  Counting gets **1.787** on it, including whitespace and the spelling of
  unknown words.
- **Window:** the 8 tokens before the one to predict. Before the start of the
  text there are line breaks.
- **Model:**

  ```text
  x      = the 8 vectors side by side
  h      = tanh(x @ hidden + hidden.add)
  out    = h @ out + out.add
  P(next) = softmax(out @ tokens.T)
  ```

  The last line uses the same token vectors as the input, as Exercise 11 does:
  the next token is the one whose vector fits best.

| Table | Our model, `W` | Learner's model, `fresh()` |
|---|---|---|
| `tokens` | 2000 × 128 | 2000 × 32 |
| `hidden`, `hidden.add` | 1024 × 512, 512 | 256 × 128, 128 |
| `out`, `out.add` | 512 × 128, 128 | 128 × 32, 32 |
| Weights in all | 846,464 | 101,024 |

Given code (`_solutions/09-window/given.py`): `W`, `WINDOW = 8`, `vocab`,
`token_id`, `encode`, `decode`, `softmax` and `fresh(seed=0)`.

## Part 2: The exercise

### Functions

| Function | Returns |
|---|---|
| `windows(ids)` | `(len(ids), 8)`: the 8 tokens before each token |
| `hidden(W, X)` | One row of hidden numbers per window |
| `forward(W, X)` | One row of 2,000 probabilities per window |
| `loss(W, X, Y)` | Average `−ln P` of the real next tokens `Y` |
| `gradients(W, X, Y)` | A dictionary with the same names and shapes as `W` |
| `train(W, ids, steps, lr=0.5, batch=128, seed=0)` | List of losses, one per step. Changes `W`. |

New compared with Exercise 07: each step uses 128 random places in the text
instead of all of it. Explain why: one pass over everything would take far too
long, and a rough direction is good enough.

`tokens` is used twice, at the input and at the output, so its gradient has two
parts that add up.

### Steps and answers

1. **Windows** for `Joey: Hey, how you` plus one more token. The first window
   is 8 line breaks. The last is two line breaks, then `Joey`, `:`, ` Hey`,
   `,`, ` how`, ` you`.
2. **Hidden layer** of our model for that last window: the first three numbers
   are 0.087, −0.446, −0.008.
3. **Predict** the token after it: ` did` 0.088, ` got` 0.061, ` do` 0.053.
4. **Check the gradients** on the learner's untrained model, with 4 windows
   that start at tokens 0, 10, 20 and 30 of the training text and `ε = 1e-5`:

   | Number | Formula | Measured |
   |---|---|---|
   | `out[0, 0]` | 2.34881e-03 | 2.34881e-03 |
   | `hidden[0, 0]` | 1.57038e-03 | 1.57038e-03 |
   | `tokens[95, 0]` | 2.14382e-03 | 2.14382e-03 |
5. **Train** the learner's model for 30 steps: the loss goes from 7.5966 to
   7.0434. An even guess would be ln 2,000 = 7.6009.
6. **Score** on the 10,000 test characters:

   | Model | Bits per character |
   |---|---|
   | Untrained | 3.744 |
   | Learner's, 500 / 1,000 / 1,500 steps | about 2.58 / 2.39 / 2.31 |
   | Counting | 1.787 |
   | **Our model** | **1.756** |

   The learner's scores depend on how training is split into runs, so don't
   check them exactly.

The margin on these 10,000 characters is small, and Exercise 04's counting can
be improved by about 0.013 with better smoothing. The gap on the whole test
text (1.719 against 1.805) is the firmer result. Show both.

**Also show** the closest vectors in our model: `Monica` → `Chandler`,
`Phoebe`, `Rachel`, `Ross`, `Joey`. ` two` → ` three`, ` four`, ` five`, ` six`.

Reference, all local only and already written: `solution.py`, `given.py`,
`make_files.py` and `check.py` in `_solutions/09-window/`. `check.py` prints
every answer. Our model was trained by `_solutions/09-10-train/train.py`:
`window 60000 --batch 512 --d 128 --hidden 512 --drop 0.1`.

**Extra exercises:**

- **E1. Remove `tanh`** from the learner's model and its gradient. How much
  worse does it train?
- **E2. A shorter window.** Train with 2 and 4 tokens instead of 8. When does
  more context stop helping within a minute of training?
- **E3. Step size.** Try learning rates 1 and 2. In our test, 1 learned faster
  at first, and 2 blew up.

### Conventional track

README and `index.html` shell with the usual sections. Needs only NumPy.
Learners download `window.npz` and `tokens.json`.

### Gamified track

`docs/gamified/09-window-of-vectors/index.html`, on the shared runtime, with
`packages: ["numpy"]`, `files` and `keepVariables: true`. Set `timeLimitMs` to
30000. The starter has five planted bugs. `check.py` confirms, natively and in
Pyodide, that the starter fails all five checks and that fixing the bugs in
this order turns them green one at a time:

| Bug | Check it breaks first |
|---|---|
| `windows` includes the token to predict | 1. Windows |
| `hidden` has no `tanh` | 2. Hidden layer |
| `forward` forgets `out.add` | 3. Predict |
| `gradients` leaves out the part of `tokens` used at the input | 4. Gradients |
| `train` adds the gradient instead of subtracting it | 5. Train |

**Measured in headless Chrome** (Pyodide v314.0.8, on an M2): the same answers
as natively. One training step takes 40 ms, scoring our model takes 2.5 s, and
writing one token takes about 1 ms.

### "Train, then compare" panel

Unlocks when all checks pass, and locks again when the code changes.

- **Train yours:** 1,500 steps with the learner's own `train`, about a minute,
  in chunks of 25 with progress and Stop. A chart shows the score falling, with
  lines for counting and for our model. Pass a different `seed` for every
  chunk, or each chunk repeats the same places in the text.
- **Write:** the same start continued by both models, side by side: the
  learner's and ours.

### Hands-on introduction

`docs/demos/window/`: seven steps without code, for readers who are new to
machine learning. Guess the next token, look it up, swap a word, mix, bend, learn,
compare with a large model. Both tracks link to it at the top. The coverage
numbers (step 2) and predictions (step 3) are measured on our model, the rest are
small made-up examples.

## Files

`window.npz`: 5 arrays, 846,464 weights, float16, 1.69 MB, sha256
`cbbe8d849d0bc14b0959952474692c948fc10c73f636b59941071668f938354f`.

It goes in `docs/assets/tiny-gpt/`, which is already kept out of git. **The
licence question of Exercise 11 applies here too**: these weights were trained
on the transcripts, so don't commit them until the owner decides.

## Other pages

- Add a 09 card to both track pages and update the counts on the home page.
- Exercise 08 ends pointing to 09. Exercise 09 ends pointing to 10: "the
  window always looks at the same 8 places. What if the model could choose
  where to look?"
- The two versions of 09 link to each other.

## Done when

- `check.py` prints every answer above, and both tracks show the same numbers.
- In headless Chrome: the starter fails all five checks; fixing the bugs in
  order turns them green one at a time; the panel unlocks, trains, stops,
  writes and locks again; an endless loop is stopped; step-through works.
- The other levels still pass, and don't download the new file.
- No page shows errors, and no local link is broken.
- No weights are committed, and neither `data/` nor `_solutions/` appears in
  `git status`.
