# Task: Exercise 06, "Learning by small steps"

## Goal

Add Exercise 06 to both tracks of the site:

- **Conventional:** `docs/conventional/06-gradient-descent/`
- **Gamified:** `docs/gamified/06-gradient-descent/`

Until now every number in our models was **counted**. LLMs don't count: they
start with random numbers and improve them in many small steps, each time
moving every number a little in the direction that lowers the loss. This is
**gradient descent**. Exercise 11 shows a model trained this way, and
Exercises 07–10 need it.

The exercise teaches it on a question learners already know the answer to:
**what comes after `How`?** Exercise 03 counted it: `do` 0.112, `about` 0.081,
and so on. Here a program *learns* those probabilities without being told
them, step by step, and arrives at the same numbers. Because the answer is
known, learners can see that the method works before trusting it on problems
where nothing can be counted.

What students should take away:

1. **Loss.** One number that says how wrong the model is. Here it is the
   average `−ln P` of the real next tokens, the same quantity whose `exp` is
   Exercise 04's perplexity.
2. **Gradient.** For each number in the model, which way to move it, and how
   strongly. Here it is simply **predicted − real**.
3. **Step size (learning rate).** Too small is slow, too big jumps around or
   breaks.
4. **Check the gradient.** Nudge a number, measure how the loss changes, and
   compare with the formula. Every later exercise relies on this check.
5. **Learning finds what counting found**: 0.1117 against 0.112 after 1,000
   steps. A model trained this way doesn't know more than the data. It can
   learn things counting can't store (Exercises 07–11).

Needs Exercises 02 and 03. The idea of perplexity comes from 04. It doesn't
use 05.

## Part 1: Data and definitions

Every number depends on these rules. State them in the exercise text.

- **Text and tokens:** the pinned *Friends* transcript, whole, with the token
  rule `re.findall(r"\w+|[^\w\s]", text)`. Like Exercise 03, there is no
  train/test split here: the exercise is about learning, not about predicting
  new text.
- **Vocabulary:** `vocab = sorted(set(tokens))`, 23,256 tokens. `idx` maps a
  token to its position.
- **Targets:** `f` is a vector of length 23,256. `f[idx[w]]` is the share of
  the tokens after `How` that are `w`. There are 840 tokens after `How`, of 74
  different kinds, and `do` is 94 of them, so `F = 94 / 840 = 0.1119`.

### Part A: one number

The model is one number `z`. Its guess for "the next token is `do`" is
`p = sigmoid(z) = 1 / (1 + e^(−z))`, which is always between 0 and 1.

- **Loss:** `−(F · ln p + (1 − F) · ln(1 − p))`, the average over the 840
  tokens after `How` of `−ln` the probability the model gave to what really
  came: "do" or "not do".
- **Gradient:** `p − F`, predicted minus real.
- **Step:** `z = z − lr · (p − F)`, starting from `z = 0`, so `p = 0.5`.
- **Learned:** the first step after which `|p − F| < 0.001`.

### Part B: all next tokens

The model is 23,256 numbers `z`, one per token. Its guesses are
`p = softmax(z)`. Compute softmax as `e = exp(z − max(z))`, then `p = e / sum(e)`,
so large numbers don't overflow.

- **Loss:** `−Σ f[w] · ln p[w]`, summed over the 74 tokens with `f[w] > 0`.
  It is Exercise 04's `ln(perplexity)` for this one context.
- **Gradient:** `p − f`, one number per token.
- **Step:** `z = z − lr · (p − f)`, starting from all zeros: every token gets
  1/23,256.
- **Training:** each run with a learning rate starts again from zeros.
- **Gradient check:** `(loss(z + ε·e_i) − loss(z − ε·e_i)) / (2ε)`, with
  `ε = 1e-5`, where `e_i` is 1 at position `i` and 0 elsewhere.

### Functions

| Function | Returns |
|---|---|
| `sigmoid(z)`, `loss1(z)`, `grad1(z)` | Part A, as defined. Python floats. |
| `steps_to_learn(lr, limit=10000)` | The step at which `|p − F| < 0.001`, or `None`. |
| `softmax(z)`, `loss(z)`, `grad(z)` | Part B, as defined. |
| `numeric_grad(z, i, eps=1e-5)` | The gradient check for position `i`. |
| `train(lr, steps)` | `(z, losses)`: the final numbers and the loss after every step. |

## Part 2: The exercise

### Steps and answers

1. **Targets.** 840 tokens after `How`, 74 different. `do`: 94, share 0.1119.
2. **One number.** Starting from `p = 0.5`, the steps until `p` is within
   0.001 of 0.1119:

   | Learning rate | Steps |
   |---|---|
   | 0.1 | 471 |
   | 1 | 45 |
   | 10 | 5 |
   | 30 | never (in 10,000) |

   With 10, the first step jumps past the answer to 0.020, then climbs back:
   0.049, 0.088, 0.109. With 30 it keeps jumping over the answer. The lowest
   possible loss is 0.3505, reached at `p = F`.
3. **Check the gradient.** At `z` all zeros except `z[do] = 1`, the formula
   and the measured gradient agree:

   | Token | `grad` | `numeric_grad` |
   |---|---|---|
   | `do` | −0.111788 | −0.111788 |
   | `about` | −0.080909 | −0.080909 |
   | `Pivot` | 0.000043 | 0.000043 |

   `Pivot` never follows `How`, so its gradient is positive: lower it.
4. **All next tokens.** Loss after 10, 100 and 1,000 steps, and what was
   learned:

   | Learning rate | 10 | 100 | 1,000 | `p(do)` | `p(about)` | All never-seen tokens together |
   |---|---|---|---|---|---|---|
   | 1 | 9.5149 | 5.5478 | 3.6690 | 0.1114 | 0.0804 | 0.1180 |
   | 10 | 5.5231 | 3.6687 | 3.3035 | 0.1117 | 0.0808 | 0.0127 |

   Exercise 03 counted 0.112 and 0.081.
5. **Where it ends.** The loss starts at 10.0543 = ln 23,256: every token is
   equally likely. It can never go below **3.2901**, the loss of the counted
   shares themselves. `e^3.2901 = 26.85`: after `How`, the model is about as
   unsure as choosing among 27 tokens. That is Exercise 04's perplexity for
   this one context. The last bit takes longest, because the 23,182 tokens
   that never follow `How` can only reach 0 by pushing their numbers ever
   lower.

Also show, without making it a check, what a step that's far too big does:
with learning rate 1,000, the loss is infinite after 20 steps. A token
that does follow `How` was pushed to probability 0.

Reference: `_solutions/06-gradient-descent/solution.py` (local only, already
written). It prints every answer above:
`python3 _solutions/06-gradient-descent/solution.py data/friends.txt`.

**Extra exercises:**

- **E1. Another word.** Learn the next tokens after `Joey` or `Central`.
  Which needs more steps, and why? Compare the number of different next
  tokens.
- **E2. Derive the gradient.** Show that the derivative of `loss1` is
  `p − F`. Use `sigmoid'(z) = p(1 − p)`.
- **E3. A bad gradient.** Make `grad` return `2 * (p − f)`. Does training still
  work? What does the gradient check say? Why is a wrong gradient that still
  "works" dangerous?
- **E4. Smoothing by stopping early.** After 100 steps with learning rate 1,
  the never-seen tokens still share some probability. Compare it with the
  smoothing of Exercise 04: is stopping early a kind of smoothing?

### Conventional track

`docs/conventional/06-gradient-descent/`: README and `index.html` shell, with
the usual sections and the answers in collapsed `<details>` blocks. Needs
NumPy; matplotlib is optional, for plotting the loss curves of step 4.

### Gamified track

`docs/gamified/06-gradient-descent/index.html`, on the shared runtime, with
`packages: ["numpy"]` like Level 05. The run takes well under a second. The
starter runs on the first try and has five planted bugs, each breaking its own
check first. Verify this with the reference figures. None may crash the run.
Suggestions:

| Bug | Check it breaks first |
|---|---|
| `targets` counts the tokens **before** `How` | 1. Targets |
| The step adds the gradient instead of subtracting it | 2. One number |
| `numeric_grad` divides by `ε` instead of `2ε` | 3. Gradient check |
| `train` starts from the previous run's numbers, not from zeros | 4. All next tokens |
| Perplexity is computed as `2 ** loss` instead of `e ** loss` | 5. Where it ends |

Checks compare probabilities and losses to 4 decimal places. They don't check
learning rate 30 or 1,000: those runs jump around, and tiny differences in
floating point could change where they land.

### "Training playground" panel

Unlocks when all checks pass, and locks again when the code changes. Uses
`keepVariables` and `Level.callCode`. All numbers come from the learner's own
functions.

- **Bars:** the 10 most likely next tokens. Each bar shows the model's `p`,
  with a thin mark at the counted share it should reach.
- **Loss curve:** the loss after every step, with a line at the lowest
  possible loss.
- **Controls:**
  - a learning rate slider, on a log scale from 0.1 to 1,000;
  - Step, Play and Reset;
  - a box for the context word (default `How`). Any token that has a next
    token works.
- **Very large steps:** at learning rates where the loss becomes infinite,
  show "the loss blew up", not an error.

## Other pages

- Add a 06 card to both track pages and update the counts on the home page.
  The "coming later" note becomes 07–10.
- Exercise 05 ends pointing to 06. Exercise 06 ends pointing to 07, "Neural
  bigram": "the same, for every word at once".
- The two versions of 06 link to each other.

## Done when

- The reference solution prints every answer above, and both tracks show the
  same numbers.
- In headless Chrome:
  - the starter fails all five checks;
  - fixing the bugs one at a time turns them green in order;
  - the panel unlocks, trains visibly, blows up gracefully at 1,000, and locks
    again after an edit;
  - an endless loop is stopped;
  - step-through works.
- The other levels still pass.
- No page shows errors, and no local link is broken.
- Neither `data/` nor `_solutions/` appears in `git status`.

## Decided

- **BPE** is Exercise 08 (`tasks/08-bpe.md`). This exercise keeps whole
  words, like 02–05.
- **"Neural bigram" and "learned vectors" are one exercise, 07**
  (`tasks/07-neural-bigram.md`).
