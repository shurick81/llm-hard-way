# Task: Exercise 10, "Attention"

## Goal

Add Exercise 10 to both tracks of the site:

- **Conventional:** `docs/conventional/10-attention/`
- **Gamified:** `docs/gamified/10-attention/`

Exercise 09's window always mixes the same 8 places in the same way. Here every
token **chooses** which earlier tokens to look at, up to 64 of them. That is
attention, the idea that LLMs are built on. The learner writes one block of a
transformer. Exercise 11 stacks four of them.

What students should take away:

1. **Every token asks a question.** It has a vector for what it looks for (`q`),
   one for what it offers (`k`) and one for what it hands over (`v`). Where `q`
   and `k` fit, it looks.
2. **You can see where it looks.** In `Joey: Hey, how you`, one head makes
   ` you` look at ` how` with weight 0.890. The model then predicts ` do`.
3. **No looking ahead.** While training, the next token is the answer, so it
   must be hidden.
4. **Position has to be added.** Attention alone doesn't know the order of the
   tokens.
5. **More context keeps helping.** Counting got worse after 2 tokens. This
   model improves all the way to 64:

   | Tokens it can see | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
   |---|---|---|---|---|---|---|---|
   | Bits per character | 2.050 | 1.823 | 1.721 | 1.679 | 1.659 | 1.644 | **1.634** |

**Be honest:** learners don't train this model. We did, with PyTorch, in about
5 minutes. Exercise 09 is where they trained their own.

Needs Exercises 08 and 09.

## Part 1: What is given

`W` (the weights by name), `HEADS = 4`, `CONTEXT = 64`, `vocab`, `encode`,
`decode`, `softmax` and `generate`. They are Exercise 11's own versions, and the
weights use the same names, without the layer number. Learners write `generate`
themselves in 11.

Below, `T` is the number of tokens, and `x` has one row of 128 numbers per
token.

- **Start:** `x = tokens[ids] + positions[:T]`.
- **Heads:** the 128 numbers are split into 4 groups of 32. Each group looks on
  its own.
- **Look:** `softmax(q @ k.T / sqrt(32))`, with every later token set to minus
  infinity before the softmax.
- **Mix:** the weights from Look times `v`, the heads joined again, then the
  table `mix`.
- **Feed forward:** `up` to 512 numbers, negatives to 0, `down` to 128. It is
  Exercise 09's hidden layer, applied to every token by itself, with
  `max(0, …)` instead of `tanh`.
- **Predict:** `x = x + attention(x)`, then `x = x + feed_forward(x)`, then
  `softmax(x @ tokens.T)`.

## Part 2: The exercise

| Function | Returns |
|---|---|
| `vectors(ids)` | `(T, 128)`: token vectors plus position vectors |
| `look(x)` | `(4, T, T)`: how much each token looks at each token |
| `attention(x)` | `(T, 128)` |
| `feed_forward(x)` | `(T, 128)` |
| `forward(ids)` | `(T, 2000)`: probabilities after every token |

`linear(x, name)` and `heads(x)` are small helpers, given in the starter.

### Steps and answers

For `Joey: Hey, how you`, which is `Joey`, `:`, ` Hey`, `,`, ` how`, ` you`:

1. **Start.** The last token's first three numbers: −0.139, 0.005, −0.277.
2. **Look.** What ` you` looks at:

   | Head | `Joey` | `:` | ` Hey` | `,` | ` how` | ` you` |
   |---|---|---|---|---|---|---|
   | 0 | 0.005 | 0.001 | 0.073 | 0.004 | **0.890** | 0.028 |
   | 1 | 0.003 | 0.083 | 0.079 | 0.072 | **0.688** | 0.075 |
   | 2 | 0.053 | 0.145 | **0.462** | 0.113 | 0.161 | 0.066 |
   | 3 | 0.000 | 0.002 | 0.025 | 0.140 | **0.687** | 0.147 |
3. **No looking ahead.** In head 0, `:` looks at `Joey` 0.182 and itself 0.818,
   and at everything after it 0.
4. **Mix.** `attention(x)[-1, :3]` is 0.096, −0.288, 0.329.
5. **Predict.** Next token: ` do` 0.280, ` are` 0.039, ` feel` 0.037. Exercise
   09's model gave ` do` only 0.053.
6. **Score** on the 10,000 test characters of Exercises 09 and 11, in windows
   of 64 tokens that overlap by half: **1.638** bits per character. Counting
   gets 1.787, Exercise 09's model 1.756. On the whole test text it is 1.619,
   1.805 and 1.719.

The context table above is scored differently: every token sees exactly the
number of tokens given, if there are that many. That's why its last value,
1.634, isn't 1.638.

**Also show** that good scores don't mean good stories. With temperature 0,
`Joey:` continues `(To Chandler) Hey!`, `Chandler: Hey!`, `Joey: Hey!` and so
on.

Reference, all local only and already written: `solution.py`, `make_files.py`
and `check.py` in `_solutions/10-attention/`. `check.py` prints every answer.
The model was trained by `_solutions/09-10-train/train.py`:
`attnff 20000 --batch 64`.

**Extra exercises:**

- **E1. Forget the order.** Set `W["positions"]` to 0. The score goes from
  1.638 to 2.086. Why?
- **E2. Switch parts off.** Without `attention` the score is 2.334, and
  without `feed_forward` 3.670. Why isn't that a fair measure of how useful
  each part is? (The parts were trained together. A model trained without
  `feed_forward` reaches 1.830, although with a shorter training run.)
- **E3. Two layers.** Could the output of one block be the input of another?
  What could the second one see that the first couldn't? This leads into
  Exercise 11.

### Conventional track

README and `index.html` shell with the usual sections. Needs only NumPy;
matplotlib is optional, for drawing `look`. Learners download `attention.npz`
and `tokens.json`.

### Gamified track

`docs/gamified/10-attention/index.html`, on the shared runtime, with
`packages: ["numpy"]`, `files` and `keepVariables: true`. The starter has five
planted bugs. `check.py` confirms, natively and in Pyodide, that the starter
fails all five checks and that fixing the bugs in this order turns them green
one at a time:

| Bug | Check it breaks first |
|---|---|
| `vectors` forgets the positions | 1. Start |
| `look` doesn't divide by `sqrt(32)` | 2. Look |
| `look` sets later tokens to 0 instead of minus infinity | 3. No looking ahead |
| `attention` mixes `k` instead of `v` | 4. Mix |
| `forward` skips `feed_forward` | 5. Predict |

**Measured in headless Chrome** (Pyodide v314.0.8, on an M2): the same answers
as natively. Writing 125 tokens takes 1.7 s. A run of all the checks takes a
few seconds at most.

### "Where does it look?" panel

Unlocks when all checks pass, and locks again when the code changes. Everything
comes from the learner's own `look`, `forward` and `generate`.

- **Text box**, default `Joey: Hey, how you`, at most 64 tokens.
- **Click a token** to see where it looks: lines or shading on the earlier
  tokens, stronger for higher weights. A switch chooses head 0 to 3.
- **Next token:** the 5 most likely, as bars. Clicking one adds it to the text.
- **Write 20:** the model continues the text.

Say that the heads weren't told what to look for, and that not every pattern
has a neat explanation.

### Hands-on introduction

`docs/demos/attention/`: six steps without code, for readers who are new to
machine learning. Both tracks link to it at the top. Only the warm-up and the
query and key example (step 3) are made up, the rest is measured on our model.

It opens with a warm-up without language: guess what goes into the suitcase
next. The last item (batteries) asks a question (query), the items before it
wear tags (keys), and the camera hands over the most (value). Learners can
change the first and the last item, and move an item to see that distance alone
doesn't matter.

`generate` is in the locked output code, not in the given code: functions there
can't see the learner's `forward`.

## Files

`attention.npz`: 14 arrays, 461,952 weights, float16, 0.93 MB, sha256
`b835fe784bff09deb8ff6ce4efb65f1de43a40d37714deded85a0cd76b6114a1`.

It goes in `docs/assets/tiny-gpt/`, which is already kept out of git. **The
licence question of Exercise 11 applies here too**: don't commit the weights
until the owner decides.

## Other pages

- Add a 10 card to both track pages and update the counts on the home page.
  Remove the "coming" note: with 10, the course is complete from 01 to 11.
- Exercise 09 ends pointing to 10; 10 ends pointing to 11.
- **Exercise 11:** remove any note that it is a big step from 05. It can now say
  what is new: `layer_norm`, four layers instead of one, and writing
  `generate`. Its task file still says that learned vectors are 08 and that
  BPE is taught nowhere: they are 07 and 08 now.
- The two versions of 10 link to each other.

## Done when

- `check.py` prints every answer above, and both tracks show the same numbers.
- In headless Chrome: the starter fails all five checks; fixing the bugs in
  order turns them green one at a time; the panel unlocks, shows where tokens
  look, writes and locks again; an endless loop is stopped; step-through works.
- The other levels still pass, and don't download the new file.
- No page shows errors, and no local link is broken.
- No weights are committed, and neither `data/` nor `_solutions/` appears in
  `git status`.
