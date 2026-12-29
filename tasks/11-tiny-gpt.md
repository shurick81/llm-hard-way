# Task: Exercise 11, "Tiny GPT"

## Goal

Learners write a transformer in NumPy, load weights we trained, and watch their
own code write *Friends*-like scenes. The evaluation behind this is
[11-evaluation-report.md](11-evaluation-report.md).

| Part | What the student does | Where |
|---|---|---|
| 1. Training replay | Moves a slider through a recorded training run | `docs/demos/training/` |
| 2. Bridge | Reads how text becomes tokens, and what is given | Both versions |
| 3. Exercise | Writes or fixes the model | Both tracks |
| 4. Your scene | Writes a start and lets the model continue | Gamified: a panel that unlocks. Conventional: a function call |

What students should take away:

1. **A GPT is a short program.** The code is about 40 lines. What it knows is
   in the weights.
2. **Attention lets a token use the tokens before it**, and decides how much
   each one matters.
3. **Training only changes the numbers.** The code at step 0 and step 5,000 is
   the same.
4. **It gets past Exercise 04's ceiling:** 1.569 bits per character, against
   1.787 for counting, on the same text.

**Be honest:** learners don't train this model. We did, in 5.5 minutes with
PyTorch. Say so, and call the replay a recording.

## Status (29 December 2026)

Built and tested locally on port 8000; nothing is committed. The weights, tokens
and recording are in `docs/assets/tiny-gpt/`, which is listed in
`.git/info/exclude`. **Without that folder the published pages can't work**, so
it has to be added when the licence question is settled. Both track
pages link to 11, with a note that 06–10 are still coming.

## Before this can be published

- **Licence (owner's decision).** The weights and the recorded text come from
  a model trained on copyrighted fan transcripts. Until this is decided, keep
  the weights and `replay.json` out of `docs/` and out of git. If the answer is
  no, train the same model on Tiny Shakespeare. The code stays the same, but
  every answer below changes.
- **Exercises 06–10.** Done. Learned vectors are 07, BPE tokens 08 and attention
  10. New in this one: `layer_norm`, four layers instead of one, and writing
  `generate`.

## Files

Made by `_solutions/11-tiny-gpt/make_files.py` (local only):

| File | Size | Contents |
|---|---|---|
| `tiny-gpt.npz` | 2.13 MB | 68 arrays, 1,057,536 weights, float16 |
| `tokens.json` | 28 KB | The characters and the BPE merges, 2,000 tokens |
| `replay.json` | 4 KB | 10 moments of the training run |

sha256 of `tiny-gpt.npz`:
`78471294f26066e8c6afd46041be776ab33ee9429abeafec433c7cafce23d308`

The weights are the last moment of the recording, so the replay ends with
exactly the model that learners run. This is a new run with the settings the
report recommends (1.549 bits per character on the whole test text), so its
hash differs from the report's.

## Part 1: Training replay

`docs/demos/training/index.html`, on its own page, for both tracks. A slider
goes through the recorded moments. For each it shows the step, the training
time, the score and what the model wrote. A chart shows the score falling, with
a line for the counting model.

| Step | Time | Bits per character | What it writes (start) |
|---|---|---|---|
| 0 | 0 s | 3.727 | `office d ready canbably weddingaceelling` |
| 50 | 3 s | 2.817 | `,am can but' any never to was said` |
| 100 | 6 s | 2.297 | `Aaaming, no, if I was said to get to see` |
| 200 | 12 s | 2.069 | `A, yeah, but no, if I was a brok! (Pause)` |
| 800 | 51 s | 1.756 | `Adam? Joey: Oh, so how could you scared me?` |
| 5,000 | 327 s | 1.596 | `Awwww! (Ross and Rachel split.)` |

- Steps 400, 1,500, 2,500 and 3,500 are in the file too.
- These scores are on the **validation** text, so they can't be compared
  with the counting score on the test text. Compute the counting model's score
  on the same validation text for the line in the chart, training it only on
  the text before that. It is 1.91, so the GPT passes it between
  steps 200 and 400.
- Say on the page: "This is a recording. The model was trained once, on a
  laptop."
- Even at step 0 the text looks partly like words, because the tokens
  themselves are pieces of words. Point this out.

## Part 2: What is given

Shown as locked code (`_solutions/11-tiny-gpt/given.py`): `W` (the weights by
name), `LAYERS = 4`, `HEADS = 4`, `CONTEXT = 64`, `vocab`, `encode(text)`,
`decode(ids)` and `softmax(x)`.

Explain before the code:

- Tokens are now pieces of text, with their spaces. `Joey: Hey, how you`
  becomes `Joey`, `:`, ` Hey`, `,`, ` how`, ` you`.
- Each token is 128 numbers. Exercise 05 used 64, and counted them.
- The output uses the same vectors as the input: the next token is the one
  whose vector fits best.

## Part 3: The exercise

| Function | Returns |
|---|---|
| `layer_norm(x, name)` | Same shape. Every token's numbers get mean 0 and spread 1, then the learned scale and shift. |
| `look(x, i)` | `(4, T, T)`: how much each token looks at each token, in layer `i`. |
| `attention(x, i)` | `(T, 128)` |
| `feed_forward(x, i)` | `(T, 128)` |
| `forward(ids)` | `(T, 2000)`: probabilities of the next token after every token |
| `generate(start, n, temperature=0.8, seed=1)` | The start plus `n` new tokens, as text |

`linear(x, name)` and `heads(x)` are small helpers, given in the starter.

### Answers

For `Joey: Hey, how you`, where `n` is the input after `layer_norm(x, "0.norm1")`:

1. **Normalise.** The numbers of the first token in `n` add up to −0.67.
2. **Look.** In layer 0, head 0, the last token ` you` looks at the six tokens
   with 0.140, 0.028, 0.514, 0.043, 0.208 and 0.066. The first token can only
   look at itself: 1.000.
3. **Feed forward.** `feed_forward(n, 0)[0, :3]` is 0.341, 0.559, 0.357.
4. **Predict.** Next token: ` do` 0.280, ` doing` 0.236, ` guys` 0.140.
5. **Write.** With temperature 0, `Joey:` continues
   `(entering) Hey!`, `Chandler: Hey!`, `Joey: Hey!` and so on: the most likely
   text is dull and repeats itself. Temperature 0.05 gives the same 25 tokens.
6. **Score.** On the first 10,000 test characters (`text[4419277:4429277]`),
   scored in windows of 64 tokens that overlap by half: **1.569** bits per
   character. Counting gets **1.787** on the same characters, including the
   cost of whitespace and of spelling unknown words.

Reference: `_solutions/11-tiny-gpt/solution.py`. `check.py` prints every answer,
and `count_score.py` the counting score.

### Gamified track

The starter runs on the first try and has five planted bugs:

| Bug | Check it breaks first |
|---|---|
| `layer_norm` averages down the columns (`axis=0`) | 1. Normalise |
| `look` hides the earlier tokens instead of the later ones | 2. Look |
| `feed_forward` has no `max(0, …)` | 3. Feed forward |
| `forward` replaces `x` with the attention's result instead of adding it | 4. Predict |
| `generate` uses `p ** temperature` instead of `p ** (1 / temperature)` | 5. Write |

`check.py` confirms this in native Python: the starter fails all five checks,
and fixing the bugs in this order turns them green one at a time. Check 5
compares temperature 0.05 with temperature 0.

One change to `level.js`: a `files` option, a map of names to URLs. The page
downloads them as bytes and writes them to Python's file system before the
given code runs, so `np.load("tiny-gpt.npz")` works. Levels without `files` must
behave as before. `packages: ["numpy"]` and `keepVariables: true` already
exist.

### Conventional track

`docs/conventional/11-tiny-gpt/`: README and `index.html` shell with the usual
sections. Needs only `pip install numpy`. Learners download the two files and
write everything except the given code.

Extra exercises:

- **E1. Remember keys and values**, so each new token costs less. In our
  prototype this was about 25 times faster in the browser.
- **E2. Draw `look`** for a line of dialogue. What does each head look at?
- **E3. Take a layer out.** How much worse does the score get?

## Part 4: Your scene

Unlocks when all checks pass, and locks again when the code changes. The learner
types a start, chooses a temperature and sees the text appear token by token,
written by **their own** `forward`. 200 tokens take about 11 s on an M2, so show
progress and a Stop button.

## Done when

- `check.py` prints every answer above, and both tracks show the same numbers.
- In headless Chrome: the starter fails all five checks; fixing the bugs in
  order turns them green one at a time; the panel unlocks, works, stops and
  locks again; an endless loop is stopped.
- Running all checks takes less than 15 s in the browser. Measured: 7–8 s on an
  M2, and 10 s from opening the page to the first result.
- Step-through works. Tested: it opens, steps, and runs to the end.
- Levels 01–05 still pass, and don't download the new files.
- No weights are committed before the licence decision, and neither `data/` nor
  `_solutions/` appears in `git status`.

## Not in scope

- Training the model in the browser. That belongs in Exercise 09, with a much
  smaller model.
- Exercises 06–10.
