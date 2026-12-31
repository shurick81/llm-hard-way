# Task: Exercise 05, "Words as vectors"

## Goal

Teach how a program can turn words into numbers, so that words used in similar
places end up close together. The order is: **see the idea, build it, explore
your own result.**

| Part | What the student does | Where |
|---|---|---|
| 1. Animals | Clicks through six steps, from a tiny text to a map | `docs/demos/animals/` |
| 2. Bridge | Reads what changes with real text | In both versions of Exercise 05 |
| 3. Exercise | Writes or fixes the code for *Friends* | Both tracks |
| 4. *Friends* in space | Explores the map made by their own code | Gamified: a panel that unlocks. Conventional: a plot |
| 5. Borrow from neighbours | Checks whether vectors get past Exercise 04's ceiling (barely) | `docs/demos/borrow/` |

This exercise comes after Exercise 04, "More context"
(`tasks/04-more-context.md`), and starts from where it ends:

- **The ceiling.** Exercise 04 found that 2 tokens of context work best
  (perplexity 70.8). With 4 tokens of context, 78% of the 5-token test
  sequences were never seen in training, so counting has nothing to say about
  them.
- **The idea.** If the program knew that `two` and `three` are alike, an
  unseen sequence could borrow from similar ones that were seen. That needs a
  way to measure how alike two words are: vectors.

Say both in the introduction of both versions. Still **no training, no
gradient descent**: the vectors come from counts, squeezed with SVD.

**Be honest about the score.** Vectors don't improve prediction by
themselves; see Part 5. They're the material that the later models are built
from. The score only improves again in Exercise 09, where vectors of several
tokens are combined:

| # | Exercise | Link to this one |
|---|---|---|
| 06 | Gradient descent from scratch | How a model learns its numbers. |
| 07 | Neural bigram | Learns the bigram table instead of counting it. |
| 08 | Learned vectors | Trains vectors like these, and compares their map with this exercise's. |
| 09 | Fixed window of vectors | Combines the vectors of the last few tokens. This is where the score should beat 70.8. |

This exercise was first built as number 07, and that version is in the working
tree, uncommitted. **The work now is mostly renumbering it to 05**, plus the
new introduction above and the new Part 5: see "Renumbering what is built"
below. Everything else stays as described.

What students should take away:

1. **A word can be described by its neighbours.**
2. **Raw counts mislead.** `two` looks most like `guys`. Asking how
   strongly two words are associated fixes that.
3. **The vectors can be short.** 2,000 numbers squeezed to 64 keep the meaning.
4. **More numbers separate more kinds of words, up to a point.**
5. **LLMs do the same with longer vectors.** See the size table below.

## Part 1: Animals

`docs/demos/animals/index.html`, from `tasks/prototype-dimensions.html`. It
stands alone, belongs to both tracks, and ends with links to both versions of
the exercise.

- The text has 64 sentences, each written once, such as `the owl flies .`. The
  8 animals differ in three ways. One true pair per animal is left out.
- Six steps: read, tick, try it by hand, let the program find the points, second
  and third number, put it on the map. Step 3 must say that the program never
  gets our points.
- The game in step 4 must reach the same coordinates as SVD.

## Part 2: The bridge

Three things change between the animals and *Friends*. Say so before the code:

- Ticks become **counts**, because pairs occur many times.
- Common tokens get in the way, so counts are **re-weighted** by association
  (PPMI). Don't call this "surprise": *surprisal* means something else, and
  students meet it later as loss and perplexity.
- We look **both ways**: at the word before and the word after.

## Part 3: The exercise

### Data and definitions

Every number depends on these rules. State them in the exercise text.

- **Text:** the pinned *Friends* transcript of Exercises 02 and 03, whole and
  unchanged, with the same credit line.
- **Tokens:** `re.findall(r"\w+|[^\w\s]", text)`, keeping case. 1,280,648
  tokens.
- **Vocabulary:** the 1,000 most frequent tokens, highest count first, ties in
  Python's string order. The last one is `monkey`.
- **Table `M`:** 1,000 rows and 2,000 columns. For every bigram `(a, b)` with
  both tokens in the vocabulary, add 1 to `M[a, 1000 + b]` (`b` comes after
  `a`) and 1 to `M[b, a]` (`a` comes before `b`).
- **PPMI:** `max(0, ln(M / expected))`, and 0 where `M` is 0, where
  `expected = row sum × column sum / total`.
- **Closeness:** cosine similarity. Ties are alphabetical, and the word itself
  is left out.
- **Vectors of size d:** `U[:, :d] * S[:d]`, from the SVD of the PPMI table.
- **Placing words:** take the 64-number vectors of the chosen words, scale each
  to length 1, subtract the average of the chosen words, run SVD again and keep
  the first d numbers.

SVD can flip the sign of a whole column, so no check may depend on raw
coordinates.

### Functions

| Function | Returns |
|---|---|
| `ppmi(M)` | Array of the same shape. |
| `neighbours(X, word, k=5)` | List of `(word, similarity)`, at most `k`. Empty for an unknown word. |
| `vectors(d)` | Array `(1000, d)`. |
| `place(words, d=3)` | Array `(len(words), d)`. |

### Steps and answers

1. **Count.** Table 1000 × 2000 with 126,030 non-zero cells. Last word
   `monkey`, 86 times. `New` comes right before `York` 93 times.
   Neighbours of `two` in `M`: `guys` 0.748, `three` 0.680, `kids` 0.625,
   `four` 0.605, `sure` 0.600.
2. **Re-weight.** `New` → `York` 9.018. `the` → `.` 0, although it is seen 35
   times. Neighbours of `two`: `three` 0.554, `five` 0.520, `four` 0.466, `six`
   0.429, `few` 0.414.
3. **Squeeze.** With 64 numbers, `two`: `three` 0.907, `five` 0.891, `four`
   0.876, `six` 0.823, `ten` 0.801. `coffee`: `money` 0.816, `wine` 0.801,
   `food` 0.785.
4. **Place.** 57 words in 10 groups. Words whose closest word is from their own
   group: 30 with 1 number, 47 with 2, 55 with 3.

Reference: `_solutions/05-word-vectors/solution.py` (local only, already renamed).

### Conventional track

`docs/conventional/05-word-vectors/`: README and `index.html` shell, with the
usual sections. Needs `pip install numpy matplotlib`. Step 4 ends with a 3D
plot that can be turned with the mouse.

### Gamified track

`docs/gamified/05-word-vectors/index.html`, on the shared runtime. The starter
runs on the first try and has five planted bugs. Each breaks its own check
first:

| Bug | Check it breaks |
|---|---|
| The "before" half of `M` is filled the wrong way round | 1. Table |
| `ppmi` has no `max(0, …)` | 2. Association |
| `neighbours` uses a plain dot product | 3. Neighbours |
| `vectors` forgets `* S[:d]` | 4. Squeeze |
| `place` subtracts one overall average instead of one per column | 5. Map |

Runtime changes in `level.js`:

- `packages: ["numpy"]` loads packages. Other levels must not load NumPy.
- `keepVariables: true` with `Level.callCode(expression)` lets the page use the
  variables of the student's last run.
- `onChange` is called whenever the code changes, so the panel can lock again.

`timeLimitMs` is 30000, because SVD takes about 5 s in the browser.

## Part 4: *Friends* in space

From `tasks/prototype-friends-space.html`, but with **no built-in data**: all
coordinates and counts come from the student's own functions.

- Locked until all checks pass, and locked again when the code changes.
- Three sets of words: the chosen groups, the 50 and the 100 most popular
  tokens. Groups can be switched off, and any vocabulary word can be added. An
  unknown word gets a message.
- A slider for 1 to 10 numbers per word, turning by dragging, and a Spin
  button.
- "Why is it there?" lists the neighbours that two close words share.

## Part 5: Borrow from neighbours

`docs/demos/borrow/index.html`, from `tasks/prototype-word-vectors.html`.
Linked at the end of both versions. It answers the question from the
introduction: can vectors get past Exercise 04's ceiling?

Learners now know perplexity and the hidden test text from Exercise 04. So
**recompute the demo's scores with Exercise 04's setup**, so the numbers can
be compared with its table:
- the 90/10 split;
- the full vocabulary;
- add-one unigram;
- mixing with λ = 0.6.

Build the demo's vectors and neighbours from the training part only.

Measured with that setup (a borrowed amount of `k` pseudo-counts from each
word's 20 nearest neighbours, using 64 numbers):

| k | 1 token of context | 2 tokens of context |
|---|---|---|
| 0 (Exercise 04) | 95.3 | 70.8 |
| 10 | 95.1 | 70.6 |
| 100 | 95.3 | 70.1 |
| 1,000 | 100.0 | 70.5 |

- **The gain is about 1% at best**, and even that is optimistic: these `k`
  were compared on the test text. Fix `k` before looking at the test text, or
  choose it on a separate validation part, and say how it was chosen.
- **Say it plainly:** borrowing helps the rare unseen pairs, but it doesn't
  move the overall score. Getting past the ceiling needs vectors of several
  tokens combined by a trained model (Exercise 09).
- Replace the old 80/10/10 scores (33.3 → 32.5) and their note.

## How long are the vectors?

Show this in both versions:

| Model | Numbers per token |
|---|---|
| **Ours, on the map** | 3 |
| **Ours, the vectors** | 64 |
| GPT-2 small (2019) | 768 |
| GPT-3 175B (2020) | 12,288 |
| Qwen3.5 9B (2026) | 4,096 |

The makers of closed models such as ChatGPT, Claude and Gemini don't publish
this number. Two differences to explain: LLMs learn their vectors by training
instead of counting, and a bigger number alone doesn't make a better model.

Sources: the published `config.json` of GPT-2 and Qwen3.5 9B, and the GPT-3 paper. The list is short on purpose.

## Other pages

- Add a 05 card to both track pages and update the counts on the home page.
- Exercise 04 (both versions) points to 05.
- The two versions of 05 link to each other.

## Renumbering what is built

Everything below is uncommitted, so nothing has been published under the old
numbers. Use `mv`, not `git mv`; the folders aren't tracked yet.

Do this **together with, or after, building Exercise 04**, so the site never
jumps from 03 to 05.

- **Folders:** `docs/conventional/07-word-vectors/` →
  `docs/conventional/05-word-vectors/`, and `docs/gamified/07-word-vectors/` →
  `docs/gamified/05-word-vectors/`.
- **Titles and headings:** "Exercise 07" → "Exercise 05", "Level 07" →
  "Level 05" in both pages' `<title>`, `<h1>`, README heading and the starter
  code's first comment.
- **Saved code:** `storageKey` `"llm-hard-way/level-07/python-v1"` →
  `"llm-hard-way/level-05/python-v1"`.
- **Links:** every `07-word-vectors` path in:
  - both track pages;
  - the cross-links between the two versions;
  - Exercise 03's README and Level 03's completion banner, which should
    point to Exercise 04 instead (see below);
  - `docs/demos/animals/` and `docs/demos/borrow/`, including their link
    text.
- **Gap text:** remove "04–06 are coming later … You can go straight on to
  07." from both track pages, and "Exercises 04–06 are coming later, and you
  don't need them for this one." from the README. If the track pages should
  say more is coming, put one line after the 05 card: "06 and later are
  coming: training, and a first neural network."
- **Exercise 03's ending:** it says n-grams are "Exercise 04 … coming later"
  and then "You can already go on to Exercise 07". Make it one step: the next
  exercise is 04, More context, with a link. Level 03's completion banner
  likewise links to Level 04.
- **Home page:** the track cards' counts become 5 exercises and 5 levels,
  once 04 and 05 both exist.
- **Prototypes:** `tasks/prototype-friends-space.html` says "Exercise 07"
  twice; change it to 05.

## Done when

- The reference solution prints every answer above, and both tracks show the
  same numbers.
- In headless Chrome: the starter fails all five checks; fixing the bugs one at
  a time turns them green in order; the panel unlocks, works and locks again
  after an edit; an endless loop is stopped; step-through works.
- Levels 01–04 still pass and don't load NumPy.
- `grep -rnE "07-word|Exercise 07|Level 07|04–06|level-07" docs tasks/*.html` finds
  nothing.
- No page shows errors, and no local link is broken.
- Neither `data/` nor `_solutions/` appears in `git status`.
