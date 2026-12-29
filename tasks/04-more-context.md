# Task: Exercise 04, "More context"

## Goal

Add Exercise 04 to both tracks of the site:

- **Conventional:** `docs/conventional/04-more-context/`
- **Gamified:** `docs/gamified/04-more-context/`

Until now the model has looked at **one** token to guess the next. In
Exercise 03 that made greedy text loop on `I ' s ,`, because after `'` the
model had forgotten everything before it. In this exercise the model looks at
the last 1, 2, 3 or 4 tokens, and for the first time we **measure** how good
a model is, on text it has never seen.

What students should take away:

1. **Test on unseen text.** Keep the last 10% of the transcript hidden while
   counting, then score the model on it.
2. **Perplexity** is the score: roughly, how many tokens the model is torn
   between at each step. Lower is better.
3. **One zero ruins everything.** A pair never seen in training gets
   probability 0, and the score becomes infinite. The fix: mix in the
   shorter context's guess.
4. **More context helps, then hurts.** Two tokens of context beat one by a lot
   (perplexity 95.3 → 70.8). After that, most longer sequences were never
   seen, and the score gets worse again. Counting runs out of data.
5. **This is the ceiling that LLMs get past.** They use thousands of tokens of
   context. They can because they don't look up exact sequences: they combine
   token vectors, so a sequence never seen can still resemble ones that were.
   Exercise 05 introduces the vectors, and Exercises 09–11 combine them.

Needs only Exercises 02 and 03.

## Part 1: Data and definitions

Every number depends on these rules. State them in the exercise text.

- **Text:** the pinned *Friends* transcript of Exercises 02 and 03, whole and
  unchanged, with the same credit line.
- **Tokens:** `re.findall(r"\w+|[^\w\s]", text)`, keeping case. 1,280,648
  tokens.
- **Split:** `cut = int(len(tokens) * 0.9)`.
  - `train = tokens[:cut]`: 1,152,583 tokens, used for all counting.
  - The **test** tokens are those at positions `cut` to the end: 128,065
    tokens, the last episodes. They begin `an inhospitable environment !`.
- **n-gram counts:** for n = 1 to 5, count every run of n neighbouring tokens
  **inside `train`**.
- **Context count:** `c(h)` is the number of training n-grams that start with
  the context `h`, the sum of `c(h, w)` over all `w`.
- **History of a test token:** the tokens just before it in the whole text.
  For the first few test tokens it reaches back into `train`; that's allowed.
- **Coverage of order n:** the share of test tokens whose n-gram, the token
  together with the n−1 tokens before it, occurs in the training counts.
- **Probability, unigram:** `P1(w) = (c(w) + 1) / (len(train) + V + 1)`, with
  `V` = 21,978 distinct training tokens. The `+ 1` gives tokens never seen in
  training a small chance. There are 1,820 of those among the test tokens.
- **Probability, order n ≥ 2,** with `λ = 0.6`:

  ```text
  P_n(w | h) = λ · c(h, w) / c(h) + (1 − λ) · P_(n−1)(w | shorter h)   if c(h) > 0
  P_n(w | h) = P_(n−1)(w | shorter h)                                   if c(h) = 0
  ```

  The shorter history drops the oldest token. In plain words: trust the long
  context 60%, the shorter one with the rest, and fall back fully when the long
  context was never seen.
- **Perplexity:** `exp(−(1/128,065) · Σ ln P(test token | its history))`, over
  all test tokens, natural log.
- **Greedy:** from raw counts of order n, no mixing. Take the most frequent
  next token after the last n−1 tokens; ties are alphabetical (as in Exercise
  03). Stop if the context has no next token.

## Part 2: The exercise

### Functions

| Function | Returns |
|---|---|
| `count_ngrams(tokens, n)` | `Counter` of n-token tuples. |
| `coverage(n)` | Share of test tokens, a `float` from 0 to 1. |
| `prob(history, word, n, lam=0.6)` | `P_n(word | history)`, as defined. |
| `perplexity(n, lam=0.6)` | Perplexity of order n on the test tokens. |
| `greedy(start, n, k=25)` | List of tokens: `start` (at least n−1 tokens), then up to `k` more. |

### Steps and answers

1. **Split.** Train 1,152,583 tokens, test 128,065. 1,820 test tokens never
   occur in training.
2. **Count and check coverage.**

   | n | Distinct n-grams in training | Test n-grams seen in training |
   |---|---|---|
   | 1 | 21,978 | |
   | 2 | 183,406 | 87.4% |
   | 3 | 495,972 | 63.5% |
   | 4 | 764,203 | 39.9% |
   | 5 | 943,072 | 21.9% |

   For 5 tokens, four out of five test sequences were never seen.
3. **Score one token of context.** Without mixing, 16,140 test tokens get
   probability 0, so the perplexity is infinite. Ask students to explain why.
   Unigram perplexity with the `+ 1` rule: 366.9.
4. **Mix and compare.** With λ = 0.6:

   | Context | n | Perplexity |
   |---|---|---|
   | none | 1 | 366.9 |
   | 1 token | 2 | 95.3 |
   | 2 tokens | 3 | **70.8** |
   | 3 tokens | 4 | 74.3 |
   | 4 tokens | 5 | 82.2 |
5. **Generate.** Greedy, 25 tokens:
   - n = 2 from `Joey`: `Joey : ( He ' s , I ' s , I ' s , …`, the loop of
     Exercise 03.
   - n = 3 from `Joey :`: `Joey : ( entering ) Hey ! Rachel : Oh , I ' m
     sorry , I ' m sorry , I ' m sorry , I`. Better sentences, but still a
     loop, only a longer one.
   - n = 4 from `Joey : Hey`: `Joey : Hey ! Joey : ( entering ) Hey ! Monica :
     ( entering ) Hey ! Monica : ( entering ) Hey ! Monica : (`.

Reference: `_solutions/04-more-context/solution.py` (local only, already
written). It prints every answer above:
`python3 _solutions/04-more-context/solution.py data/friends.txt`.

**Be honest about λ.** The turning point depends on the mixing. With the
same λ for every order:
- λ = 0.5 makes 3 tokens of context (n = 4) a little better than 2: 71.8,
  then 70.7.
- λ = 0.8 makes everything past 1 token worse.

Better smoothing methods (absolute discounting, 0.75) give 82.9, 68.4, 72.0,
76.4: the same shape. Say in the text that 0.6 was chosen and that the
pattern, not the exact turning point, is the lesson. Extra E1 lets students
try this themselves.

**Extra exercises:**

- **E1. Tune λ.** Try 0.5, 0.7 and 0.8. Why does a high λ punish long
  contexts the most? Why is it cheating to tune λ on the test text, and what
  would you do instead? (A separate validation part.)
- **E2. Sample, don't loop.** Reuse `sample` from Exercise 03 with a
  3-token context. Do the loops go away?
- **E3. Characters.** Repeat with character tokens (Exercise 01). How long
  can the context get before coverage collapses? Characters run out much
  later. Why?
- **E4. How much text would we need?** Coverage of 5-grams is 21.9% on 1.15
  million training tokens. Train on the first half only and compare. Guess
  how coverage grows with more text.

### Conventional track

`docs/conventional/04-more-context/`: README and `index.html` shell, with the
usual sections and the answers in collapsed `<details>` blocks. No libraries
needed.

### Gamified track

`docs/gamified/04-more-context/index.html`, on the shared runtime, with the
usual features. The starter runs on the first try and has five planted bugs,
each breaking its own check first. Verify this with the reference figures.
None may crash the run. Suggestions:

| Bug | Check it breaks first |
|---|---|
| `cut` uses `0.1` instead of `0.9` | 1. Split |
| `coverage` looks up only the history, not history + token | 2. Coverage |
| `P1` forgets `+ V + 1` in the denominator | 3. Unigram score |
| `prob` swaps `λ` and `1 − λ` | 4. Perplexity table |
| `greedy` always uses only the last token, whatever n is | 5. Greedy text |

Checks print: the split sizes and unknown count; coverage for n = 2–5; the
unigram perplexity; the perplexity for n = 2–5 (compare to 1 decimal); and the
greedy text for n = 3 from `Joey :`.

**Measured in headless Chrome** with Pyodide v314.0.8 and the reference code:

| Step | Time |
|---|---|
| Counting n = 1–5 | 4.2 s |
| Five perplexities | 1.6 s |

About 400 MB of WebAssembly memory. Set `timeLimitMs` to 30000. No NumPy is
needed, so don't load it.

### "Context" panel

Unlocks when all checks pass, and locks again when the code changes. It uses
`keepVariables` and `Level.callCode`, which `level.js` already has (built for
the word-vectors level).

- **Score chart:** the five perplexities as bars, from the student's own
  `perplexity(n)`. The lowest is marked.
- **Write:** a start text box (default `Joey :`) and a context slider, n = 2
  to 5. "Greedy ×10" appends tokens with the student's `greedy`. The tokens
  the model is looking at are highlighted.
- **Fallback view:** for the current context, show which orders have seen
  it, for example "4 tokens: never seen → 3 tokens: never seen → 2 tokens:
  seen 12 times". This makes the fallback visible.

## Part 3: Where next

End both versions with the ceiling as an open question, leading to Exercise
05, "Words as vectors" (`tasks/05-word-vectors.md`):

> Counting can't use long contexts, because almost every long sequence is new.
> But many new sequences are *like* old ones. If the program knew that `two`
> and `three` are alike, a sequence never seen with `three` could borrow from
> the same sequence seen with `two`. Exercise 05 gives every word a vector, so
> that "alike" can be measured.

Don't promise that vectors alone improve the score. Exercise 05's Part 5
shows they barely do, and Exercise 09 is where the score improves.

## Other pages

- Add a 04 card to both track pages and update the counts on the home page.
- **Exercise 03's ending** (both versions, and Level 03's completion banner)
  points to 04. It already calls n-grams "Exercise 04, coming later"; make
  that a link. It also links to the built word-vectors exercise as 07: see
  `tasks/05-word-vectors.md`, "Renumbering what is built", which should be
  done together with this exercise.
- Exercise 04 ends pointing to 05 (Part 3).
- The two versions of 04 link to each other.

## Done when

- The reference solution prints every answer above, and both tracks show the
  same numbers.
- In headless Chrome:
  - the starter fails all five checks;
  - fixing the bugs one at a time turns them green in order;
  - the run stays within the time limit;
  - the panel unlocks, works and locks again after an edit;
  - an endless loop is stopped;
  - step-through works.
- Levels 01–03 and the word-vectors level still pass.
- No page shows errors, and no local link is broken.
- Neither `data/` nor `_solutions/` appears in `git status`.

## Open questions for the owner

1. **Name:** "More context" for learners, with "n-grams" explained inside.
   Or "n-grams" as the title?
2. **λ = 0.6:** fine to fix it and say so, as above?
