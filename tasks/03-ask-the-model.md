# Task: Build Exercise 03, "Ask the model"

## Goal

Add Exercise 03 to both tracks of the site:

- **Conventional:** `docs/conventional/03-ask-the-model/`
- **Gamified:** `docs/gamified/03-ask-the-model/`

So far learners have built bigram statistics and printed them. In this
exercise they **use** the model, the way an LLM is used: give it a token and
it shows the most likely next tokens. Then it writes on its own, first always
taking the top token, then picking at random, with a temperature setting
like the one chat LLMs have.

What learners should take away:

1. A model's output is a probability for every possible next token.
2. Always taking the most likely token gets stuck in a loop. That's why LLMs
   pick at random from the probabilities.
3. Temperature changes how adventurous the choice is.
4. One token of context isn't enough. Greedy text from `Joey` ends up looping
   on `I ' s ,`, because after `'` the model has forgotten what came before.
   This leads into the n-gram exercise, which moves to number 04.

Exercises 01 and 02 don't change.

## Data and model

Use exactly the data and model of Exercise 02:

- **Same file:** the pinned Friends transcript,
  `https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt`,
  saved as `data/friends.txt` and used whole and unchanged. Keep the same
  credit line as Exercise 02.
- **Same token rule:** `re.findall(r"\w+|[^\w\s]", text)`, keeping case.
  This gives 1,280,648 tokens and 23,256 distinct ones.
- **Same bigram counts:** every pair of neighbouring tokens.

The exercise should say that it builds on the bigram counts from Exercise 02,
and learners may copy their own code from there.

## Definitions that must be exact

Every number below depends on these rules. State them in the exercise text.

- **Ranking.** Next tokens are ordered by count, highest first. **Ties are
  broken alphabetically** by the token string, using Python's normal string
  order. There is a tie in the questions: after `How`, both `about` and `did`
  occur 68 times, so `about` comes first.
- **Probability.** `P(b | a) = count(a, b) / (number of bigrams that start with a)`,
  as in Exercise 02.
- **Temperature.** For temperature `T > 0`, the adjusted probabilities are:

  ```text
  P_T(b | a) = count(a, b) ** (1 / T) / sum over all c of count(a, c) ** (1 / T)
  ```

  - `T = 1` gives the plain probabilities.
  - `T < 1` makes likely tokens even more likely.
  - `T > 1` flattens the distribution.
  - Very small `T` behaves like greedy.
- **Unknown token.** A token that isn't in the vocabulary has no next tokens.
  The program must say so and must not crash. In this file every token that
  appears also has at least one next token, even the last one, `END`. So
  unknown tokens come only from user input, for example `PIVOT`.

## Functions learners write

Use the same names in both tracks, so the gamified page can call them:

| Function | Returns |
|---|---|
| `next_tokens(token, k=5)` | List of `(next_token, count, probability)`, ranked as above, at most `k` items. An empty list for an unknown token. |
| `greedy(start, n=20)` | List of tokens: `start`, then `n` more, each the top-ranked next token of the previous one. Stops early if a token has no next token. |
| `next_probs(token, temperature=1.0)` | List of `(next_token, probability)` with the temperature applied, in ranking order. An empty list for an unknown token. |
| `sample(start, n=20, temperature=1.0)` | List of tokens: `start`, then `n` more, each picked at random with the weights from `next_probs`. |

## Conventional track

New file `docs/conventional/03-ask-the-model/README.md`, with an `index.html`
shell like the other exercises. Same sections as Exercise 02.

**Task steps:**

1. **Ask.** Write `next_tokens`. Then write a loop that reads a token with
   `input("> ")`, prints its top 5 next tokens with counts and probabilities,
   and repeats. An empty line quits. For an unknown token, print a clear
   message such as `never seen 'PIVOT'`.
2. **Greedy.** Write `greedy` and print 20 tokens starting from `Joey`, joined
   with spaces. Find where the text starts repeating, and explain why with
   your answer to step 1.
3. **Sample.** Write `next_probs` and `sample`. Print three samples of 20
   tokens from `Joey` with `temperature=1.0`.
4. **Temperature.** Print samples from `Joey` with temperatures 0.3, 1.0 and
   2.0, and describe how they differ.

**Check your answers** (answers in a collapsed `<details>` block):

1. What are the 5 most likely tokens after `How`, with counts and
   probabilities?
   - `do`: 94, 0.112
   - `about`: 68, 0.081
   - `did`: 68, 0.081
   - `can`: 60, 0.071
   - `'`: 56, 0.067

   `about` comes before `did` because of the tie rule.
2. What does your program show for `PIVOT`, `Pivot` and `pivot`?
   - `PIVOT`: never seen.
   - `Pivot`: `!` 2 times, probability 1.0.
   - `pivot`: `?` and `anymore`, once each, 0.5 each.

   Tokens keep their case, so these are three different tokens.
3. What are the 20 greedy tokens after `Joey`, and which tokens repeat
   forever?
   - Output: `Joey : ( He ' s , I ' s , I ' s , I ' s , I '`
   - From the 5th token on, `' s , I` repeats forever.
   - After `'` the model only knows the previous token, `'`, not the `I` or
     `He` before it, so it always continues with `s`.
4. What is `P_T(Perk | Central)` at temperatures 0.5, 1.0 and 2.0?
   - 0.9997 at 0.5
   - 0.975 at 1.0
   - 0.748 at 2.0

   At 2.0, `Park` rises from 0.017 to 0.098.
5. **Self-check.** Draw 10,000 samples of the next token after `How` with
   `temperature=1.0`. The share of `do` should be between 0.097 and 0.127,
   with an expected value of 0.112. This checks that `sample` really uses the
   weights. The exact share changes from run to run.

**Extra exercises:**

- **E1. Case.** For an unknown token, fall back to the lowercase or
  capitalised version if that exists. What are the risks?
- **E2. Top-k sampling.** Sample only from the `k` most likely tokens. Compare
  `k = 1`, 5 and 50 with temperature.
- **E3. Speaker names.** Why does `Joey` lead to `:` 63% of the time? What
  would change if the speaker names were removed from the data?

**Reference solution:** `_solutions/03-ask-the-model/solution.py`, local only
(listed in `.git/info/exclude`, never committed). It must print every answer
above, and it must run the self-check of question 5 with five different seeds.
All five must land inside the range.

## Gamified track: Level 03

New file `docs/gamified/03-ask-the-model/index.html`. Use the shared runtime
(`docs/assets/level.js` and `level.css`) like Level 02, with the same Pyodide
worker, locked output code, checks, saved code, Reset, step-through mode,
"Fix a bug" mode and goal animation.

### Starter code and bugs

The learner gets the bigram counting already working, so the level is about
using the model. The four functions are present, but with planted bugs. Each
bug must make a different check fail, and the code must still run on the
first try. Suggestions:

| Bug | What the learner sees |
|---|---|
| `next_tokens` looks up the token with `counts[token]` on a normal dictionary | The `PIVOT` check fails with a `KeyError`. |
| `greedy` keeps predicting from `start` instead of the newest token | `Joey : : : : …` |
| `next_probs` uses `count ** T` instead of `count ** (1 / T)` | At `T = 2`, `Perk` comes out at 0.9997 instead of 0.748. |
| `sample` uses `random.choice` without weights | The share of `do` is about 0.014, not 0.112. |

Avoid a bug in the tie rule. Sorting only by count happens to keep `about`
before `did` in this data, so a check wouldn't catch it.

### Checks

The locked output code calls the four functions and prints:

1. `next_tokens("How")`
2. `next_tokens` for `PIVOT`, `Pivot` and `pivot`
3. `greedy("Joey", 20)`
4. `next_probs("Central", T)` for `Perk` at T = 0.5, 1.0 and 2.0. Compare to
   3 decimal places.
5. The share of `do` in 10,000 samples after `How` at T = 1.0, as a range
   check: 0.097 to 0.127.

Hints must never show the expected values.

### "Ask the model" panel

This is what makes the level a game. When all five checks pass, unlock an
interactive panel under the checks:

- **Prompt box:** shows the text so far, starting with one token the learner
  types (default `Joey`).
- **Bar chart:** the top 5 next tokens for the last token, from
  `next_probs(last, T)`, each with its probability. Clicking a bar appends
  that token and updates the chart.
- **Buttons:**
  - "Greedy ×10" appends 10 tokens using `greedy`;
  - "Sample ×10" appends 10 tokens using `sample` at the current temperature;
  - "Clear".
- **Temperature slider:** from 0.1 to 3.0, default 1.0. The bars update when
  it moves.
- **Unknown token:** the panel shows the same "never seen" message as the
  program, and doesn't crash.

**Runtime change this needs:** today `level.js` runs the code and reads what
it prints. The panel needs to call the learner's functions again after the
run, without re-running everything (building the counts takes a while). Add a
way to keep the Python session alive after a successful run and evaluate a
short expression in it, returning JSON, for example
`Level.call("next_probs('Joey', 1.0)[:5]")`.
- Calls must use the code as it was last run.
- Editing the code locks the panel again until the next successful run.
- Levels 01 and 02 must keep working unchanged, including step-through and
  "Fix a bug".

### Other pages

- `docs/gamified/index.html` and `docs/conventional/index.html`: add an 03
  card each.
- `docs/index.html`: update the counts on the track cards.
- **Cross-links:** link the two versions of Exercise 03 to each other, as for
  01 and 02.
- **Earlier exercises:** where Exercise 02 ends, add one sentence pointing to
  Exercise 03. If any page mentions n-grams as the next exercise, it is now 04.

## Done when

- The reference solution prints every answer above, and the self-check passes
  for five seeds.
- Both tracks show exactly those numbers.
- Tested in headless Chrome, locally and then on the live site:
  - the starter code fails the checks;
  - fixing the bugs one at a time turns them green;
  - the fixed code passes all five, shows the completion banner and unlocks
    the panel;
  - in the panel, clicking a bar, "Greedy ×10", "Sample ×10", moving the
    slider and typing `PIVOT` all work;
  - editing the code locks the panel again;
  - an endless loop is stopped.
- Levels 01 and 02 still pass their own tests, including step-through and
  "Fix a bug".
- No page shows errors, and no local link is broken.
- Neither the data file nor `_solutions/` appears in `git status`.

## Open questions for the owner

1. **Numbering.** This becomes Exercise 03, and n-grams move to 04. Agreed?
2. **Unlocking the panel.** Should the panel be unlocked only after all checks
   pass, as proposed, as a reward? Or should it always be available, so
   learners can see the bugs' effects in it?
3. **Starting token.** Is `Joey` right? Its most likely next token is `:`,
   because of the speaker names. That's educational, see E3, but makes the
   first clicks less fun. `How` or `Oh` give friendlier starts.
