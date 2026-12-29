# Exercise 03: Ask the Model

## Intro

In Exercise 02 you counted bigrams and printed statistics about them. Now you
**use** the model, the way people use an LLM: give it a token, and it shows
the most likely next tokens.

Then it writes on its own. First it always takes the most likely token, and
you will see why that goes wrong. Then it picks at random, with a
**temperature** setting like the one that chat LLMs have.

## Input

**Dataset:** the same file as in Exercise 02,
[Friends transcripts](https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt).
If you don't have it yet:

```bash
mkdir -p data
curl -L -o data/friends.txt \
  https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt
```

Use the whole file, unchanged.

**Model:** the bigram counts from
[Exercise 02](../02-word-bigrams/). Copy your own code from there. The token
rule is the same, and upper and lower case stay as they are:

```python
tokens = re.findall(r"\w+|[^\w\s]", text)
```

You should have 1,280,648 tokens, 23,256 of them distinct.

*Transcripts from [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

## Task

These rules decide the exact answers, so follow them closely:

- **Ranking.** Order next tokens by count, highest first. If two counts are
  equal, order those tokens alphabetically, using Python's normal string
  order.
- **Probability.** As in Exercise 02:

  ```text
  P(b | a) = count(a, b) / (number of bigrams that start with a)
  ```

- **Unknown tokens.** A token that isn't in the vocabulary has no next
  tokens. Your program must say so, and must not crash.

1. **Ask.** Write `next_tokens(token, k=5)`. It returns a list of
   `(next_token, count, probability)`, ranked as above, with at most `k`
   items. For an unknown token it returns an empty list.

   Then write a loop that reads a token with `input("> ")`, prints its top 5
   next tokens with counts and probabilities, and repeats. An empty line
   quits. For an unknown token, print a clear message such as
   `never seen 'PIVOT'`.
2. **Greedy.** Write `greedy(start, n=20)`. It returns a list of tokens:
   `start`, then `n` more. Each one is the top-ranked next token of the token
   before it. Stop early if a token has no next token.

   Print 20 tokens after `Joey`, joined with spaces. Find where the text
   starts repeating, and use your program from step 1 to explain why.
3. **Sample.** Write two functions:
   - `next_probs(token, temperature=1.0)` returns a list of
     `(next_token, probability)` for **every** possible next token, in
     ranking order. For an unknown token it returns an empty list.
   - `sample(start, n=20, temperature=1.0)` works like `greedy`, but picks
     each next token at random, with the probabilities from `next_probs` as
     weights.

   For a temperature `T` above 0, the adjusted probabilities are:

   ```text
   weight(b)  = count(a, b) ** (1 / T)
   P_T(b | a) = weight(b) / (sum of the weights of all next tokens of a)
   ```

   With `T = 1` these are the plain probabilities. Print three samples of 20
   tokens after `Joey` with `temperature=1.0`.
4. **Temperature.** Print samples after `Joey` with temperatures 0.3, 1.0 and
   2.0, and describe how they differ.

   A temperature below 1 makes likely tokens even more likely, and a very
   small one behaves like `greedy`. A temperature above 1 flattens the
   distribution, so rare tokens get a better chance.

   If you try a tiny temperature such as 0.01, `count ** (1 / T)` can become
   too big for a Python float. Divide every count by the largest one first:
   the probabilities stay the same.

## Check your answers

Use your code to answer:

1. What are the 5 most likely tokens after `How`, with counts and
   probabilities?
2. What does your program show for `PIVOT`, `Pivot` and `pivot`?
3. What are the 20 greedy tokens after `Joey`, and which tokens repeat
   forever?
4. What is `P_T(Perk | Central)` at temperatures 0.5, 1.0 and 2.0?
5. **Self-check.** Draw 10,000 samples of the next token after `How` with
   `temperature=1.0`. What share of them is `do`?

<details>
<summary>Answers</summary>

1. After `How`:

   | Next token | Count | Probability |
   |---|---|---|
   | `do` | 94 | 0.112 |
   | `about` | 68 | 0.081 |
   | `did` | 68 | 0.081 |
   | `can` | 60 | 0.071 |
   | `'` | 56 | 0.067 |

   `about` and `did` have the same count, so `about` comes first
   alphabetically.
2. Tokens keep their case, so these are three different tokens:
   - `PIVOT`: never seen.
   - `Pivot`: `!` 2 times, probability 1.0.
   - `pivot`: `?` and `anymore`, once each, probability 0.5 each.
3. The text is:

   ```text
   Joey : ( He ' s , I ' s , I ' s , I ' s , I '
   ```

   From the 5th token on, `' s , I` repeats forever. After `'` the model
   doesn't know whether `He` or `I` came before it. It only sees `'`, so it
   always continues with `s`.
4. `Perk` becomes less certain as the temperature goes up:
   - 0.9997 at 0.5
   - 0.975 at 1.0
   - 0.748 at 2.0

   At 2.0, `Park` rises from 0.017 to 0.098.
5. Between 0.097 and 0.127. The expected share is 0.112, the probability from
   question 1, and the exact number changes from run to run. If you get about
   0.014, your `sample` ignores the weights and picks all 74 possible tokens
   equally often.

</details>

Sampling gets the model out of the loop, and temperature decides how
adventurous it is. But neither one gives it a memory. One token of context
isn't enough to know what follows `'`, so the next step is to let the model
look further back. That is the topic of
[Exercise 04: More Context](../04-more-context/).

## Extra exercises

- **E1. Case.** For an unknown token, fall back to the lowercase or
  capitalised version if that exists. What are the risks?
- **E2. Top-k sampling.** Sample only from the `k` most likely tokens.
  Compare `k = 1`, 5 and 50 with changing the temperature.
- **E3. Speaker names.** Why does `Joey` lead to `:` 63% of the time? What
  would change if you removed the speaker names from the data?
