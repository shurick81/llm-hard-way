# Exercise 05: Words as Vectors

## Intro

So far, two tokens were either the same or different. Your model didn't know
that `two` is more like `three` than like `coffee`. In this exercise every word
becomes a short list of numbers, a **vector**. Words used in similar places get
similar vectors, and nobody tells the program which words are similar.

**Start with the idea:** [Animals: from words to places](../../demos/animals/)
shows the whole method on 64 tiny sentences, step by step and without code. Do
that first. Then come back and build the same thing for *Friends*.

Real text needs three changes:

- **Ticks become counts**, because pairs of words occur many times.
- **Counts are re-weighted.** Tokens such as `.` and `you` are next to almost
  everything, so they say little. We ask instead how strongly two
  words *belong together*.
- **We look both ways**, at the word before and the word after.

There is no training here. Everything comes from counting.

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

You should have 1,280,648 tokens.

**Libraries:** NumPy for tables of numbers, and matplotlib for the map:

```bash
pip install numpy matplotlib
```

*Transcripts from [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

## Task

These rules decide the exact answers, so follow them closely:

- **Vocabulary.** The 1,000 most frequent tokens, highest count first. Order
  equal counts alphabetically, using Python's normal string order. Rare words
  are left out because they have too few neighbours to describe them.
- **Neighbours.** The closest words are ranked by similarity, highest first.
  The word itself is left out.

### 1. Count

Build `vocab`, `idx` (word → row number) and a table `M` of zeros with 1,000
rows and 2,000 columns:

- Columns 0–999 say how often each word comes right **before** the row's word.
- Columns 1000–1999 say how often each word comes right **after** it.

So every bigram `(a, b)` with both tokens in the vocabulary is written down
twice:

```text
M[a, 1000 + b] += 1     b comes after a
M[b, a]        += 1     a comes before b
```

Each row now describes a word with 2,000 numbers. Write
`neighbours(X, word, k=5)`, which returns the `k` words whose rows in `X` are
most similar, as a list of `(word, similarity)`. For a word outside the
vocabulary it returns an empty list. As similarity, use the **cosine**:

```text
cos(x, y) = sum(x * y) / (length of x * length of y)
```

It compares only the direction of two rows, so frequent words don't win just
because their numbers are bigger.

Print the neighbours of `two` in `M`. Is the closest word what you expected?

### 2. Re-weight

Write `ppmi(M)`. It replaces every count by the **association** of the
two words, which says how strongly they belong together:

```text
expected    = (sum of the row) * (sum of the column) / (sum of the whole table)
association = ln(count / expected)     but never less than 0
```

Cells with a count of 0 stay 0. In textbooks this measure is called **PPMI**,
positive pointwise mutual information. It comes from information theory.

**What does "expected" mean?** Imagine that every word keeps its count, but the
words are paired up at random, without any meaning. Common words would still
meet often, just because there are so many of them. The expected count is how
often a pair would meet in that random text. That is what "by chance" means.

For example, `my` followed by `God`:

```text
sum of the row `my`               7,985
sum of the column "God after"     1,491
sum of the whole table        2,061,270

expected    = 7,985 * 1,491 / 2,061,270 = 5.78
count       = 891
association = ln(891 / 5.78) = 5.04
```

By chance, `my God` would occur about 6 times. It occurs 891 times, 154 times
more often, so the two words clearly belong together.

- **Count above expected:** the association is positive.
- **Count equal to expected:** `ln(1) = 0`. The pair tells us nothing.
- **Count below expected:** the logarithm is negative, and we use 0 instead.

The logarithm keeps huge ratios from drowning out everything else: 154 becomes
5.04.

Let `P = ppmi(M)`. Print the neighbours of `two` again, now in `P`.

### 3. Squeeze

2,000 numbers per word are a lot, and most of them are 0. In the animal demo, a
game found points for the verbs so that a few totals described every animal.
**SVD** does the same in one call:

```python
U, S, Vt = np.linalg.svd(P, full_matrices=False)
```

The columns are sorted by importance, so the vector of a word is simply its
first `d` numbers. Write `vectors(d)`, which returns `U[:, :d] * S[:d]`.

Print the neighbours of `two` and `coffee` with 64 numbers per word.

### 4. Place

Write `place(words, d=3)`, which gives each of the chosen words `d` numbers for
a map:

1. Take the rows of `vectors(64)` for these words.
2. Scale every row to length 1.
3. Subtract the average of each column, so the middle of the map is 0.
4. Run SVD on the result, and return `u[:, :d] * s[:d]`.

The second SVD finds the directions in which *these* words differ the most.

Use these 57 words in 10 groups. Your functions must not know the groups:

```python
GROUPS = {
    "names": "Monica Rachel Ross Chandler Joey Phoebe",
    "numbers": "two three four five six ten",
    "people": "mom dad mother father sister brother",
    "places": "apartment bedroom office room kitchen bathroom",
    "food and things": "coffee wine food money water",
    "verbs": "eat buy wear take give find",
    "-ing verbs": "going looking talking doing getting trying",
    "past verbs": "went came took said told got",
    "feelings": "happy sorry glad nice",
    "pronouns": "he she they we I you",
}
```

Then draw your map. You can turn it with the mouse:

```python
import matplotlib.pyplot as plt

ax = plt.figure(figsize=(10, 8)).add_subplot(projection="3d")
words = [w for ws in GROUPS.values() for w in ws.split()]
X = place(words)
start = 0
for name, ws in GROUPS.items():
    part = X[start:start + len(ws.split())]
    ax.scatter(part[:, 0], part[:, 1], part[:, 2], label=name)
    start += len(part)
for word, (x, y, z) in zip(words, X):
    ax.text(x, y, z, word, fontsize=8)
ax.legend()
plt.show()
```

Your map may be a mirror image of someone else's. SVD can flip the sign of a
whole column, and that doesn't change any distance.

## Check your answers

Use your code to answer:

1. How many cells of `M` are above 0? Which word is last in the vocabulary? How
   often does `New` come right before `York`?
2. What are the 5 neighbours of `two` in `M`?
3. What is the PPMI of `New` followed by `York`, and of `the` followed by `.`?
   What are the 5 neighbours of `two` in `P`?
4. With 64 numbers per word, what are the 5 neighbours of `two` and the 3
   neighbours of `coffee`?
5. For how many of the 57 words is the closest word on the map from the same
   group, with 1, 2 and 3 numbers? Use the normal straight-line distance
   between the results of `place`.

<details>
<summary>Answers</summary>

1. 126,030 cells. The last word is `monkey`, 86 times. Ten tokens occur 86
   times, so the alphabetical rule matters. `New` comes before `York` 93 times.
2. `guys` 0.748, `three` 0.680, `kids` 0.625, `four` 0.605, `sure` 0.600.

   `guys` wins because both words often stand next to very common tokens, such
   as `you` and `.`. That says little about what they mean.
3. `New` → `York` is 9.018, a very strong association. `the` → `.` is 0: it occurs
   35 times, but that is less often than by chance.

   Neighbours of `two`: `three` 0.554, `five` 0.520, `four` 0.466, `six` 0.429,
   `few` 0.414.
4. With 64 numbers:
   - `two`: `three` 0.907, `five` 0.891, `four` 0.876, `six` 0.823, `ten` 0.801.
   - `coffee`: `money` 0.816, `wine` 0.801, `food` 0.785.
5. The groups come apart as the words get more numbers:

   | Numbers per word | Closest word is from the same group |
   |---|---|
   | 1 | 30 of 57 |
   | 2 | 47 of 57 |
   | 3 | 55 of 57 |

   If you get 20, 45 and 51, you didn't subtract the average.

</details>

## How long are the vectors of real models?

Every LLM starts by turning each token into a vector like yours, only longer:

| Model | Numbers per token |
|---|---|
| **Yours, on the map** | **3** |
| **Yours, the vectors** | **64** |
| GPT-2 small (2019) | 768 |
| GPT-3 175B (2020) | 12,288 |
| Qwen3.5 9B (2026) | 4,096 |

The makers of ChatGPT, Claude and Gemini don't publish this number.

- **LLMs learn their vectors.** They start with random numbers and improve them
  during training. Yours come straight from counting.
- **Longer isn't automatically better.** Longer vectors can hold more
  differences between words, but they also need more text and more computing.

*Sources: the [GPT-2 small configuration](https://huggingface.co/openai-community/gpt2/blob/main/config.json) (`n_embd`), the
[GPT-3 paper](https://arxiv.org/abs/2005.14165) and the
[Qwen3.5 9B configuration](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) (`hidden_size`).*

## Where next

Your vectors came from counting, and counting only knows what it has already
seen. In Exercise 04, almost every long context was new, and the counts had
nothing to say about it. LLMs read thousands of tokens at once, so they can't
work that way. Can a program **learn** its numbers instead?
[Exercise 06: Learning by Small Steps](../06-gradient-descent/) starts with the
smallest possible case.

## Extra exercises

- **E1. How many numbers?** Print the neighbours of `two` with 2, 8, 64, 256
  and 1,000 numbers per word. With 2, `couch` and `Danny` come out on top with
  a similarity of 1.000. Why?
- **E2. The most popular tokens.** Draw the map for the first 100 words of
  `vocab`. Which groups form on their own?
- **E3. Only one side.** Use only the "after" half of `M`. Which neighbours of
  `two` and `eat` change?
- **E4. Names.** The six main characters sit very close together. Look at what
  comes after their names in the file. How much of this comes from the script
  format?
- **E5. Predict with vectors.** `Your first` hardly ever occurs, but `My first`
  and `my first` do. Could the model borrow from similar words?
  [Borrow from neighbours](../../demos/borrow/) shows how much that helps.
