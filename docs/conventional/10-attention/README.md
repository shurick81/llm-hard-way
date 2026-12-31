# Exercise 10: Attention

## Intro

What comes after `you`? It depends on the words before it:

```text
Joey: What are you ...      doing
Joey: Thank you ...         .
Joey: Hey, how you ...      do(in)
```

To guess well, `you` has to collect information from earlier words, and **which**
word matters is different every time. The model of Exercise 09 couldn't choose:
it always mixed the same 8 places in the same way. Now every token **decides for
itself** where to look, up to 64 tokens back. That is **attention**, the idea
that large language models are built on.

**Start with the idea:** [How a model chooses where to look](../../demos/attention/)
shows attention in six short steps, without code. Do that first. Then come back
and build the real thing.

Every token makes three short vectors from its own numbers:

| Name | Think of it as | In words |
|---|---|---|
| **Query** `q` | A question | What am I looking for? |
| **Key** `k` | A label | What do I have to offer? |
| **Value** `v` | A parcel | What do I hand over if you look at me? |

Where a query and a key fit, the token looks. Here is `you` with small, made-up
numbers. Its query is `[0, 1.5]`:

```text
token   key          score = query × key, added up    share    value
Hey     [2, 0]       0×2   + 1.5×0    =  0             0.04      10
how     [0, 2]       0×0   + 1.5×2    =  3             0.87      50
you     [0.5, 0.5]   0×0.5 + 1.5×0.5  =  0.75          0.09      20

"you" takes home     0.04×10 + 0.87×50 + 0.09×20  =  about 46
```

Softmax turns the scores into shares that add up to 1. The result is close to 50,
the value of `how`, because that is where `you` looked most.

You will write **one block of a transformer**, the T in GPT:

1. **Start.** Give every token its vector, and add a vector for its position.
2. **Look.** Work out how much each token looks at each other token.
3. **Don't look ahead.** Lock the later tokens.
4. **Mix.** Collect the values of the tokens you look at.
5. **Predict.** Let every token work on what it has collected, then guess the
   next token.

**You don't train this model.** We did, in about 5 minutes with PyTorch, using
the loop of Exercise 09: guess, compare, walk back, move. The result is 461,952
weights. You write the program that uses them.

You need Exercises 08 (tokens) and 09 (the hidden layer).

## Input

Download these two files into a folder named `data`:

- [attention.npz](../../assets/tiny-gpt/attention.npz) (0.9 MB): the weights
- [tokens.json](../../assets/tiny-gpt/tokens.json) (28 KB): the tokens of
  Exercise 08

You also need `data/friends.txt`, the
[Friends transcripts](https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt)
from Exercises 02 to 09, and NumPy. matplotlib is optional, for a picture:

```bash
pip install numpy matplotlib
```

*Transcripts from [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

### Given code

Start your program with this:

```python
import json
import re
import numpy as np

# The weights: a dictionary of tables, by name.
W = {name: table.astype(np.float32) for name, table in np.load("data/attention.npz").items()}
HEADS, CONTEXT = 4, 64

# The tokens of Exercise 08: 94 characters, then 1,906 joins.
with open("data/tokens.json") as f:
    saved = json.load(f)
vocab = list(saved["chars"]) + [a + b for a, b in saved["merges"]]
token_id = {token: i for i, token in enumerate(vocab)}
rank = {tuple(pair): i for i, pair in enumerate(saved["merges"])}

# Text -> token IDs. Start with characters and keep joining the best pair.
def encode(text):
    ids = []
    for piece in re.findall(r" ?\w+| ?[^\w\s]+|\s", text):
        parts = list(piece)
        while len(parts) > 1:
            pairs = list(zip(parts, parts[1:]))
            best = min(pairs, key=lambda pair: rank.get(pair, len(vocab)))
            if best not in rank:
                break
            i = pairs.index(best)
            parts[i:i + 2] = [best[0] + best[1]]
        ids += [token_id[p] for p in parts if p in token_id]   # skip unknown characters
    return ids

# Token IDs -> text.
def decode(ids):
    return "".join(vocab[i] for i in ids)

# Any numbers -> probabilities that add up to 1.
def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

# Multiply by a table of weights, then add a row of weights.
def linear(x, name):
    return x @ W[name] + W[name + ".add"]

# Split the 128 numbers of every token into 4 heads with 32 each.
# (T, 128) becomes (4, T, 32).
def heads(x):
    return x.reshape(len(x), HEADS, -1).transpose(1, 0, 2)
```

And put this at the end. It uses the `forward` that you are going to write:

```python
# Continue a text by n tokens, as in Exercise 09.
def generate(start, n, temperature=0.8, seed=1):
    random = np.random.default_rng(seed)
    ids = encode(start)
    for _ in range(n):
        p = forward(ids[-CONTEXT:])[-1].astype(float)
        if temperature == 0:
            ids.append(int(p.argmax()))
        else:
            p = p ** (1 / temperature)
            ids.append(int(random.choice(len(p), p=p / p.sum())))
    return decode(ids)

# Bits per character on 10,000 unseen characters, as in Exercise 09. Only 64
# tokens fit at once, so go in steps of 32, with the 32 tokens before as well.
def score():
    text = open("data/friends.txt", encoding="utf-8").read()
    test = encode(text[4419277:4429277])
    bits = 0
    for start in range(0, len(test) - 1, 32):
        first = max(0, start - 32)
        window = test[first:start + 33]
        p = forward(window[:-1])
        for j in range(start - first, len(window) - 1):
            bits -= np.log2(p[j, window[j + 1]])
    return bits / 10000
```

### The weights

| Name | Shape | Used for |
|---|---|---|
| `tokens` | 2000 × 128 | The vector of every token |
| `positions` | 64 × 128 | A vector for every place in the text |
| `q`, `k`, `v` | 128 × 128 | Queries, keys and values |
| `mix` | 128 × 128 | Joins what the heads have collected |
| `up`, `down` | 128 × 512, 512 × 128 | The hidden layer |

All but the first two also have a row of numbers to add, such as `q.add`.
`linear` takes care of that.

## Task

`T` is the number of tokens, and `x` is a table with one row of 128 numbers per
token. Print `.shape` often: most mistakes here are tables of the wrong shape.

### 1. Start

Write `vectors(ids)`. It returns a T × 128 table: the vector of every token,
**plus** the vector of its position, `W["positions"][0]` for the first token,
`W["positions"][1]` for the second, and so on.

**Why positions?** A score compares a query with a key, and neither says where
its token stands. Without positions, `What are you` and `are What you` would give
exactly the same guess.

### 2. Look

Write `look(x)`. The result has the shape 4 × T × T: `look(x)[h, a, b]` is how
much token `a` looks at token `b` in head `h`.

1. Make a query and a key for every token: `linear(x, "q")` and
   `linear(x, "k")`.
2. Split both with `heads`. Now there are 4 groups with 32 numbers per token.
   Each head looks on its own, so each can look for something else.
3. The score of token `a` for token `b` is `sum(q[a] * k[b]) / sqrt(32)`. All of
   them at once: `q @ k.transpose(0, 2, 1) / np.sqrt(32)`.
4. Use `softmax`, so that each row adds up to 1.

**Why divide by `sqrt(32)`?** Adding up 32 products can give big scores. Softmax
then gives almost everything to a single token. Dividing keeps the shares
softer. The model was trained this way, so your program must do the same.

### 3. Don't look ahead

Every token guesses the one after it. So for `a`, the answer is token `a + 1`.
If it could look there, the model would learn to copy instead of to predict.

Set the scores of all **later** tokens to minus infinity, **before** the softmax.
`e` to the power of minus infinity is 0, so their share becomes 0:

```python
later = np.triu(np.ones((T, T), dtype=bool), 1)   # True above the diagonal
scores[:, later] = -np.inf
```

With 3 tokens, `later` looks like this (✗ is locked):

```text
             looks at 1   2   3
token 1               ·   ✗   ✗
token 2               ·   ·   ✗
token 3               ·   ·   ·
```

Setting the scores to 0 isn't enough: 0 is an ordinary score, and softmax gives
it a share too.

### 4. Mix

Write `attention(x)`. It returns a T × 128 table:

1. Make a value for every token with `linear(x, "v")`, and split it with `heads`.
2. `look(x) @ v` gives every token its mix of the values, in each head.
3. Join the heads again, back to 128 numbers per token. This is `heads` undone:
   `mixed.transpose(1, 0, 2).reshape(T, -1)`.
4. Use `linear` with `mix`.

### 5. Predict

Write `feed_forward(x)`: `linear` with `up`, replace every negative number by 0,
then `linear` with `down`. This is the hidden layer of Exercise 09, applied to
**every token by itself**. The bend is simpler here: `max(0, …)` instead of
`tanh`.

Then write `forward(ids)`. It returns a T × 2000 table: after every token, the
probability of each token to come next.

```text
x = vectors(ids)
x = x + attention(x)        look: collect from other tokens
x = x + feed_forward(x)     think: work on what you have
result = softmax(x @ transposed W["tokens"])
```

Each step **adds** to `x`, so a token doesn't forget what it was. The last line is
the same as in Exercise 09: whose vector fits best?

### 6. See and write

Print `look` for some lines of your own. As a picture:

```python
import matplotlib.pyplot as plt

ids = encode("Joey: Hey, how you")
names = [vocab[i] for i in ids]
fig, axes = plt.subplots(1, HEADS, figsize=(16, 4))
for h, ax in enumerate(axes):
    ax.imshow(look(vectors(ids))[h], cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"head {h}")
    ax.set_xticks(range(len(ids)), names, rotation=90)
    ax.set_yticks(range(len(ids)), names)
plt.tight_layout()
plt.show()
```

Each row is a token, and the dark squares show where it looks. Then let the model
write with `generate`, and measure `score()`.

## Check your answers

Take `ids = encode("Joey: Hey, how you")` and `x = vectors(ids)`. The six tokens
are `Joey`, `:`, `·Hey`, `,`, `·how` and `·you`. The dots are spaces. Use your
code to answer:

1. What are the first three numbers of the last row of `x`?
2. How much does `·you` look at each of the six tokens, in each head?
3. In head 0, how much does the second token, `:`, look at each token?
4. What are the first three numbers of the last row of `attention(x)`?
5. Which three tokens are most likely after `Joey: Hey, how you`?
6. What is the score?
7. What does the model write after `Joey:` with 25 tokens and temperature 0?

<details>
<summary>Answers</summary>

The last digit may differ a little on your computer.

1. −0.139, 0.005 and −0.277. If you get other numbers, check the positions: they
   start at 0.
2. Most heads look at `·how`:

   | Head | `Joey` | `:` | `·Hey` | `,` | `·how` | `·you` |
   |---|---|---|---|---|---|---|
   | 0 | 0.005 | 0.001 | 0.073 | 0.004 | **0.890** | 0.028 |
   | 1 | 0.003 | 0.083 | 0.079 | 0.072 | **0.688** | 0.075 |
   | 2 | 0.053 | 0.145 | **0.462** | 0.113 | 0.161 | 0.066 |
   | 3 | 0.000 | 0.002 | 0.025 | 0.140 | **0.687** | 0.147 |

   If the big numbers are much bigger, you forgot to divide by `sqrt(32)`.
3. 0.182 at `Joey`, 0.818 at itself, and 0 at everything after it.
4. 0.096, −0.288 and 0.329.
5. `·do` 0.280, `·are` 0.039 and `·feel` 0.037. The model of Exercise 09 gave
   `·do` only 0.053.
6. **1.638** bits per character. Counting needs 1.787, and the window of
   Exercise 09 needs 1.756.
7. It repeats itself:

   ```text
   Joey: (To Chandler) Hey!
   Chandler: Hey!
   Joey: Hey!
   Chandler: Hey!
   Joey: Hey
   ```

</details>

## What you have seen

**More context keeps helping.** In Exercise 04, counting got worse after 2
tokens. This model improves all the way to 64:

| Tokens it can see | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Bits per character | 2.050 | 1.823 | 1.721 | 1.679 | 1.659 | 1.644 | **1.634** |

(Here every token sees exactly that many tokens, if there are that many. That is
why the last number isn't quite your 1.638.)

**It is better with fewer weights.** The window of Exercise 09 had separate
weights for each of its 8 places. Attention uses the same `q`, `k` and `v` at
every place:

| Model | Weights | 10,000 characters | Whole test text |
|---|---|---|---|
| Counting, 2 tokens (Exercise 04) | – | 1.787 | 1.805 |
| Window of 8 tokens (Exercise 09) | 846,464 | 1.756 | 1.719 |
| **Attention, 64 tokens** | **461,952** | **1.638** | **1.619** |
| Tiny GPT (Exercise 11) | 1,057,536 | 1.569 | 1.549 |

**You can see where it looks, but be careful.** Nobody told the heads what to look
for, and training doesn't care whether we understand them. Some patterns have a
simple explanation, and many don't.

**A good score doesn't make a good story.** The model guesses the next token well,
but it has no plan for the scene.

## Watch it explained

[Attention in transformers, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc)
by 3Blue1Brown shows queries, keys and values with pictures and a voice. It takes
about 26 minutes. Three things are different there:

- **The model is bigger.** The numbers come from GPT-3: 12,288 per token and 96
  heads in every block. Yours has 128 numbers and 4 heads.
- **The table is turned.** There, each *column* shows where one token looks and
  adds up to 1. In your `attention`, it is each *row*.
- **The example is made up.** Adjectives that change the meaning of a noun are
  easy to picture, but real heads are often harder to explain.

It is chapter 6 of a series. Chapter 5 introduces transformers, if you want more
background first.

## Where next

You have built one block of a transformer: look, then think. But every token gets
only **one** look. Whatever it works out while thinking, no other token can use.
What if they could look again, and then again? In
[Exercise 11: Tiny GPT](../11-tiny-gpt/) you stack four blocks, and you have a
GPT.

## Extra exercises

- **E1. Forget the order.** Set `W["positions"]` to 0. The score goes from 1.638
  to 2.086. Why? Compare the guesses after `Joey: What are you` and
  `Joey: are What you`.
- **E2. Switch parts off.** Without `attention` in `forward` the score is 2.334,
  and without `feed_forward` it is 3.670. Why isn't that a fair measure of how
  useful each part is? (Hint: the parts were trained together. A model that we
  trained without `feed_forward` reaches 1.830, although with a shorter
  training.)
- **E3. Two blocks.** Could the output of one block be the input of another? What
  could a token in the second one find out that it couldn't in the first?
