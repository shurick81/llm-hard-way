# Exercise 11: Tiny GPT

## Intro

In this exercise you write a **GPT**: the kind of model behind ChatGPT, only
much smaller. It is about 40 lines of NumPy, and it writes scenes like this:

```text
Monica: I can't believe he went to sleep with this woman.
Caitlin: Oh, I know, I was just thinking if she has this really good news.
Monica: What?!
```

**You don't train it.** We did that once, for five and a half minutes on a
laptop with PyTorch. The result is 1,057,536 numbers, the model's **weights**.
You write the program that uses them.

**Start here:** [Watch a GPT learn](../../demos/training/) is a recording of
that training run. It shows how the same program goes from noise to dialogue
while only its weights change.

New since [Exercise 10](../10-attention/): **four blocks** instead of one, `layer_norm` to keep the numbers
in a healthy range between them, and `generate`, which you write yourself this
time. Attention, feed forward and the tokens are the same.

In Exercise 04, counting got worse with more than 2 tokens of context, because
almost every longer sequence was new. This model uses up to 64 tokens. At the
end you will compare the two.

## Input

Download these two files into a folder named `data`:

- [tiny-gpt.npz](../../assets/tiny-gpt/tiny-gpt.npz) (2.1 MB): the weights
- [tokens.json](../../assets/tiny-gpt/tokens.json) (28 KB): the tokens

You also need `data/friends.txt`, the
[Friends transcripts](https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt)
from Exercises 02 to 10, and NumPy:

```bash
pip install numpy
```

*Transcripts from [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

### Given code

Start your program with this. It loads the weights and turns text into tokens
and back:

```python
import json
import re
import numpy as np

# The weights: a dictionary of tables, by name.
#   W["tokens"]     2000 x 128   the vector of every token
#   W["positions"]    64 x 128   a vector for every position
#   W["0.q"], ...                the tables of layer 0, then 1, 2 and 3
W = {name: table.astype(np.float32) for name, table in np.load("data/tiny-gpt.npz").items()}
LAYERS, HEADS, CONTEXT = 4, 4, 64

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
```

**These are the 2,000 tokens of [Exercise 08](../08-bpe/)**: pieces of text,
together with their spaces. No word is ever unknown, because rare words are
spelled from smaller pieces. If you wrote your own `encode` and `decode` there,
you can use them here.

`encode("Joey: Hey, how you")` gives six tokens. Note the spaces:

```text
'Joey'  ':'  ' Hey'  ','  ' how'  ' you'
```

### The weights

`W` is a dictionary of 68 tables. `i` is the layer, from 0 to 3:

| Name | Shape | Used for |
|---|---|---|
| `tokens` | 2000 × 128 | The vector of every token |
| `positions` | 64 × 128 | A vector for every position in the text |
| `i.q`, `i.k`, `i.v`, `i.mix` | 128 × 128 | Attention |
| `i.up` | 128 × 512 | Feed forward |
| `i.down` | 512 × 128 | Feed forward |
| `i.norm1.scale`, `i.norm1.shift` | 128 | `layer_norm` before attention |
| `i.norm2.scale`, `i.norm2.shift` | 128 | `layer_norm` before feed forward |
| `end.scale`, `end.shift` | 128 | The last `layer_norm` |

`q`, `k`, `v`, `mix`, `up` and `down` also have a row of numbers to add, such
as `0.q.add`. So you will often need this helper:

```python
def linear(x, name):
    return x @ W[name] + W[name + ".add"]
```

## Task

Below, `T` is the number of tokens, and `x` is a table with one row of 128
numbers per token.

### 1. Normalise

Write `layer_norm(x, name)`. For **every row by itself**:

```text
mean   = average of the row
var    = average of (number - mean)²
result = (row - mean) / sqrt(var + 0.00001) * scale + shift
```

This keeps the numbers from growing out of hand from layer to layer.

### 2. Look

Write `look(x, i)`: how much does every token look at every other token in layer
`i`? The result has the shape 4 × T × T.

1. Make a **query** and a **key** for every token: `linear(x, f"{i}.q")` and
   `linear(x, f"{i}.k")`. The query says what a token is looking for, the key
   what it has to offer.
2. Split both into 4 **heads** with 32 numbers each: the first head gets the
   first 32 numbers, and so on. Each head can look for something else.
3. In every head, the score of token `a` for token `b` is
   `sum(q[a] * k[b]) / sqrt(32)`.
4. A token must not see **later** tokens, because those are what the model has
   to guess. Set their scores to minus infinity.
5. Use `softmax` on every row, so that each token's shares add up to 1.

### 3. Attention

Write `attention(x, i)`:

1. Make a **value** for every token with `i.v`, and split it into 4 heads.
2. In every head, each token gets a mix of the values, weighted by `look(x, i)`.
3. Join the 4 heads back into 128 numbers per token, and use `linear` with
   `i.mix`.

### 4. Feed forward

Write `feed_forward(x, i)`: `linear` with `i.up`, replace every negative number
by 0, then `linear` with `i.down`.

### 5. Predict

Write `forward(ids)`. It returns a table of T × 2000: after every token, the
probability of each token to come next.

```text
x = token vectors + position vectors
for each layer i:
    x = x + attention(layer_norm(x, norm1 of layer i), i)
    x = x + feed_forward(layer_norm(x, norm2 of layer i), i)
x = layer_norm(x, "end")
result = softmax(x @ transposed W["tokens"])
```

Each step **adds** to `x`, so nothing learned earlier is lost. The last line
asks which token's vector fits `x` best.

### 6. Write

Write `generate(start, n, temperature=0.8, seed=1)`. It adds `n` tokens to the
start, one at a time, and returns the whole text:

- Give `forward` only the last 64 tokens, and use the last row of its result.
- With temperature 0, take the most likely token.
- Otherwise raise the probabilities to the power `1 / temperature`, divide them
  by their sum and draw one token.

### 7. Score

How well does the model predict text it has never seen? Use 10,000 characters
from the test text of Exercise 04:

```python
text = open("data/friends.txt", encoding="utf-8").read()
test = encode(text[4419277:4429277])
```

The score is the number of **bits per character**: the sum of
`-log2(probability)` over all tokens except the first, divided by 10,000. Lower
is better.

Only 64 tokens fit into the model at once, so go through the test tokens in
steps of 32. For every step, give the model the 32 tokens before it as well, and
count only the predictions for the new ones. Then every token has at least 32
tokens of context, except at the very beginning.

## Check your answers

Take `ids = encode("Joey: Hey, how you")`, let `x` be the token vectors plus the
position vectors, and `n = layer_norm(x, "0.norm1")`. Use your code to answer:

1. What do the 128 numbers of the first token in `n` add up to?
2. In `look(n, 0)`, head 0: how much does the last token look at each of the six
   tokens? And the first token?
3. What are the first three numbers of the first row of `feed_forward(n, 0)`?
4. Which three tokens are most likely after `Joey: Hey, how you`?
5. What does the model write after `Joey:` with 25 tokens and temperature 0?
6. What is the score?

<details>
<summary>Answers</summary>

The last digit may differ a little on your computer.

1. −0.67. If you get 128 numbers that add up to something else, check that you
   use the average of each row, not of each column.
2. The last token: 0.140, 0.028, 0.514, 0.043, 0.208 and 0.066. More than half
   goes to `' Hey'`. The first token: 1.000 for itself and 0 for all the others,
   because they come later.
3. 0.341, 0.559 and 0.357.
4. `' do'` 0.280, `' doing'` 0.236 and `' guys'` 0.140.
5. The most likely text is dull, and it repeats itself, as in Exercise 03:

   ```text
   Joey: (entering) Hey!
   Chandler: Hey!
   Joey: Hey!
   Chandler: Hey!
   Joey: Hey!
   ```

6. **1.569** bits per character. The best counting model of Exercise 04 needs
   **1.787** for the same characters.

</details>

## What the score says

**The model gets past the limit of counting.** A counting model can only use a
sequence that it has seen before. This one turns tokens into vectors and mixes
them, so a new sequence can still resemble old ones.

**Why isn't it 70.8, as in Exercise 04?** Perplexity depends on what the tokens
are, and the tokens are different now. Bits per character can be compared. The
1.787 also includes what Exercise 04 left out: spaces, line breaks and the
spelling of unknown words. This model has to predict all of those too.

## How big is it?

| Model | Layers | Numbers per token | Weights |
|---|---|---|---|
| **Yours** | **4** | **128** | **1 million** |
| GPT-2 small (2019) | 12 | 768 | 124 million |
| GPT-3 175B (2020) | 96 | 12,288 | 175 billion |

The main steps are the same in all three. Bigger models also learn from far more
text, and chat models get more training after that to answer questions.

## Extra exercises

- **E1. Your own scene.** Write 200 tokens from a start of your own, with
  temperatures 0.3, 0.8 and 1.3. Which one do you like best?
- **E2. Who looks at whom?** Print `look` for a line of dialogue, for every head
  of layer 0. Can you say what each head looks for?
- **E3. Remove a layer.** Leave out layer 0, 1, 2 or 3 and measure the score.
  Which one does the model need the most?
- **E4. Remember.** Every new token recomputes the keys and values of all the
  tokens before it. Keep them instead, and compute only the new token. How much
  faster is it? What has to happen once 64 tokens are full?
