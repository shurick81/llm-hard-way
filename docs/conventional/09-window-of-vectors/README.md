# Exercise 09: A Window of Vectors

## Intro

A language model does one job: it reads some text and says **how likely each next
token is**. In this exercise you build one that reads the last **8 tokens**.

**Start with the idea:**
[How a language model guesses the next word](../../demos/window/) lets you try
every part of this model by hand, in seven short steps and without code. Do that
first. Then come back and build the real thing.

Two ideas of this course meet here:

- In Exercise 04, **more context** helped, until counting ran out of examples
  after 2 tokens. About 95% of the 8-token runs in the test text never occur in
  the training text, so there is nothing to look up.
- In Exercises 05 and 07, tokens got **vectors**, and similar words got similar
  vectors. But with only one token of context, they predicted no better than
  counting.

Together they work. A new run of 8 tokens can still **resemble** old ones,
because its tokens have vectors that resemble other tokens' vectors. This is the
first model in the course that beats counting.

It predicts in three steps:

1. **Window.** Look up the vectors of the 8 tokens, and put them side by side:
   one long row of numbers.
2. **Hidden layer.** Make new numbers from that row. Each one is a mix of the
   whole row, bent with `tanh`.
3. **Predict.** Turn the result into one vector. The next token is the one whose
   own vector fits it best.

And it learns in two:

4. **Gradients.** Compare the guess with the real next token, and find each
   weight's share of the mistake.
5. **Train.** Move every weight a little, so that the mistake gets smaller.
   Repeat.

Words to know:

| Word | Meaning |
|---|---|
| **Token** | A piece of text: a word, or part of one. The model knows 2,000. |
| **Vector** | A list of numbers that stands for a token. |
| **Weights** | All the numbers the model has learned. The vectors are weights too. |
| **Hidden layer** | The numbers in between, neither input nor answer. |
| **Loss**, **gradient** | As in Exercise 06: how wrong the model is, and for each weight, which way the loss goes up. |

Here is one hidden number, for a window of 2 tokens with 2 numbers each:

```text
side by side    1     2    -1     0
weights       0.5  -0.5     1   0.3

multiply and add up   0.5 - 1 - 1 + 0  =  -1.5
add one more weight   -1.5 + 0.2       =  -1.3
bend                  tanh(-1.3)       =  -0.86
```

`tanh` squeezes every number into the range from −1 to 1. Small numbers hardly
change, and big ones are flattened.

**There are two models in this exercise**, and the same code runs both:

| | Our model, `W` | Your model, `fresh()` |
|---|---|---|
| Who trains it | We did, for about 5 minutes with PyTorch | You do, with your own code |
| `tokens` | 2000 × 128 | 2000 × 32 |
| `hidden`, `hidden.add` | 1024 × 512, 512 | 256 × 128, 128 |
| `out`, `out.add` | 512 × 128, 128 | 128 × 32, 32 |
| Weights in all | 846,464 | 101,024 |

In `hidden`, 1024 is 8 vectors × 128 numbers, and 512 is how many hidden numbers
we make.

You need Exercises 04 (test text), 07 (gradients) and 08 (tokens).

## Input

Download these two files into a folder named `data`:

- [window.npz](../../assets/tiny-gpt/window.npz) (1.7 MB): our weights
- [tokens.json](../../assets/tiny-gpt/tokens.json) (28 KB): the tokens of
  Exercise 08

You also need `data/friends.txt`, the
[Friends transcripts](https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt)
from Exercises 02 to 08, and NumPy:

```bash
pip install numpy
```

*Transcripts from [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

### Given code

Start your program with this. If you wrote your own `encode` and `decode` in
[Exercise 08](../08-bpe/), you can use them here.

```python
import json
import re
import numpy as np

# OUR weights: a dictionary of tables, by name.
W = {name: table.astype(np.float32) for name, table in np.load("data/window.npz").items()}
WINDOW = 8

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

# YOUR model, before training: small random numbers in the same five tables.
def fresh(seed=0, d=32, h=128):
    r = np.random.default_rng(seed)
    n = len(vocab)
    return {"tokens": r.normal(0, 0.1, (n, d)),
            "hidden": r.normal(0, 1, (WINDOW * d, h)) / np.sqrt(WINDOW * d),
            "hidden.add": np.zeros(h),
            "out": r.normal(0, 1, (h, d)) / np.sqrt(h),
            "out.add": np.zeros(d)}

text = open("data/friends.txt", encoding="utf-8").read()
train_ids = np.array(encode(text[3198335:4198335]))   # 318,759 tokens to learn from
test_ids = np.array(encode(text[4419277:4429277]))    # 10,000 test characters
```

You train on the last million characters of the training text. That is plenty
for a small model.

## Task

Every function below gets the weights to use as its first argument, so you can
call it with our model or with yours. `X` is a table with one window per row.

Most mistakes here are tables with the wrong shape, so print `.shape` often. This
is what `n` windows should look like on their way through our model:

| | Shape | One row is |
|---|---|---|
| `X` | n × 8 | 8 token numbers |
| `W["tokens"][X]` | n × 8 × 128 | 8 vectors |
| `x` | n × 1024 | the 8 vectors side by side |
| `h` | n × 512 | the hidden numbers |
| `out` | n × 128 | one vector |
| probabilities | n × 2000 | one for every token |

### 1. Windows

Write `windows(ids)`. For every token, it returns the 8 tokens **before** it, as
an array with the shape `(len(ids), 8)`. Before the start of the text there are
line breaks, `token_id["\n"]`.

With a window of 3 instead of 8, `Joey : Hey , how` would give this (↵ is a line
break):

```text
the window sees     and must guess
↵    ↵    ↵         Joey
↵    ↵    Joey      :
↵    Joey :         Hey
Joey :    Hey       ,
:    Hey  ,         how
```

Be careful that a window never contains the token to predict. Otherwise the
model can simply read the answer.

### 2. Hidden layer

Write `hidden(W, X)`:

```text
x = the 8 vectors of each window, side by side in one row
h = tanh(x @ hidden + hidden.add)
```

`W["tokens"][X]` looks up all the vectors at once. `reshape` puts them side by
side. `@` does "multiply and add up" for every window and every hidden number at
once.

**Why bend?** Think of *not good* and *not bad*. "Not" makes one of them worse and
the other better. A model that only adds can't do that: each token pushes the
scores up or down in its own fixed way, whatever the other tokens are. Adding a
second table doesn't help, because two tables in a row can do no more than one.
With the bend, the effect of one token can depend on the others.

### 3. Predict

Write `forward(W, X)`. It returns 2,000 probabilities for every window:

```text
out     = h @ out + out.add
P(next) = softmax(out @ transposed tokens)
```

The last line uses the **same token vectors** as the start of the model. It asks
which token's vector fits `out` best.

Then write `loss(W, X, Y)`: the average of `−ln P` of the real next tokens `Y`,
as in Exercise 07.

### 4. Gradients

Write `gradients(W, X, Y)`. It returns a dictionary with the same names and
shapes as the weights.

This is the hardest step, so take it slowly. The question is always the same:
**how much did this number add to the mistake?**

It starts as in Exercise 07, with *predicted minus real*. If the real token got
20%, that is 0.2 − 1 = −0.8: too low. Then you walk back through the model, one
step at a time. This is **backpropagation**. Here it is with only two weights,
the example from step 6 of the [demo](../../demos/window/#step6):

```text
forward    input 1  →  × 0.3  →  tanh gives 0.291  →  × 0.5  →  P = 0.536

mistake             0.536 − 1                       =  -0.464
share of weight 2   -0.464 × 0.291  (what went in)  =  -0.135
back through it     -0.464 × 0.5                    =  -0.232
back through tanh   -0.232 × (1 − 0.291²)           =  -0.212
share of weight 1   -0.212 × 1      (what went in)  =  -0.212
```

(The last arrow is the `sigmoid` of Exercise 06.) Both shares are negative, so
both weights should grow. The real model does the same with whole tables:

```text
d        = (predicted − real) / number of windows
d_out    = d @ tokens
d_hidden = (d_out @ transposed out) · (1 − h²)
d_x      = d_hidden @ transposed hidden
```

Here `real` is 1 for the token that really came next, and 0 for all the others.
Going back through a table means multiplying by the same table, turned on its
side. Going back through `tanh` means multiplying by its slope, `1 − h²`.

Each table's gradient combines what went **in** with what came **back**:

| Table | Gradient |
|---|---|
| `out` | transposed `h` @ `d_out` |
| `out.add` | the sum of the rows of `d_out` |
| `hidden` | transposed `x` @ `d_hidden` |
| `hidden.add` | the sum of the rows of `d_hidden` |
| `tokens` | transposed `d` @ `out`, **plus** the rows of `d_x`, cut back into 8 vectors and added to the rows of their tokens |

`tokens` is used twice, at the start and at the end, so its gradient has two
parts. For the second part, `np.add.at(table, X, numbers)` adds numbers to the
rows listed in `X`, even if a token occurs more than once.

You don't have to trust the formulas. Check them by nudging single numbers up
and down by `ε = 1e-5`, as before. Use the untrained model `fresh()` and the 4
windows that start at places 0, 10, 20 and 30 of `train_ids`:

```python
places = np.arange(4) * 10
X = train_ids[places[:, None] + np.arange(WINDOW)]
Y = train_ids[places + WINDOW]
```

### 5. Train

Write `train(W, ids, steps, lr=0.5, batch=128, seed=0)`. It changes `W` and
returns a list with the loss at every step.

In Exercise 07, each step used the whole text. Here one pass over 318,759 tokens
would take far too long. So each step uses only **128 random places**. That
gives a rough direction, and many rough steps beat a few perfect ones.

```text
random = np.random.default_rng(seed)            once, at the start

in each step:
    i = random.integers(0, len(ids) - WINDOW, batch)
    X = the 8 tokens from each place i on, Y = the token after them
    remember the loss, compute all the gradients, then move every table
```

Train a `fresh()` model for 30 steps.

### 6. Score

Perplexity counts the choices **per token**. The tokens now have different
lengths, so that would be unfair to models with long tokens. Use **bits per
character** instead: the sum of `−log2 P` over all tokens except the first,
divided by the number of characters, here 10,000. Lower is better.

Write `score(W)` for `test_ids`. Measure our model and an untrained one. Then
train your own for 1,500 steps, in three parts, and measure it after each:

```python
mine = fresh()
for seed in range(3):
    train(mine, train_ids, 500, seed=seed)
    print(score(mine))
```

Each part needs its own `seed`, or it would repeat the same places in the text.
All of it takes a few seconds to a minute.

### 7. Write

Write `generate(W, start, n, temperature=0.8, seed=1)`, as in Exercise 03: get
the probabilities for the last 8 tokens, raise them to the power
`1 / temperature`, divide by their sum, draw a token, and repeat. Let both
models continue `Monica: I can't believe`.

## Check your answers

Use your code to answer:

1. Take `X = windows(encode("Joey: Hey, how you") + [0])`. The `0` is just one
   more token, so that the last window holds everything before it. Which tokens
   are in the first window, and in the last?
2. What are the first three hidden numbers of our model for that last window?
3. Which three tokens does our model expect after it?
4. What are the gradients for `out[0, 0]`, `hidden[0, 0]` and `tokens[95, 0]`, by
   formula and measured?
5. What is the loss at the first and at the 30th step? What would it be for an
   even guess?
6. What are the scores of our model, of an untrained one, and of yours?

<details>
<summary>Answers</summary>

The last digit may differ a little on your computer.

1. The first window is 8 line breaks. The last one is two line breaks, then
   `Joey`, `:`, `·Hey`, `,`, `·how` and `·you`. The dots are spaces. If your last
   window ends with one more token, you included the one to predict.
2. 0.087, −0.446 and −0.008.
3. `·did` 0.088, `·got` 0.061 and `·do` 0.053.
4. Both ways agree:

   | Number | Formula | Measured |
   |---|---|---|
   | `out[0, 0]` | 2.34881e-03 | 2.34881e-03 |
   | `hidden[0, 0]` | 1.57038e-03 | 1.57038e-03 |
   | `tokens[95, 0]` | 2.14382e-03 | 2.14382e-03 |

   If only `tokens` is wrong, one of its two parts is missing.
5. 7.5966 and 7.0434. An even guess would be `ln 2000 = 7.6009`.
6. In bits per character:

   | Model | Score |
   |---|---|
   | Untrained | 3.744 |
   | Yours, after 500 / 1,000 / 1,500 steps | about 2.58 / 2.39 / 2.31 |
   | Counting, 2 tokens of context (Exercise 04) | 1.787 |
   | **Our model** | **1.756** |

   Your own scores depend on how you split the training into parts, so they
   may differ a little.

</details>

## What you have seen

**Vectors make long context usable.** Counting can only use a sequence that it
has seen before. This model mixes vectors, so a new sequence can still resemble
old ones. These are the closest vectors in our model:

| Token | Closest |
|---|---|
| `Monica` | `Chandler`, `Phoebe`, `Rachel`, `Ross`, `Joey` |
| `·two` | `·three`, `·four`, `·five`, `·six` |
| `·mom` | `·Mom`, `·mother`, `·dad`, `·father`, `·wife` |

What the model learns after `Monica` also helps it after `Phoebe`.

**It beats counting.** The lead on 10,000 characters is small, so we also
measured the whole test text, about 480,000 characters:

| Model | 10,000 characters | Whole test text |
|---|---|---|
| Counting, 2 tokens (Exercise 04) | 1.787 | 1.805 |
| **Window of 8 tokens** | **1.756** | **1.719** |
| Tiny GPT, 64 tokens (Exercise 11) | 1.569 | 1.549 |

**Your own model doesn't, and that is expected.** Ours has 8 times more weights
and had 40 times more steps, each with 4 times more places in the text. In your
short training, the model mostly learns which tokens are common and which often
follow each other. It has hardly begun to use the context: with a window of only
**1** token, the same training also ends at about 2.31.

**Backpropagation isn't a new idea.** It is the gradient of Exercise 07, walked
back through more steps. Every large model is trained this way.

**You have built a language model.** This is what it has in common with the large
ones behind ChatGPT and Claude:

| | This exercise | A large model |
|---|---|---|
| Predicts the next token | Yes | Yes |
| Tokens as vectors | Yes | Yes |
| Mix and bend | 1 hidden layer | Dozens of layers |
| Learns by backpropagation | Yes | Yes |
| Weights | 846,464 | Billions |
| Can look at | 8 tokens | Many thousands |
| Chooses where to look | No | Yes: attention |

Chat assistants also get extra training on good answers. Like your model, they
learn what usually comes next, not what is true. That is one reason why they can
sound sure and still be wrong.

## Where next

One thing is still clumsy: the window always looks at the same 8 places, and
each place has its own weights. What if the model could choose where to look?
That is **attention**: continue with [Exercise 10](../10-attention/).

## Extra exercises

- **E1. Remove the bend.** Take `tanh` out of `hidden` and score our model again.
  You should get 1.811, worse than counting. Then take it out of the gradient
  too (`1 − h²` becomes 1), and train a `fresh()` model for 1,500 steps. It ends
  at 2.31, just as before. Why might a short training not need the bend yet?
- **E2. How far back does our model look?** In every window of `test_ids`,
  replace all but the last few tokens with line breaks, and score our model. You
  should get 1.756 with all 8, 1.759 with 7, 1.800 with 6, 1.964 with 5 and
  7.886 with 1. Which places matter least? Part of the loss has another reason:
  the model has never seen so many line breaks in a row. How could you make a
  fairer test?
- **E3. Step size.** Train as in step 6, with learning rates 1 and 2. In our
  test, 1 ended at 2.27, better than 0.5. With 2, the numbers exploded and the
  loss became `nan`. What happened, in the picture of Exercise 06?
