# Exercise 06: Learning by Small Steps

## Intro

Until now, every number in your models was **counted**. Why don't LLMs simply
count too? Because counting only knows what it has already seen. In Exercise 04,
with just 4 tokens of context, only 21.9% of the sequences in the test text had
occurred in training. LLMs look at thousands of tokens, so almost every context
is new, and a table of counts has nothing to say about it.

**Counting memorizes. Learning finds patterns.** A table needs a separate entry
for every context, so it keeps growing, and it still has no entry for a new one.
An LLM has a fixed set of numbers that it uses for **every** context. That
forces it to find what contexts have in common: that `two` and `three` are used
alike, or that a question often gets an answer. What it learns from one sentence
can then help with another.

A number that helps with many contexts at once isn't the count of anything, so
it has to be **learned**. The model starts with numbers that know nothing, and
improves them again and again:

1. **Guess.** Use the current numbers to predict the next token.
2. **Measure** how wrong the guess was.
3. **Move** every number a little in the direction that makes it less wrong.
4. Repeat.

This is **gradient descent**, and it is what people mean when they say that a
model is *trained*.

To see how learning works, start with something so small that counting can do it
too: **what comes after `How`?** In Exercise 03 you counted it: `do` 0.112,
`about` 0.081, and so on. Now a program starts with no idea and has to arrive at
the same numbers. Because you know the answer, you can see whether the method
works.

Three words to know:

| Word | Meaning |
|---|---|
| **Loss** | One number that says how wrong the model is. Lower is better. |
| **Gradient** | For each number in the model: which way the loss goes up, and how steeply. We move the other way. |
| **Learning rate** | How big the steps are. |

You need Exercises 02 and 03, and the idea of perplexity from Exercise 04. You
don't need calculus: the gradient formula is given, and you will check it by
measuring.

## Input

**Dataset:** the same file as in Exercises 02 to 05,
[Friends transcripts](https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt).
If you don't have it yet:

```bash
mkdir -p data
curl -L -o data/friends.txt \
  https://raw.githubusercontent.com/uragirii/Friends-Generator/17dde120f3d3119dcf59b99577fa83d3aac0eed0/Data/Friends_Transcript.txt
```

Use the whole file, unchanged. There is no test text this time, because the
exercise is about learning, not about predicting new text. The token rule is
the same too, and upper and lower case stay as they are:

```python
tokens = re.findall(r"\w+|[^\w\s]", text)
vocab = sorted(set(tokens))
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
```

You should have 1,280,648 tokens, 23,256 of them different.

**Libraries:** NumPy. If you want to draw the loss curves, matplotlib too:

```bash
pip install numpy matplotlib
```

*Transcripts from [uragirii/Friends-Generator](https://github.com/uragirii/Friends-Generator),
based on fan transcripts. Friends © Warner Bros.*

## Task

### 1. Count the real answer

Write `targets(word)`. It returns a list of `V` numbers (a NumPy array), one
for every token in the vocabulary: the share of the tokens right after `word`
that are this token. Most of them are 0.

```python
f = targets("How")
F = float(f[idx["do"]])
```

`f` and `F` are what the model should learn. The training may use them only to
find out how wrong it is.

### 2. Learn one number

Start as small as possible. The question is only: **is the token after `How`
a `do`, or not?** The whole model is one number, `z`. It can be anything, so we
squeeze it into a probability between 0 and 1:

```text
p = sigmoid(z) = 1 / (1 + e^(−z))
```

`z = 0` gives `p = 0.5`, a large `z` gives almost 1, and a very negative `z`
gives almost 0.

**How wrong is it?** We take `−ln` of the probability that the model gave to
what really happened. You can read it as surprise:

| Probability given to what happened | `−ln P` |
|---|---|
| 1 | 0 |
| 0.5 | 0.69 |
| 0.1 | 2.30 |
| 0.01 | 4.61 |

The loss is the average surprise over all the places where `How` occurs. The
share `F` of them has a `do`, and the rest, `1 − F`, doesn't:

```text
loss = −(F · ln p + (1 − F) · ln(1 − p))
```

In LLM papers and code, the surprise of one guess is called **negative
log-likelihood (NLL)**, and the average is the **cross-entropy loss**.

**Which way should `z` move?** The gradient turns out to be very simple:

```text
gradient = p − F          predicted minus real
```

If the guess is too high, the gradient is positive, so `z` must go down. If it
is too low, `z` must go up. That is why the step has a minus:

```text
z = z − learning rate · gradient
```

Write `sigmoid(z)`, `loss1(z)` and `grad1(z)`. Then write
`steps_to_learn(lr, limit=10000)`: start from `z = 0`, take steps with the
learning rate `lr`, and return the number of the first step after which `p` is
less than 0.001 away from `F`. Return `None` if that doesn't happen within
`limit` steps.

Try the learning rates 0.1, 1, 10 and 30. For 10, also print `p` after each
step.

### 3. Learn all next tokens, and check the gradient first

Now the real question: how likely is **every** token after `How`? The model is
a list of 23,256 numbers `z`, one per token. **Softmax** turns them into
probabilities that add up to 1:

```python
e = np.exp(z - z.max())
p = e / e.sum()
```

Subtracting the largest number doesn't change the result. It keeps `np.exp`
from getting numbers too big to store.

The rest is the same as before, with one entry per token:

```text
loss     = −sum of f · ln p        only over tokens with f > 0
gradient = p − f                   one number per token
```

Write `softmax(z)`, `loss(z)` and `grad(z)`.

**Don't trust a gradient formula. Measure it.** If you nudge one number a tiny
bit up and a tiny bit down, the change in the loss tells you the slope:

```text
slope ≈ (loss with z[i] + ε  −  loss with z[i] − ε) / (2 · ε)
```

Write `numeric_grad(z, i, eps=1e-5)`, which does this for position `i`. Work
on copies, so that `z` itself doesn't change.

Compare it with `grad(z)` for the tokens `do`, `about` and `Pivot`. Use a `z`
of all zeros, except that `z[idx["do"]]` is 1.

This check is slow, because it looks at one number at a time. That is why we
train with the formula and only test it with the check. But it catches almost
every mistake in a gradient, and you will use it again.

### 4. Train

Write `train(lr, steps)`. It starts from all zeros **every time it is called**,
takes `steps` steps, and returns `(z, losses)`: the final numbers and the loss
after each step.

Train for 1,000 steps with learning rate 1, and again with 10. Print the loss
after 10, 100 and 1,000 steps, and the learned probabilities of `do` and
`about`.

Optionally, draw both curves:

```python
import matplotlib.pyplot as plt

for lr in 1, 10:
    plt.plot(train(lr, 1000)[1], label=f"learning rate {lr}")
plt.xlabel("step")
plt.ylabel("loss")
plt.legend()
plt.show()
```

### 5. Find out where it ends

The loss can't reach 0, because nobody can know for sure what follows `How`.
The best possible guess is the real shares `f`. Compute the loss of that guess:

```text
lowest loss = −sum of f · ln f     only over tokens with f > 0
```

Then compute `e` to the power of this loss. That is the perplexity from
Exercise 04, for this one context.

## Check your answers

Use your code to answer:

1. How many tokens come after `How`, and how many different ones? What is the
   share of `do`?
2. How many steps does the single number need with the learning rates 0.1, 1,
   10 and 30? What does `p` do in the first steps with 10?
3. What are the gradients for `do`, `about` and `Pivot`, by formula and
   measured? Why is the one for `Pivot` positive?
4. What is the loss after 10, 100 and 1,000 steps with the learning rates 1
   and 10? Which probabilities did the model learn for `do` and `about`?
5. What is the loss before the first step? What is the lowest possible loss,
   and which perplexity does it mean?

<details>
<summary>Answers</summary>

1. 840 tokens, 74 different ones. `do` occurs 94 times, a share of 0.1119.
2. The steps until `p` is within 0.001 of the real share:

   | Learning rate | Steps |
   |---|---|
   | 0.1 | 471 |
   | 1 | 45 |
   | 10 | 5 |
   | 30 | never |

   With 10, the first step jumps past the answer, from 0.5 to 0.020. Then `p`
   climbs back: 0.049, 0.088, 0.109. With 30, the steps are so big that `p`
   keeps jumping over the answer. The lowest possible loss is 0.3505, where
   `p = F`.
3. Both ways agree:

   | Token | Formula | Measured |
   |---|---|---|
   | `do` | −0.111788 | −0.111788 |
   | `about` | −0.080909 | −0.080909 |
   | `Pivot` | 0.000043 | 0.000043 |

   `Pivot` never follows `How`, so any probability it gets is too much. A
   positive gradient means: move this number down.
4. Learning finds what counting found, 0.112 and 0.081:

   | Learning rate | 10 steps | 100 steps | 1,000 steps | `do` | `about` |
   |---|---|---|---|---|---|
   | 1 | 9.5149 | 5.5478 | 3.6690 | 0.1114 | 0.0804 |
   | 10 | 5.5231 | 3.6687 | 3.3035 | 0.1117 | 0.0808 |

   If only the second row is wrong, your second training may have continued
   from the first one's numbers.
5. Before the first step the loss is 10.0543. That is `ln 23256`, because every
   token is equally likely. The lowest possible loss is 3.2901, and
   `e^3.2901 = 26.85`: even the best guess is about as unsure as choosing
   between 27 equally likely tokens.

</details>

## What you have seen

**The last bit takes the longest.** 23,182 tokens never follow `How`. Their
probability should be 0, but softmax can only come close, by pushing their
numbers lower and lower. After 1,000 steps they still share 0.118 of the
probability with learning rate 1, and 0.013 with learning rate 10.

**Too big a step can break everything.** With learning rate 1,000, the loss is
infinite after only 2 steps. A token that does follow `How` was pushed so far down
that its probability became 0, and the surprise at seeing it is infinite.

**Learning didn't beat counting.** It can't here: both use the same text, and
the counted shares are already the best answer. So why bother? Counting needs
a separate table entry for every context, and Exercise 04 showed that long
contexts are almost always new. Learning works for *any* model whose loss you
can measure, including models where there is nothing to count.

## How many numbers do real models learn?

| Model | Learned numbers |
|---|---|
| **Yours, step 2** | **1** |
| **Yours, steps 3 to 5** | **23,256** |
| [Tiny GPT, Exercise 11](../11-tiny-gpt/) | 1,057,536 |
| GPT-2 small (2019) | about 124 million |
| GPT-3 175B (2020) | 175 billion |

They are trained with the same loop: guess, measure, move. The differences are
that their gradient formula is far longer, that each step looks at only a small
part of the text, and that they use refined versions of the step. The
[training replay](../../demos/training/) shows Tiny GPT learning.

*Sources: the [GPT-2 small model card](https://huggingface.co/openai-community/gpt2)
and the [GPT-3 paper](https://arxiv.org/abs/2005.14165).*

## Watch it explained

[Gradient descent, how neural networks learn](https://www.youtube.com/watch?v=IHZwWFHWa-w)
by 3Blue1Brown shows the same method with pictures and a voice. It takes about
20 minutes. Two things are different there:

- **The model is bigger.** It is a neural network with several layers that reads
  handwritten digits. Yours is just one list of numbers. The method is the same:
  go downhill in small steps.
- **The loss is called "cost"**, and it is calculated in another way, with
  squared differences instead of `−ln P`.

It is chapter 2 of a series. If neural networks are new to you, watch chapter 1
first.

## Where next

Your model answers one question: what comes after `How`? For that alone it
learned 23,256 numbers. Doing the same for each of the 23,256 words would take
541 million, and what it learned about `two` would still say nothing about
`three`. Can one model learn every word at once, with far fewer numbers? That is
[Exercise 07: Neural Bigram](../07-neural-bigram/).

## Extra exercises

- **E1. Another word.** Learn the next tokens after `Joey`, and after
  `Central`. Which needs more steps to get close to its lowest possible loss,
  and why? Compare the number of different next tokens.
- **E2. Derive the gradient.** If you know calculus: show that the derivative
  of `loss1` is `p − F`. Use that the derivative of `sigmoid(z)` is
  `p · (1 − p)`.
- **E3. A wrong gradient.** Make `grad` return `2 * (p − f)`. Does training
  still work? What does the gradient check say? Why is a wrong gradient that
  still seems to work dangerous?
- **E4. Stop early.** After 100 steps with learning rate 1, the tokens that
  never follow `How` still share some probability. Compare this with the `+ 1`
  in Exercise 04. In what way is stopping early similar?
