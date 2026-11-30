# How a machine learns: backpropagation from scratch, one number at a time

*Series "Bilingual LLM from Scratch" · Article 2 · [Leia em português](pt.md) · [Published on Medium](https://medium.com/@luizcampos331/how-a-machine-learns-backpropagation-from-scratch-one-number-at-a-time-408d459b601a)*

![A lab notebook page with the real loss curve of my tiny neural network: 5.2305 with random weights, going down every step to 0.0903 after 19 updates, 41 parameters](cover-en.png)

```
Step 0: loss = 5.2305
Step 1: loss = 2.7047
Step 2: loss = 1.8460
...
Step 19: loss = 0.0903
```

That is a neural network learning. It has 41 numbers inside, it starts with all of them random, and in 20 steps its error drops from 5.2305 to 0.0903. There is no PyTorch here and no NumPy. Every one of those 41 numbers is an object of a Python class I wrote, `Value`, and the class itself figures out which way to nudge each number.

In the last article, the model learned by counting. Counting doesn't scale: a table that looks 10 characters back would need about 5.6 quadrillion cells. Real models don't count. They start with random numbers and adjust them, a little at a time, until the predictions get better. This article is about the machinery that says *how* to adjust them: gradients and backpropagation.

## The problem

To improve a model you need to answer one question for every number inside it: "if I increase this number a tiny bit, does the error go up or down, and by how much?" That answer is the **gradient** of that number. With the gradient in hand, training is simple: move every number a small step in the direction that lowers the error, and repeat.

A GPT has billions of numbers. Asking that question one number at a time, by trial and error, would be impossibly slow. **Backpropagation** answers it for all of them at once, in a single pass backwards through the computation. PyTorch does this for you with one call to `loss.backward()`. In this mission I opened the box once, so I would never treat it as magic again.

My study reference was Andrej Karpathy's lecture [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0). As in the first article, I didn't copy the code from the video. I wrote my own, with TDD (test-driven development: write the test before the code). The mission ended with 33 green tests, across 36 commits.

## A derivative is a practical question

The word "derivative" scared me more than the idea. The idea is: if I nudge this input a little, how much does the output move?

The first test I wrote uses the small expression from Karpathy's video:

```
a = 2, b = -3, c = 10, f = -2
e = a * b      # -6
d = e + c      #  4
L = d * f      # -8
```

`L` is -8. Now nudge `a` from 2 to 2.001 and recompute: `e` = -6.003, `d` = 3.997, `L` = -7.994. `L` went up by 0.006, six times the nudge. So the gradient of `L` with respect to `a` is 6. That's all a gradient is: how sensitive the output is to one input, written as `a.grad = 6`.

Doing that nudge for every number is the slow way. The fast way uses one rule per operation.

## One local rule per operation

Each operation only needs to know how to pass the gradient to its own inputs:

- **Addition** (`d = e + c`): both inputs get the gradient of the output unchanged. If `d` moves by 1, it is because `e` or `c` moved by 1.
- **Multiplication** (`L = d * f`): each input gets the *other* input's value times the gradient of the output. If `f` is -2, nudging `d` by 1 moves `L` by -2.

Then you chain them, from the output back to the inputs. That is the **chain rule**: multiply the local sensitivities along the path. `L.grad` starts at 1. The multiplication gives `d` the value of `f`, so `d.grad` = -2. The addition passes that to `e` unchanged: `e.grad` = -2. The multiplication `e = a * b` gives `a` the value of `b` times -2: `a.grad` = -3 × -2 = 6. Same 6 as the nudge, without nudging anything.

In my `Value` class, each operation creates the result and attaches to it a small function, `_backward`, that knows its local rule. Here is multiplication:

```python
def __mul__(self, other: "Value | float") -> "Value":
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other))

    def _backward():
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad

    out._backward = _backward
    return out
```

`out` remembers its parents, `(self, other)`, so the expression builds a graph of objects as you compute it. `_backward` is a closure (a function that remembers the variables around it): it still knows `self`, `other` and `out` long after `__mul__` has returned. The same pattern repeats for addition, subtraction, power and `tanh`.

`tanh` is the one non-linear operation. It squashes any number into the range -1 to 1, and its local rule is `1 - out.data ** 2`. A test with Karpathy's example neuron (`tanh(2 × -3 + 0 × 1 + 6.8814)` ≈ 0.7071) checks that backward gives the weights the grads 1 and 0, the bias 0.5, and the input `x1` -1.5.

## Why `+=` and not `=`

Notice the `+=` in `_backward`. A test made it concrete for me:

```python
a = Value(2)
b = a + a
b.backward()
assert a.grad == 2
```

`a` is used twice. Each use sends a gradient of 1 back to `a`, and the two contributions have to be added. With `=`, the second one would overwrite the first and `a.grad` would be 1. In a neural network the same weight feeds many computations, so this is not a corner case: it happens everywhere.

## Why the order matters

A node can only pass its gradient back once it has received *everything* from the nodes that use it. If `d` runs its `_backward` before `L` has filled `d.grad`, it passes a zero.

The fix is to visit the graph in **topological order**: every node comes after all the nodes it depends on. Reversed, it gives the safe order for backward:

```python
def backward(self) -> None:
    topo = []
    visited = set()

    def build(v):
        if v not in visited:
            visited.add(v)
            for parent in v._prev:
                build(parent)
            topo.append(v)

    build(self)
    self.grad = 1.0
    for node in reversed(topo):
        node._backward()
```

`build` only appends a node after it has appended all of its parents. Running the list backwards starts at the output and only reaches a node after everything that consumes it.

## The OOP bridge

This is the most object-oriented mission of the project. Operator overloading (`__add__`, `__mul__`) turns ordinary arithmetic into a tree of objects, each node carries its own behavior as a closure, and `backward()` is a graph traversal. If you have used npm, it is the same problem as installing packages in dependency order, just walked in reverse.

The network on top of it is pure composition. A `Neuron` has one weight per input plus a bias, all `Value`s, and returns `tanh(w1*x1 + ... + wn*xn + b)`. A `Layer` is a list of neurons that receive the same inputs. An `MLP` (multi-layer perceptron) is a list of layers where the outputs of one are the inputs of the next. Each class has a `parameters()` method that just asks its parts:

```python
def parameters(self) -> list[Value]:
    return [param for layer in self.layers for param in layer.parameters()]
```

My tests check those with `is`, not `==`: the training loop must get the *same* objects that live inside the neurons, not copies. Changing a copy would train nothing.

## The training loop

The data is Karpathy's toy example: 4 inputs with 3 numbers each, and a target of 1 or -1 for each one.

```python
xs = [[2, 3, -1], [3, -1, 0.5], [0.5, 1, 1], [1, 1, -1]]
ys = [1, -1, -1, 1]
```

The network is `MLP(3, [4, 4, 1])`: 3 inputs, two layers of 4 neurons and one output neuron. That's 41 parameters (16 + 20 + 5). The error is the **loss**: here, the sum of `(prediction - target) ** 2` over the 4 examples. Squaring makes every miss positive, and big misses cost more.

One training step is four moves:

```python
def train_step(
    mlp: MLP,
    xs: Sequence[Sequence[float]],
    ys: Sequence[float],
    learning_rate: float,
) -> Value:
    predictions: list[Value] = []
    for x in xs:
        output = mlp(x)
        predictions.append(output[0])

    for param in mlp.parameters():
        param.grad = 0

    loss = squared_error_loss(predictions, ys)
    loss.backward()

    for param in mlp.parameters():
        param.data -= learning_rate * param.grad
    return loss
```

**Forward**: run the 4 inputs through the network. **Zero the grads**. **Backward**: fill every gradient from the loss. **Update**: move each parameter a small step *against* its gradient, because the gradient points to where the loss goes up. The size of the step is the **learning rate**, 0.05 here. That is **gradient descent**: walking downhill on the loss, one small step at a time.

## The experiment

`run.py` fixes the seed (`random.seed(42)`, so the "random" initial weights are the same every run), builds the network and calls `train_step` 20 times:

![Output of run.py: the loss goes from 5.2305 at step 0 to 0.0903 at step 19](run-output.png)

The loss goes down at every single step, never up. The first steps are big (5.2305 → 2.7047 → 1.8460), then the curve flattens as the network gets close to the targets: the cover of this article is that same curve. The loss printed at step `n` is computed before that step's update, so 0.0903 is the error after 19 updates.

## Checking against PyTorch

A loss going down shows that something is learning. It doesn't prove the gradients are right. So I compared my engine with PyTorch on exactly the same network: I built my MLP with seed 42, copied its 41 initial weights into PyTorch tensors (in float64, the same precision as a Python `float`) and let each library compute the loss and the gradients on its own.

```python
h = torch.tensor(XS, dtype=torch.float64)  # the 4 inputs as a 4x3 tensor
for weights, biases in layers:  # my weights, copied layer by layer
    h = torch.tanh(h @ weights.T + biases)
targets = torch.tensor(YS, dtype=torch.float64)
loss = ((h[:, 0] - targets) ** 2).sum()
loss.backward()
```

Both gave a loss of 5.230517512042235, digit for digit. Across the 41 gradients, the largest difference was 1.3e-15, which is rounding noise in the last digit of a float. Then I trained both for 20 steps with learning rate 0.05: the two loss curves match to the fourth decimal at every step, with a largest difference of 4.4e-16. The whole comparison is in [`missions/02-micrograd/compare_torch.py`](https://github.com/luizcampos331/bilingual-llm-from-scratch/blob/main/missions/02-micrograd/compare_torch.py) and runs with `uv run python missions/02-micrograd/compare_torch.py`. The `Value` class and PyTorch's `loss.backward()` compute the same thing. PyTorch just does it on whole tensors at once, which is the subject of the next article.

## Where I got it wrong

The most instructive mistake of this mission was in a test, not in the code.

Forgetting to zero the gradients is, according to my study plan, the most common bug of all, and it happens in PyTorch too. Because of the `+=`, every `backward()` *adds* to whatever is already in `grad`. Without zeroing, the second step uses the gradients of the first step plus its own. So I wrote a test for it: run `train_step` twice with learning rate 0 (so the weights never change) and expect the gradients after the second step to be equal to the gradients after the first.

It went green straight away. That sounds like good news, but my `train_step` already had the zeroing loop, so the test had never seen the bug it was supposed to catch. A test that has never failed proves nothing. I commented out the zeroing loop and ran it again. Now it failed for the right reason: all 41 gradients were different, each one exactly double. The first one went from -1.3722 to -2.7445. I uncommented the loop and it went green again, this time for real.

There was a second surprise in the same test. Even with the zeroing in place, comparing the two lists with `==` is not safe. In my run, the first gradient came out as `-1.3722609374247603` in one step and `-1.3722609374247599` in the other: a difference of 4.4e-16, in the last digit. The reason is that each `Value` keeps its parents in a Python `set`, and the order of a set of objects can change from one forward pass to the next. When a gradient is the sum of several contributions, adding floats in a different order can change the last digit. The test compares with `pytest.approx`, which accepts that noise. It's the same lesson as the `set` in the first article, from another angle.

Two smaller traps, for anyone writing their own version:

- **`sum()` needs `__radd__`.** Python's `sum()` starts from `0`, so its first move is `0 + Value`, a plain number on the left. That only works if `Value` implements `__radd__`. Even then, the type checker reads the result as `Value | Literal[0]`, because `sum()` of an empty list returns the int 0. I didn't want to silence the warning, so the loss starts the sum from `Value(0)`: now the result is always a `Value`.
- **The exponent is not a node.** In `x ** 2`, the 2 is a plain number, not something we train, so `__pow__` records only `self` as a parent. Its local rule is `other * self.data ** (other - 1)`: with `x` = 3, `x ** 2` gives `x.grad` = 2 × 3 = 6.

## What comes next

My `Value` holds one number per object. That's fine for 41 parameters and 4 examples, but the names from the first article have 228,146 bigrams, and a Python object per number won't get far. The next article swaps my engine for PyTorch tensors, which do the same forward and backward on whole arrays at once, and rebuilds the bigram from the first article as a neural network.

To run everything yourself, from the repository root:

```
uv run python missions/02-micrograd/run.py
```

It runs in a fraction of a second on my M3 and prints the 20 losses above.

---

*Code: [github.com/luizcampos331/bilingual-llm-from-scratch](https://github.com/luizcampos331/bilingual-llm-from-scratch) · [Versão em português](pt.md) · Reference: [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) and [micrograd](https://github.com/karpathy/micrograd), by Andrej Karpathy · Text licensed under CC BY 4.0*
