import math
import random
import sys
import time
sys.setrecursionlimit(1000000)


class Value:
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self.label = label
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.6f}, grad={self.grad:.6f}, op={self._op}, label={self.label})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)

        out = Value(
            self.data + other.data,
            _children=(self, other),
            _op="+"
        )

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)

        out = Value(
            self.data * other.data,
            _children=(self, other),
            _op="*"
        )

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, power):
        assert isinstance(power, (int, float))

        out = Value(
            self.data ** power,
            _children=(self,),
            _op=f"**{power}"
        )

        def _backward():
            self.grad += power * (self.data ** (power - 1)) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(
            self.data if self.data > 0 else 0.0,
            _children=(self,),
            _op="ReLU"
        )

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        self.grad = 1.0

        for node in reversed(topo):
            node._backward()

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)


class Linear:
    def __init__(self, in_dim, out_dim, name="linear"):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.name = name

        scale = math.sqrt(2.0 / in_dim)

        self.W = [
            [
                Value(random.gauss(0.0, scale), label=f"{name}.W[{i},{j}]")
                for j in range(in_dim)
            ]
            for i in range(out_dim)
        ]

        self.b = [
            Value(0.0, label=f"{name}.b[{i}]")
            for i in range(out_dim)
        ]

    def __call__(self, x):
        out = []

        for i in range(self.out_dim):
            s = self.b[i]

            for j in range(self.in_dim):
                s = s + self.W[i][j] * x[j]

            out.append(s)

        return out

    def parameters(self):
        params = []

        for row in self.W:
            params.extend(row)

        params.extend(self.b)

        return params


class ReLU:
    def __call__(self, x):
        return [v.relu() for v in x]

    def parameters(self):
        return []


class SimpleMLP:
    def __init__(self):
        self.layers = [
            Linear(3072, 100, name="fc1"),
            ReLU(),
            Linear(100, 100, name="fc2"),
            ReLU(),
            Linear(100, 10, name="fc3"),
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []

        for layer in self.layers:
            params.extend(layer.parameters())

        return params


def mse_loss(pred, target):
    assert len(pred) == len(target)

    loss = Value(0.0, label="loss")

    for p, t in zip(pred, target):
        diff = p - t
        loss = loss + diff ** 2

    loss = loss * (1.0 / len(pred))
    loss.label = "loss"

    return loss


def zero_grad(params):
    for p in params:
        p.grad = 0.0


def step(params, lr):
    for p in params:
        p.data -= lr * p.grad


def count_graph_nodes(root):
    visited = set()

    def dfs(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                dfs(child)

    dfs(root)
    return len(visited)


if __name__ == "__main__":
    random.seed(0)
     
    model = SimpleMLP()
    params = model.parameters()

    print("num params:", len(params))

    x_list=[]
    target_list = []
    for i in range(500):
        x = [
            Value(random.gauss(0.0, 1.0), label=f"x[{i}]")
            for i in range(3072)
        ]
        x_list.append(x)
        target_class = random.randint(0, 9)
        target = [
            Value(1.0 if i == target_class else 0.0, label=f"target[{i}]")
         for i in range(10)
        ]
        target_list.append(target)

    lr = 1e-3
    start = time.perf_counter()
    zero_grad(params)

    pred = model(x)

    loss = mse_loss(pred, target)

    print("before backward")
    print("loss:", loss.data)
    print("pred:", [round(v.data, 4) for v in pred])
    print("graph nodes:", count_graph_nodes(loss))

    for x, target in zip(x_list, target_list):
        pred = model(x)
        loss = mse_loss(pred, target)
        zero_grad(params)
        loss.backward()
        step(params, lr)

    print("\nafter backward")
    print("first 5 parameter grads:")
    for p in params[:5]:
        print(p.label, "data =", round(p.data, 6), "grad =", round(p.grad, 6))

    
    print("\nafter step")
    print("first 5 updated parameters:")
    for p in params[:5]:
        print(p.label, "data =", round(p.data, 6))

    end = time.perf_counter()
    print("time:", end - start, "seconds")