"""Compile EML circuits and high-level expressions into scheduled programs for the parallel EML core,
and run them cycle by cycle on the bit-exact complex model.

The core has `lanes` pipelined eml units with `latency` cycles from issue to result, a register
file of complex slots per batch context, slot 0 fixed at 1, and a bypass that hands a result to
an instruction issuing in the cycle it is written. `batch` independent inputs (contexts) share
one program: each bundle of instructions issues once per context on consecutive cycles, so
while one context waits on its chain the others fill the pipeline.

Compiler passes:
  1. High-level combined-step lowering (`ExprCompiler` / `Expr`): carries values across
     linear, exponential (`exp(x)`, `exp(-x)`), logarithmic/geometric (`Log(x)`, `e - Log(x)`),
     and harmonic (`1/x`, `e^e/x`) forms so multi-step chains fuse directly into single `eml`
     gates instead of converting back to value space after every operation.
  2. Circuit algebraic & constant optimization (`optimize_circuit`): performs structural CSE,
     constant folding, `exp(Log(x)) -> x`, harmonic involution `harm(harm(x)) -> x`, and
     (when safe) `Log(exp(x)) -> x` and `neg(neg(x)) -> x`.
  3. Resource-aware scheduling & slot allocation (`compile_circuit`): folds constants into
     deduplicated preloaded slots (reusing slot 0 for 1.0), list-schedules bundles by critical
     path, and recycles slots as soon as the last reader issues.
"""

import cmath
from dataclasses import dataclass, field
import heapq
import math

import complex_eml_model as model

ONE_SLOT = 0
ONE_LEAF_SYMBOL = 0
ONE_WORDS = (model.ONE, 0)
ONE_TAG = -1
NEG_INF = complex(-math.inf, 0.0)


@dataclass(frozen=True)
class Instruction:
    destination: int
    first_operand: int
    second_operand: int
    # Circuit node ids, for the simulator's checks only; the hardware sees slots.
    node: int = field(default=-1, compare=False)
    first_node: int = field(default=-1, compare=False)
    second_node: int = field(default=-1, compare=False)


@dataclass
class Program:
    lanes: int
    latency: int
    batch: int
    bundles: list = field(default_factory=list)  # list of lists of Instruction
    slot_count: int = 1
    input_slots: dict = field(default_factory=dict)  # leaf symbol -> slot
    constant_slots: dict = field(default_factory=dict)  # slot -> (real word, imaginary word)
    output_slots: list = field(default_factory=list)  # one per root, in order

    @property
    def bundle_latency(self):
        """Bundles between a producer and its earliest consumer (results bypass on arrival)."""
        return math.ceil(self.latency / self.batch)

    @property
    def cycles(self):
        """Issue cycles for the whole batch, plus the drain of the last result."""
        return len(self.bundles) * self.batch + self.latency - 1

    @property
    def gate_count(self):
        return sum(len(bundle) for bundle in self.bundles)


class EMLCircuit:
    """Flat EML DAG with structural CSE and precomputed constant leaves."""

    def __init__(self):
        # Node 0 is always the hardware constant 1 (symbol 0).
        self.left = [-1]
        self.right = [-1]
        self.one_node = 0
        self.constant_leaves = {}  # node_id -> complex
        self._input_nodes = {}  # symbol -> node_id
        self._const_nodes = {}  # (real_word, imag_word) -> node_id
        self._gate_nodes = {}  # (left_id, right_id) -> node_id

    def input(self, symbol):
        assert symbol >= 1, "symbol 0 is reserved for constant 1"
        node = self._input_nodes.get(symbol)
        if node is None:
            node = len(self.left)
            self.left.append(-(symbol + 1))
            self.right.append(-(symbol + 1))
            self._input_nodes[symbol] = node
        return node

    def const(self, value):
        z = complex(value)
        words = model.complex_to_words(z)
        if words == ONE_WORDS:
            return self.one_node
        node = self._const_nodes.get(words)
        if node is None:
            node = len(self.left)
            # Negative left marks a leaf; node id in constant_leaves distinguishes it from inputs.
            self.left.append(-1)
            self.right.append(-1)
            self.constant_leaves[node] = z
            self._const_nodes[words] = node
        return node

    def gate(self, left_node, right_node):
        key = (left_node, right_node)
        node = self._gate_nodes.get(key)
        if node is None:
            node = len(self.left)
            self.left.append(left_node)
            self.right.append(right_node)
            self._gate_nodes[key] = node
        return node

    def reachable(self, *roots):
        visited = set()
        stack = list(roots)
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            if self.left[node] >= 0:
                stack.append(self.left[node])
                stack.append(self.right[node])
        return visited


def _topo_order(circuit, roots):
    """Return reachable nodes in bottom-up topological order (operands before gates)."""
    visited = set()
    order = []
    stack = [(root, False) for root in roots]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if node in visited:
            continue
        visited.add(node)
        stack.append((node, True))
        if circuit.left[node] >= 0:
            stack.append((circuit.right[node], False))
            stack.append((circuit.left[node], False))
    return order


def reachable_gates(circuit, roots):
    return [node for node in _topo_order(circuit, roots) if circuit.left[node] >= 0]


def leaf_symbol(circuit, node):
    return -circuit.left[node] - 1 if circuit.left[node] < 0 else None


def _is_constant_leaf(circuit, node, constant_leaves):
    return circuit.left[node] < 0 and (
        node in constant_leaves or leaf_symbol(circuit, node) == ONE_LEAF_SYMBOL
    )


def _is_one_leaf(circuit, node, constant_leaves):
    return circuit.left[node] < 0 and node not in constant_leaves and leaf_symbol(circuit, node) == ONE_LEAF_SYMBOL


def constant_nodes(circuit, gates):
    """Gates whose leaves are all constants (1 or constant_leaves)."""
    constant_leaves = getattr(circuit, "constant_leaves", {})
    constant = {}
    for node in gates:
        constant[node] = all(
            _is_constant_leaf(circuit, operand, constant_leaves)
            if circuit.left[operand] < 0
            else constant[operand]
            for operand in (circuit.left[node], circuit.right[node])
        )
    return {node for node, is_constant in constant.items() if is_constant}


# ------------------------------------------------------------------ exact compile-time complex math

def _exact_log(z):
    z = complex(z)
    if z == 0:
        return NEG_INF
    if math.isinf(z.real) and z.imag == 0:
        return complex(math.inf, 0.0 if z.real > 0 else math.pi)
    if z.imag == 0 and z.real < 0:
        return complex(math.log(-z.real), math.pi)
    return cmath.log(z)


def _exact_exp(z):
    z = complex(z)
    if math.isinf(z.real):
        return 0j if z.real < 0 else complex(math.inf, 0.0)
    if z.real > 709.78:
        return complex(math.inf, 0.0)
    if z.real < -745.0:
        return 0j
    return cmath.exp(z)


def _exact_eml(a, b):
    return _exact_exp(a) - _exact_log(b)


def _is_safe_real_shift_constant(value):
    """True when `eml(c, x) = exp(c) - Log(x)` has real finite `exp(c)` and finite `exp(exp(c))`."""
    if math.isnan(value.real) or math.isnan(value.imag) or abs(value.imag) > 1e-12:
        return False
    if math.isinf(value.real) or value.real > 6.0:
        return False
    return True


# ------------------------------------------------------------------ Pass 2: EML DAG algebraic optimizer

def optimize_circuit(circuit, roots, constant_values=None, assume_bounded_real_logs=False, fold_constants=True):
    """Simplify an EML DAG using constant folding, CSE, and exact exponential/harmonic identities.

    Rewrites applied to fixed point:
      - Fold any gate whose operands are compile-time constants (deduplicating via `EMLCircuit`).
      - Structural CSE on `(left, right)`.
      - `exp(Log(x)) -> x`: `eml(eml(c, eml(eml(c, x), 1)), 1) -> x` for safe real constant `c`.
      - `harm(harm(x)) -> x`: `eml(eml(-inf, eml(eml(-inf, x), 1)), 1) -> x` (`1/(1/x) = x`).
      - If `assume_bounded_real_logs` (or `x` is already a `Log(...)` / bounded real constant):
        `Log(exp(x)) -> x` and `neg(neg(x)) -> x`.
    Returns `(optimized_circuit, new_roots, new_constant_values)`.
    """
    orig_const_leaves = getattr(circuit, "constant_leaves", {})
    gates = reachable_gates(circuit, roots)
    orig_folded = constant_nodes(circuit, gates) if fold_constants else set()

    const_val = {}
    for node in _topo_order(circuit, roots):
        if _is_one_leaf(circuit, node, orig_const_leaves):
            const_val[node] = 1.0 + 0j
        elif node in orig_const_leaves:
            const_val[node] = complex(orig_const_leaves[node])
    for node in gates:
        if node in orig_folded:
            if constant_values is not None:
                const_val[node] = complex(constant_values(node))
            else:
                const_val[node] = _exact_eml(const_val[circuit.left[node]], const_val[circuit.right[node]])

    # Build normalized circuit first so every constant (including folded gates) becomes a leaf.
    current_circ = EMLCircuit()
    remap = {}
    for node in _topo_order(circuit, roots):
        if node in const_val:
            remap[node] = current_circ.const(const_val[node])
        elif circuit.left[node] < 0:
            remap[node] = current_circ.input(leaf_symbol(circuit, node))
        else:
            remap[node] = current_circ.gate(remap[circuit.left[node]], remap[circuit.right[node]])
    current_roots = [remap[r] for r in roots]

    # Iteratively rewrite until fixed point.
    while True:
        changed = False
        new_circ = EMLCircuit()
        node_map = {current_circ.one_node: new_circ.one_node}

        def val_of(n):
            if n == new_circ.one_node:
                return 1.0 + 0j
            return new_circ.constant_leaves.get(n)

        def is_one(n):
            return n == new_circ.one_node

        def is_neg_inf(n):
            v = val_of(n)
            return v is not None and math.isinf(v.real) and v.real < 0 and v.imag == 0

        def is_safe_c(n):
            v = val_of(n)
            return v is not None and _is_safe_real_shift_constant(v)

        # Track known `Log(...)` and `exp(...)` nodes in `new_circ` for safe inverse cancellation.
        bounded_principal = set()
        for n in new_circ.constant_leaves:
            v = new_circ.constant_leaves[n]
            if math.isfinite(v.real) and abs(v.real) < 700 and abs(v.imag) < math.pi:
                bounded_principal.add(n)

        def rewrite_gate(a, b):
            nonlocal changed
            va, vb = val_of(a), val_of(b)
            if fold_constants and va is not None and vb is not None:
                changed = True
                return new_circ.const(_exact_eml(va, vb))

            # Match eml(..., ONE) = exp(...)
            if is_one(b) and new_circ.left[a] >= 0:
                ca, inner_harm = new_circ.left[a], new_circ.right[a]
                # Pattern: eml(eml(c, eml(eml(c, x), ONE)), ONE) -> x
                # Covers both exp(Log_c(x)) -> x and 1/(1/x) -> x (when c = -inf).
                if (is_safe_c(ca) or is_neg_inf(ca)) and new_circ.left[inner_harm] >= 0:
                    shift, harm_one = new_circ.left[inner_harm], new_circ.right[inner_harm]
                    if is_one(harm_one) and new_circ.left[shift] >= 0:
                        c2, x = new_circ.left[shift], new_circ.right[shift]
                        if c2 == ca:
                            changed = True
                            return x

            # Match Log_c(exp(x)) -> x when safe
            if new_circ.left[b] >= 0 and (is_safe_c(a) or is_neg_inf(a)):
                inner_shift, b_one = new_circ.left[b], new_circ.right[b]
                if is_one(b_one) and new_circ.left[inner_shift] >= 0:
                    c2, inner_exp = new_circ.left[inner_shift], new_circ.right[inner_shift]
                    if c2 == a and new_circ.left[inner_exp] >= 0:
                        x, exp_one = new_circ.left[inner_exp], new_circ.right[inner_exp]
                        if is_one(exp_one) and (assume_bounded_real_logs or x in bounded_principal):
                            changed = True
                            return x

            res = new_circ.gate(a, b)
            # Mark Log_c(...) outputs as principal-strip bounded if input wasn't huge.
            if new_circ.left[b] >= 0 and is_safe_c(a):
                inner_shift, b_one = new_circ.left[b], new_circ.right[b]
                if is_one(b_one) and new_circ.left[inner_shift] >= 0 and new_circ.left[inner_shift] == a:
                    bounded_principal.add(res)
            return res

        for node in _topo_order(current_circ, current_roots):
            if node == current_circ.one_node:
                continue
            if node in current_circ.constant_leaves:
                mapped = new_circ.const(current_circ.constant_leaves[node])
                if mapped == new_circ.one_node:
                    changed = True
                node_map[node] = mapped
            elif current_circ.left[node] < 0:
                node_map[node] = new_circ.input(leaf_symbol(current_circ, node))
            else:
                a = node_map[current_circ.left[node]]
                b = node_map[current_circ.right[node]]
                node_map[node] = rewrite_gate(a, b)

        next_roots = [node_map[r] for r in current_roots]
        # Prune dead nodes by compacting reachable subgraph.
        if not changed:
            break
        current_circ, current_roots = new_circ, next_roots

    # Final reachability compaction so unused rewritten nodes are dropped.
    compact = EMLCircuit()
    cmap = {}
    for node in _topo_order(current_circ, current_roots):
        if node == current_circ.one_node:
            cmap[node] = compact.one_node
        elif node in current_circ.constant_leaves:
            cmap[node] = compact.const(current_circ.constant_leaves[node])
        elif current_circ.left[node] < 0:
            cmap[node] = compact.input(leaf_symbol(current_circ, node))
        else:
            cmap[node] = compact.gate(cmap[current_circ.left[node]], cmap[current_circ.right[node]])
    final_roots = [cmap[r] for r in current_roots]
    const_fn = (lambda n: compact.constant_leaves[n]) if fold_constants else None
    return compact, final_roots, const_fn


# ------------------------------------------------------------------ Pass 1: High-level combined-step compiler

class Expr:
    """Symbolic expression node lowered via combined exponential, geometric, and harmonic steps."""

    def __init__(self, compiler, op, args=(), value=None):
        self._compiler = compiler
        self.op = op
        self.args = args
        self.value = value  # complex value for 'const', symbol int for 'var'

    def __add__(self, other):
        return self._compiler.add(self, self._compiler._coerce(other))

    def __radd__(self, other):
        return self._compiler.add(self._compiler._coerce(other), self)

    def __sub__(self, other):
        return self._compiler.sub(self, self._compiler._coerce(other))

    def __rsub__(self, other):
        return self._compiler.sub(self._compiler._coerce(other), self)

    def __mul__(self, other):
        return self._compiler.mul(self, self._compiler._coerce(other))

    def __rmul__(self, other):
        return self._compiler.mul(self._compiler._coerce(other), self)

    def __truediv__(self, other):
        return self._compiler.div(self, self._compiler._coerce(other))

    def __rtruediv__(self, other):
        return self._compiler.div(self._compiler._coerce(other), self)

    def __neg__(self):
        return self._compiler.neg(self)

    def __pow__(self, exponent):
        if isinstance(exponent, (int, float, complex)):
            return self._compiler.pow_const(self, complex(exponent))
        return self._compiler.exp(self._compiler.mul(self._compiler.log(self), exponent))


class ExprCompiler:
    """Builds high-level expressions and compiles them with combined exponential/geometric/harmonic steps."""

    def __init__(self, assume_bounded_real=True):
        self.assume_bounded_real = assume_bounded_real
        self._consts = {}
        self._vars = {}
        self._intern = {}

    def _coerce(self, value):
        return value if isinstance(value, Expr) else self.const(value)

    def _make(self, op, *args):
        key = (op, args)
        node = self._intern.get(key)
        if node is None:
            node = Expr(self, op, args)
            self._intern[key] = node
        return node

    def const(self, value):
        z = complex(value)
        words = model.complex_to_words(z)
        node = self._consts.get(words)
        if node is None:
            node = Expr(self, "const", (), value=z)
            self._consts[words] = node
        return node

    def var(self, symbol):
        assert symbol >= 1, "symbol 0 is reserved for hardware constant 1"
        node = self._vars.get(symbol)
        if node is None:
            node = Expr(self, "var", (), value=symbol)
            self._vars[symbol] = node
        return node

    def eml(self, a, b):
        a, b = self._coerce(a), self._coerce(b)
        if a.op == "const" and b.op == "const":
            return self.const(_exact_eml(a.value, b.value))
        return self._make("eml", a, b)

    def exp(self, x):
        x = self._coerce(x)
        if x.op == "const":
            return self.const(_exact_exp(x.value))
        if x.op == "log":
            return x.args[0]
        return self._make("exp", x)

    def log(self, x):
        x = self._coerce(x)
        if x.op == "const":
            return self.const(_exact_log(x.value))
        if x.op == "exp" and self.assume_bounded_real:
            return x.args[0]
        if x.op == "mul":
            return self.add(self.log(x.args[0]), self.log(x.args[1]))
        if x.op == "div":
            return self.sub(self.log(x.args[0]), self.log(x.args[1]))
        if x.op == "inv" and self.assume_bounded_real:
            return self.neg(self.log(x.args[0]))
        if x.op == "pow" and self.assume_bounded_real:
            base, power = x.args
            return self.mul(power, self.log(base))
        return self._make("log", x)

    def neg(self, x):
        x = self._coerce(x)
        if x.op == "const":
            return self.const(-x.value)
        if x.op == "neg":
            return x.args[0]
        if x.op == "sub":
            return self.sub(x.args[1], x.args[0])
        return self._make("neg", x)

    def inv(self, x):
        x = self._coerce(x)
        if x.op == "const":
            return self.const(1.0 / x.value if x.value != 0 else complex(math.inf, 0.0))
        if x.op == "inv":
            return x.args[0]
        if x.op == "exp":
            return self.exp(self.neg(x.args[0]))
        if x.op == "div":
            return self.div(x.args[1], x.args[0])
        return self._make("inv", x)

    def add(self, a, b):
        a, b = self._coerce(a), self._coerce(b)
        if a.op == "const" and b.op == "const":
            return self.const(a.value + b.value)
        if a.op == "const" and a.value == 0:
            return b
        if b.op == "const" and b.value == 0:
            return a
        if b.op == "neg":
            return self.sub(a, b.args[0])
        if a.op == "neg":
            return self.sub(b, a.args[0])
        # Keep constants on the right so `eml(Log(x), const(exp(-c)))` needs 1 gate after Log(x).
        if a.op == "const" and b.op != "const":
            a, b = b, a
        return self._make("add", a, b)

    def sub(self, a, b):
        a, b = self._coerce(a), self._coerce(b)
        if a.op == "const" and b.op == "const":
            return self.const(a.value - b.value)
        if b.op == "const" and b.value == 0:
            return a
        if a.op == "const" and a.value == 0:
            return self.neg(b)
        if b.op == "neg":
            return self.add(a, b.args[0])
        if a is b:
            return self.const(0.0)
        return self._make("sub", a, b)

    def mul(self, a, b):
        a, b = self._coerce(a), self._coerce(b)
        if a.op == "const" and b.op == "const":
            return self.const(a.value * b.value)
        if (a.op == "const" and a.value == 0) or (b.op == "const" and b.value == 0):
            return self.const(0.0)
        if a.op == "const" and a.value == 1:
            return b
        if b.op == "const" and b.value == 1:
            return a
        if a.op == "const" and a.value == -1:
            return self.neg(b)
        if b.op == "const" and b.value == -1:
            return self.neg(a)
        # Exponential * Exponential -> exp(a + b)
        if a.op == "exp" and b.op == "exp":
            return self.exp(self.add(a.args[0], b.args[0]))
        # Harmonic * Geometric -> Division
        if b.op == "inv":
            return self.div(a, b.args[0])
        if a.op == "inv":
            return self.div(b, a.args[0])
        # Constant scaling folds into one constant-mul step; put constant on left.
        if b.op == "const" and a.op != "const":
            a, b = b, a
        if a.op == "const" and b.op == "mul" and b.args[0].op == "const":
            return self.mul(self.const(a.value * b.args[0].value), b.args[1])
        return self._make("mul", a, b)

    def div(self, a, b):
        a, b = self._coerce(a), self._coerce(b)
        if a.op == "const" and b.op == "const":
            return self.const(a.value / b.value)
        if b.op == "const" and b.value == 1:
            return a
        if b.op == "const" and b.value == -1:
            return self.neg(a)
        if a.op == "const" and a.value == 0:
            return self.const(0.0)
        if a.op == "const" and a.value == 1:
            return self.inv(b)
        if b.op == "const":
            return self.mul(self.const(1.0 / b.value), a)
        if a.op == "exp" and b.op == "exp":
            return self.exp(self.sub(a.args[0], b.args[0]))
        if b.op == "inv":
            return self.mul(a, b.args[0])
        return self._make("div", a, b)

    def pow_const(self, x, exponent):
        x = self._coerce(x)
        p = complex(exponent)
        if x.op == "const":
            return self.const(x.value ** p)
        if p == 0:
            return self.const(1.0)
        if p == 1:
            return x
        if p == -1:
            return self.inv(x)
        if p == 2:
            # mul(x, x) handles x = 0 cleanly at the same 8-gate cost.
            return self.mul(x, x)
        if x.op == "exp" and self.assume_bounded_real:
            return self.exp(self.mul(p, x.args[0]))
        return self._make("pow", x, self.const(p))

    def sqrt(self, x):
        return self.pow_const(x, 0.5)

    def rsqrt(self, x):
        return self.pow_const(x, -0.5)

    # -------------------------------------------------------------- ML / compute helpers

    def sum_tree(self, items):
        items = [self._coerce(x) for x in items]
        assert items, "sum_tree needs at least one element"
        while len(items) > 1:
            next_level = [self.add(items[i], items[i + 1]) for i in range(0, len(items) - 1, 2)]
            if len(items) % 2:
                next_level.append(items[-1])
            items = next_level
        return items[0]

    def prod_tree(self, items):
        items = [self._coerce(x) for x in items]
        assert items, "prod_tree needs at least one element"
        while len(items) > 1:
            next_level = [self.mul(items[i], items[i + 1]) for i in range(0, len(items) - 1, 2)]
            if len(items) % 2:
                next_level.append(items[-1])
            items = next_level
        return items[0]

    def dot(self, xs, ws):
        return self.sum_tree([self.mul(x, w) for x, w in zip(xs, ws)])

    def sigmoid(self, x):
        return self.inv(self.add(1.0, self.exp(self.neg(x))))

    def tanh(self, x):
        return self.sub(1.0, self.div(2.0, self.add(self.exp(self.mul(2.0, x)), 1.0)))

    def silu(self, x):
        x = self._coerce(x)
        return self.mul(x, self.sigmoid(x))

    def fast_gelu(self, x):
        x = self._coerce(x)
        return self.mul(x, self.sigmoid(self.mul(1.702, x)))

    def gelu(self, x):
        x = self._coerce(x)
        k = math.sqrt(2.0 / math.pi)
        x3 = self.mul(self.mul(x, x), x)
        inner = self.mul(k, self.add(x, self.mul(0.044715, x3)))
        return self.mul(self.mul(0.5, x), self.add(1.0, self.tanh(inner)))

    def softmax(self, xs):
        exps = [self.exp(x) for x in xs]
        total = self.sum_tree(exps)
        return [self.div(e, total) for e in exps]

    def rmsnorm(self, xs, eps=1e-5):
        n = len(xs)
        mean_sq = self.mul(1.0 / n, self.sum_tree([self.mul(x, x) for x in xs]))
        inv_rms = self.rsqrt(self.add(mean_sq, eps))
        return [self.mul(x, inv_rms) for x in xs]

    def layernorm(self, xs, eps=1e-5):
        n = len(xs)
        mean = self.mul(1.0 / n, self.sum_tree(xs))
        centered = [self.sub(x, mean) for x in xs]
        var = self.mul(1.0 / n, self.sum_tree([self.mul(c, c) for c in centered]))
        inv_std = self.rsqrt(self.add(var, eps))
        return [self.mul(c, inv_std) for c in centered]

    def lower(self, roots, optimize=True):
        """Lower a list of `Expr` roots to `(EMLCircuit, root_nodes)`."""
        circuit = EMLCircuit()
        lowerer = _CombinedLowerer(circuit, assume_bounded_real=self.assume_bounded_real)
        root_nodes = [lowerer.val(self._coerce(r)) for r in roots]
        if not optimize:
            return circuit, root_nodes
        opt_circuit, opt_roots, _ = optimize_circuit(
            circuit, root_nodes, assume_bounded_real_logs=self.assume_bounded_real
        )
        return opt_circuit, opt_roots

    def compile(self, roots, lanes=1, latency=12, batch=1, optimize=True):
        circuit, root_nodes = self.lower(roots, optimize=optimize)
        return compile_circuit(
            circuit, root_nodes, lanes=lanes, latency=latency, batch=batch,
            constant_values=(lambda n: circuit.constant_leaves[n]),
            optimize=False,
        )


class _CombinedLowerer:
    """Lowers `Expr` nodes into `EMLCircuit`, caching value/exp/log/shift/harmonic forms."""

    def __init__(self, circuit, assume_bounded_real=True):
        self.c = circuit
        self.assume_bounded_real = assume_bounded_real
        self.neg_inf = circuit.const(NEG_INF)
        self._val = {}
        self._exp_pos = {}
        self._exp_neg = {}
        self._log = {}
        self._log2 = {}
        self._shift1 = {}
        self._neg = {}
        self._inv = {}

    def val(self, expr):
        if expr in self._val:
            return self._val[expr]
        op = expr.op
        if op == "const":
            res = self.c.const(expr.value)
        elif op == "var":
            res = self.c.input(expr.value)
        elif op == "eml":
            res = self.c.gate(self.val(expr.args[0]), self.val(expr.args[1]))
        elif op == "exp":
            res = self.exp_pos(expr.args[0])
        elif op == "log":
            res = self.log(expr.args[0])
        elif op == "neg":
            res = self.neg(expr.args[0])
        elif op == "inv":
            res = self.inv(expr.args[0])
        elif op == "add":
            a, b = expr.args
            if a.op == "const" and a.value == 1.0:
                res = self.c.gate(self.c.const(0.0), self.exp_neg(b))
            else:
                res = self.c.gate(self.log(a), self.exp_neg(b))
        elif op == "sub":
            a, b = expr.args
            if a.op == "const" and a.value == 1.0:
                res = self.c.gate(self.c.const(0.0), self.exp_pos(b))
            else:
                res = self.c.gate(self.log(a), self.exp_pos(b))
        elif op == "mul":
            res = self._lower_mul(expr)
        elif op == "div":
            res = self._lower_div(expr)
        elif op == "pow":
            res = self.exp_pos_from_log(self.log(expr))
        else:
            raise ValueError(f"unknown op {op!r}")
        self._val[expr] = res
        return res

    def exp_pos_from_log(self, log_node):
        return self.c.gate(log_node, self.c.one_node)

    def exp_pos(self, expr):
        if expr in self._exp_pos:
            return self._exp_pos[expr]
        if expr.op == "const":
            res = self.c.const(_exact_exp(expr.value))
        elif expr.op == "neg":
            res = self.exp_neg(expr.args[0])
        elif expr.op == "log":
            res = self.val(expr.args[0])
        else:
            res = self.c.gate(self.val(expr), self.c.one_node)
        self._exp_pos[expr] = res
        return res

    def exp_neg(self, expr):
        if expr in self._exp_neg:
            return self._exp_neg[expr]
        if expr.op == "const":
            res = self.c.const(_exact_exp(-expr.value))
        elif expr.op == "neg":
            res = self.exp_pos(expr.args[0])
        elif expr.op == "log" and expr.args[0].op != "const":
            # exp(-Log(x)) = 1/x in 2 gates!
            res = self.inv(expr.args[0])
        else:
            # 1 / exp(x) = eml(eml(-inf, exp(x)), 1)
            res = self.c.gate(self.c.gate(self.neg_inf, self.exp_pos(expr)), self.c.one_node)
        self._exp_neg[expr] = res
        return res

    def neg(self, expr):
        if expr in self._neg:
            return self._neg[expr]
        if expr.op == "const":
            res = self.c.const(-expr.value)
        elif expr.op == "neg":
            res = self.val(expr.args[0])
        else:
            res = self.c.gate(self.neg_inf, self.exp_pos(expr))
        self._neg[expr] = res
        return res

    def inv(self, expr):
        if expr in self._inv:
            return self._inv[expr]
        if expr.op == "const":
            res = self.c.const(1.0 / expr.value if expr.value != 0 else complex(math.inf, 0.0))
        elif expr.op == "inv":
            res = self.val(expr.args[0])
        elif expr.op == "exp":
            res = self.exp_neg(expr.args[0])
        else:
            res = self.c.gate(self.c.gate(self.neg_inf, self.val(expr)), self.c.one_node)
        self._inv[expr] = res
        return res

    def _log_node(self, node):
        """Return `Log(node)` via `eml(1, eml(eml(1, node), 1))`."""
        return self._log_from_shift1(self.c.gate(self.c.one_node, node))

    def _log_from_shift1(self, shift_node):
        """Convert `e - Log(u)` to `Log(u)` in 2 gates via harmonic step `e^e / u`."""
        harm = self.c.gate(shift_node, self.c.one_node)
        return self.c.gate(self.c.one_node, harm)

    def _const_mul_shift1(self, k, target_node):
        """Return `(c_exp - Log(k * target), c_base)` avoiding the pole `exp(c_base) == Log(k)`."""
        c_base = 1.0 if abs(math.e - _exact_log(k)) > 1e-12 else 2.0
        c_exp = _exact_exp(c_base)
        const_shift = self.c.const(_exact_log(c_exp - _exact_log(k)))
        return self.c.gate(const_shift, target_node), self.c.const(c_base)

    def shift1(self, expr):
        """Returns `e - Log(expr)` in 1 gate (or cached from `mul`)."""
        if expr in self._shift1:
            return self._shift1[expr]
        if expr.op == "const":
            res = self.c.const(math.e - _exact_log(expr.value))
        elif expr.op == "mul":
            a, b = expr.args
            if a.op == "const" and abs(math.e - _exact_log(a.value)) > 1e-12:
                res, _ = self._const_mul_shift1(a.value, self.val(b))
            else:
                res = self.c.gate(self._log_node(self.shift1(a)), self.val(b))
        else:
            res = self.c.gate(self.c.one_node, self.val(expr))
        self._shift1[expr] = res
        return res

    def log(self, expr):
        if expr in self._log:
            return self._log[expr]
        if expr.op == "const":
            res = self.c.const(_exact_log(expr.value))
        elif expr.op == "exp" and self.assume_bounded_real:
            res = self.val(expr.args[0])
        elif expr.op == "mul":
            a, b = expr.args
            if a.op == "const" and abs(math.e - _exact_log(a.value)) <= 1e-12:
                s, c_node = self._const_mul_shift1(a.value, self.val(b))
                res = self.c.gate(c_node, self.c.gate(s, self.c.one_node))
            else:
                res = self._log_from_shift1(self.shift1(expr))
        elif expr.op == "div" and expr.args[0].op == "const":
            k = expr.args[0].value
            if k != 1.0 and k != 0.0:
                res = self.c.gate(self.c.const(_exact_log(_exact_log(k))), self.val(expr.args[1]))
            else:
                res = self.c.gate(self.neg_inf, self.val(expr.args[1]))
        elif expr.op == "div" and expr.args[0] in self._log:
            res = self.c.gate(self.log2(expr.args[0]), self.val(expr.args[1]))
        elif expr.op == "pow":
            base, p_expr = expr.args
            s, c_node = self._const_mul_shift1(p_expr.value, self.log(base))
            log_scaled = self.c.gate(c_node, self.c.gate(s, self.c.one_node))
            res = self.c.gate(log_scaled, self.c.one_node)
        else:
            res = self._log_from_shift1(self.shift1(expr))
        self._log[expr] = res
        return res

    def log2(self, expr):
        if expr in self._log2:
            return self._log2[expr]
        res = self._log_node(self.log(expr))
        self._log2[expr] = res
        return res

    def _lower_mul(self, expr):
        return self.exp_pos_from_log(self.log(expr))

    def _lower_div(self, expr):
        a, b = expr.args
        # Constant numerator k / b takes only 2 gates!
        if a.op == "const":
            return self.exp_pos_from_log(self.log(expr))
        # If log(a) is already computed (e.g. a = exp(u) or mul/div), a / b takes 5 gates from log(a).
        if a.op == "exp" or a in self._log:
            return self.exp_pos_from_log(self.c.gate(self.log2(a), self.val(b)))
        # General safe a / b: mul(a, inv(b)) handles a = 0 cleanly.
        inv_b = self.inv(b)
        s_div = self.c.gate(self._log_node(self.shift1(a)), inv_b)
        log_div = self._log_from_shift1(s_div)
        self._shift1[expr] = s_div
        self._log[expr] = log_div
        return self.exp_pos_from_log(log_div)


# ------------------------------------------------------------------ Pass 3: Scheduling & slot allocation

def compile_circuit(circuit, roots, lanes=1, latency=12, batch=1, constant_values=None,
                    optimize=True, assume_bounded_real_logs=False):
    """`constant_values(node) -> complex` gives folded constants; None runs them on the core."""
    if optimize and constant_values is not None:
        circuit, roots, constant_values = optimize_circuit(
            circuit, roots, constant_values=constant_values,
            assume_bounded_real_logs=assume_bounded_real_logs,
        )

    program = Program(lanes, latency, batch)
    constant_leaves = getattr(circuit, "constant_leaves", {})
    gates = reachable_gates(circuit, roots)
    folded = constant_nodes(circuit, gates) if (constant_values or constant_leaves) else set()
    computed = [node for node in gates if node not in folded]
    computed_set = set(computed)

    consumers = {node: [] for node in computed}
    for node in computed:
        for operand in (circuit.left[node], circuit.right[node]):
            if operand in consumers:
                consumers[operand].append(node)
    height = {}
    for node in reversed(computed):
        height[node] = 1 + max((height[consumer] for consumer in consumers[node]), default=0)

    # ---- schedule: list scheduling into bundles (longest remaining chain first, then fanout)
    bundle_latency = program.bundle_latency
    pending = {node: len({circuit.left[node], circuit.right[node]} & computed_set) for node in computed}
    ready = [(-height[node], -len(consumers[node]), node) for node in computed if pending[node] == 0]
    heapq.heapify(ready)
    arrivals = {}  # bundle -> nodes whose results arrive then
    issue_bundle = {}
    bundle = 0
    while len(issue_bundle) < len(computed):
        for node in arrivals.pop(bundle, []):
            for consumer in set(consumers[node]):
                pending[consumer] -= 1
                if pending[consumer] == 0:
                    heapq.heappush(ready, (-height[consumer], -len(consumers[consumer]), consumer))
        for _ in range(min(lanes, len(ready))):
            _, _, node = heapq.heappop(ready)
            issue_bundle[node] = bundle
            arrivals.setdefault(bundle + bundle_latency, []).append(node)
        bundle += 1
    bundle_count = max(issue_bundle.values(), default=-1) + 1

    # ---- slots: a value lives from its arrival bundle to its last reader's issue bundle.
    root_set = set(roots)
    last_read = {}
    for node in computed:
        for operand in (circuit.left[node], circuit.right[node]):
            last_read[operand] = max(last_read.get(operand, -1), issue_bundle[node])
    end_of_program = bundle_count + bundle_latency

    def resolve_constant_value(node):
        if node in constant_leaves:
            return constant_leaves[node]
        return constant_values(node)

    preloaded = []  # (node, value source) for leaves and folded constants that gates read
    for node in sorted(last_read):
        if node in computed_set:
            continue
        if _is_one_leaf(circuit, node, constant_leaves):
            continue
        preloaded.append(node)
    for root in roots:
        if root not in computed_set and root not in preloaded and not _is_one_leaf(circuit, root, constant_leaves):
            preloaded.append(root)

    slot_of = {}
    free_slots = []
    next_slot = [1]

    def take_slot():
        if free_slots:
            return heapq.heappop(free_slots)
        next_slot[0] += 1
        return next_slot[0] - 1

    # Preloaded values occupy slots from the start; release them after their last reader.
    # Constants that quantize to the same words share one read-only slot (or ONE_SLOT for 1.0).
    release_at = {}
    const_slot_by_words = {ONE_WORDS: ONE_SLOT}
    const_canon_node = {}
    canon_of = {}
    const_last_use = {}
    for node in preloaded:
        last = end_of_program if node in root_set else last_read[node]
        if circuit.left[node] < 0 and node not in constant_leaves:
            slot_of[node] = take_slot()
            release_at.setdefault(last + 1, []).append(slot_of[node])
            program.input_slots[leaf_symbol(circuit, node)] = slot_of[node]
        else:
            words = model.complex_to_words(resolve_constant_value(node))
            shared_slot = const_slot_by_words.get(words)
            if shared_slot is None:
                shared_slot = take_slot()
                const_slot_by_words[words] = shared_slot
                const_canon_node[shared_slot] = node
                program.constant_slots[shared_slot] = words
            slot_of[node] = shared_slot
            if shared_slot != ONE_SLOT:
                canon_of[node] = const_canon_node[shared_slot]
                const_last_use[shared_slot] = max(const_last_use.get(shared_slot, -1), last)

    for shared_slot, last in const_last_use.items():
        release_at.setdefault(last + 1, []).append(shared_slot)

    by_arrival = sorted(computed, key=lambda node: (issue_bundle[node] + bundle_latency, issue_bundle[node]))
    arrival_index = 0
    for current in range(end_of_program + 1):
        for slot in release_at.pop(current, []):
            heapq.heappush(free_slots, slot)
        while arrival_index < len(by_arrival) and issue_bundle[by_arrival[arrival_index]] + bundle_latency == current:
            node = by_arrival[arrival_index]
            arrival_index += 1
            slot_of[node] = take_slot()
            last = end_of_program if node in root_set else last_read.get(node, current)
            # Freed after the last read: the slot is written only by a later arrival.
            release_at.setdefault(max(last, current) + 1, []).append(slot_of[node])
    program.slot_count = next_slot[0]

    def is_one_operand(operand):
        if _is_one_leaf(circuit, operand, constant_leaves):
            return True
        return operand in slot_of and slot_of[operand] == ONE_SLOT

    def operand_slot(operand):
        return ONE_SLOT if is_one_operand(operand) else slot_of[operand]

    def operand_tag(operand):
        if is_one_operand(operand):
            return ONE_TAG
        return canon_of.get(operand, operand)

    program.bundles = [[] for _ in range(bundle_count)]
    for node in computed:
        left, right = circuit.left[node], circuit.right[node]
        program.bundles[issue_bundle[node]].append(Instruction(
            slot_of[node], operand_slot(left), operand_slot(right), node, operand_tag(left), operand_tag(right)))
    program.output_slots = [operand_slot(root) for root in roots]
    program.slot_tags = dict(const_canon_node)
    for node in preloaded:
        if circuit.left[node] < 0 and node not in constant_leaves:
            program.slot_tags[slot_of[node]] = node
    program.output_tags = [operand_tag(root) for root in roots]
    return program


def run(program, leaf_values_per_context):
    """Execute cycle by cycle. leaf_values_per_context: one {leaf symbol: complex} per context.
    Returns, per context, the output words. Asserts the schedule never reads a stale slot."""
    assert len(leaf_values_per_context) == program.batch
    registers = []
    tags = []  # which circuit node each slot holds, to catch a read of the wrong value
    for leaf_values in leaf_values_per_context:
        slots = [None] * program.slot_count
        slots[ONE_SLOT] = ONE_WORDS
        for symbol, slot in program.input_slots.items():
            slots[slot] = model.complex_to_words(leaf_values[symbol])
        for slot, words in program.constant_slots.items():
            slots[slot] = words
        registers.append(slots)
        slot_tags = [None] * program.slot_count
        slot_tags[ONE_SLOT] = ONE_TAG
        for slot, node in program.slot_tags.items():
            slot_tags[slot] = node
        tags.append(slot_tags)

    in_flight = {}  # completion cycle -> [(context, slot, words)]
    for bundle_index, bundle in enumerate(program.bundles):
        for context in range(program.batch):
            cycle = bundle_index * program.batch + context
            # Results landing this cycle are written first: that is the bypass.
            for context_done, slot, words, node in in_flight.pop(cycle, []):
                registers[context_done][slot] = words
                tags[context_done][slot] = node
            for instruction in bundle:
                operands = []
                for slot, expected in ((instruction.first_operand, instruction.first_node),
                                       (instruction.second_operand, instruction.second_node)):
                    assert tags[context][slot] == expected, f"slot {slot} holds {tags[context][slot]}, not {expected}"
                    operands.append(registers[context][slot])
                in_flight.setdefault(cycle + program.latency, []).append(
                    (context, instruction.destination, model.eml(*operands), instruction.node))
    for cycle in sorted(in_flight):
        for context, slot, words, node in in_flight[cycle]:
            registers[context][slot] = words
            tags[context][slot] = node
    for context in range(program.batch):
        for slot, expected in zip(program.output_slots, program.output_tags):
            assert tags[context][slot] == expected, f"output slot {slot} overwritten"
    return [[registers[context][slot] for slot in program.output_slots] for context in range(program.batch)]
