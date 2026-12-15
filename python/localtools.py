"""The Fold's calculator, the same way the app does it (LocalTools.kt). Shared test cases: calc_cases.json."""
import math, re
from decimal import Decimal, Context, ROUND_HALF_UP

class CalcError(Exception): pass

def normalize(s):
    t = s.lower().replace("×", "*").replace("÷", "/").replace("−", "-").replace("**", "^")
    t = re.sub(r"(?<=\d),(?=\d{3}(\D|$))", "", t)
    t = re.sub(r"\bof\b", "*", t)
    t = re.sub(r"\btimes\b", "*", t); t = re.sub(r"\bplus\b", "+", t); t = re.sub(r"\bminus\b", "-", t)
    t = re.sub(r"\bdivided by\b", "/", t)
    t = t.replace("$", "").replace("€", "").replace("£", "")
    t = t.strip()
    if t.endswith("="): t = t[:-1]
    return t.strip()

class _Calc:
    def __init__(self, s): self.s, self.i, self.depth = s, 0, 0
    def run(self):
        v = self.expr(); self.skip()
        if self.i < len(self.s): raise CalcError("unexpected '%s'" % self.s[self.i])
        if math.isnan(v) or math.isinf(v): raise CalcError("the result isn't a finite number")
        return v
    def skip(self):
        while self.i < len(self.s) and self.s[self.i].isspace(): self.i += 1
    def eat(self, c):
        self.skip()
        if self.i < len(self.s) and self.s[self.i] == c: self.i += 1; return True
        return False
    def word(self, w):
        self.skip(); s, i = self.s, self.i
        if s.startswith(w, i) and (i + len(w) >= len(s) or not s[i + len(w)].isalpha()): self.i += len(w); return True
        return False
    def expr(self):
        self.depth += 1
        if self.depth > 60: raise CalcError("too deeply nested")
        v = self.term()
        while True:
            if self.eat("+"): v += self.term()
            elif self.eat("-"): v -= self.term()
            else: break
        self.depth -= 1
        return v
    def term(self):
        v = self.unary()
        while True:
            self.skip(); s, i = self.s, self.i
            if self.eat("*"): v *= self.unary()
            elif self.eat("/"):
                d = self.unary()
                if d == 0: raise CalcError("division by zero")
                v /= d
            elif self.word("mod"):
                d = self.unary()
                if d == 0: raise CalcError("division by zero")
                v = v - d * math.floor(v / d)
            elif i < len(s) and (s[i] == "(" or s[i].isalpha() or s[i].isdigit() or s[i] == "."): v *= self.unary()
            else: break
        return v
    def unary(self):
        if self.eat("-"): return -self.unary()
        if self.eat("+"): return self.unary()
        return self.power()
    def power(self):
        b = self.postfix()
        if self.eat("^"):
            e = self.unary()
            try: return math.pow(b, e)
            except (OverflowError, ValueError): return float("nan")
        return b
    def postfix(self):
        v = self.primary()
        while True:
            if self.eat("%"): v /= 100.0
            elif self.eat("!"):
                if v < 0 or v != math.floor(v): raise CalcError("factorial needs a whole number")
                if v > 170: raise CalcError("factorial too large")
                v = float(math.factorial(int(v)))
            else: break
        return v
    def primary(self):
        self.skip(); s = self.s
        if self.i >= len(s): raise CalcError("the expression ends too early")
        c = s[self.i]
        if c == "(":
            self.i += 1; v = self.expr()
            if not self.eat(")"): raise CalcError("missing )")
            return v
        if c.isdigit() or c == ".":
            st = self.i
            while self.i < len(s) and (s[self.i].isdigit() or s[self.i] == "."): self.i += 1
            i = self.i
            if i < len(s) and s[i] == "e" and i + 1 < len(s) and (s[i + 1].isdigit() or (s[i + 1] in "+-" and i + 2 < len(s) and s[i + 2].isdigit())):
                self.i += 2
                while self.i < len(s) and s[self.i].isdigit(): self.i += 1
            try: return float(s[st:self.i])
            except ValueError: raise CalcError("bad number " + s[st:self.i])
        if c.isalpha():
            st = self.i
            while self.i < len(s) and s[self.i].isalpha(): self.i += 1
            name = s[st:self.i]
            if name == "pi": return math.pi
            if name == "e": return math.e
            if not self.eat("("): raise CalcError("unknown word '%s'" % name)
            a = [self.expr()]
            while self.eat(","): a.append(self.expr())
            if not self.eat(")"): raise CalcError("missing )")
            def one():
                if len(a) != 1: raise CalcError(name + " takes one number")
                return a[0]
            def pos(x):
                if x <= 0: raise CalcError("log of zero or less")
                return x
            if name == "sqrt":
                x = one()
                if x < 0: raise CalcError("square root of a negative number")
                return math.sqrt(x)
            f = {"cbrt": lambda: math.copysign(abs(one()) ** (1 / 3), one()), "abs": lambda: abs(one()),
                 "sin": lambda: math.sin(one()), "cos": lambda: math.cos(one()), "tan": lambda: math.tan(one()),
                 "asin": lambda: math.asin(one()), "acos": lambda: math.acos(one()), "atan": lambda: math.atan(one()),
                 "ln": lambda: math.log(pos(one())), "exp": lambda: math.exp(one()),
                 "log": lambda: math.log(a[0]) / math.log(a[1]) if len(a) == 2 else math.log10(pos(one())),
                 "floor": lambda: float(math.floor(one())), "ceil": lambda: float(math.ceil(one())),
                 "round": lambda: float(Decimal(a[0]).quantize(Decimal(1).scaleb(-max(0, min(12, int(a[1])))), rounding=ROUND_HALF_UP)) if len(a) == 2
                          else float(Decimal(one()).quantize(Decimal(1), rounding=ROUND_HALF_UP)),
                 "min": lambda: min(a), "max": lambda: max(a)}.get(name)
            if not f: raise CalcError("unknown function '%s'" % name)
            return f()
        raise CalcError("unexpected '%s'" % c)

def calc(expression):
    if len(expression) > 200: raise CalcError("expression too long")
    return _Calc(normalize(expression)).run()

def fmt(x):
    if x == 0: return "0"
    if x == math.floor(x) and abs(x) < 1e15: return str(int(x))
    if abs(x) >= 1e15 or abs(x) < 1e-6:
        m, e = ("%.11e" % x).split("e")
        return m.rstrip("0").rstrip(".") + "e" + str(int(e))
    d = Context(prec=12, rounding=ROUND_HALF_UP).plus(Decimal(x)).normalize()
    return format(d, "f")

if __name__ == "__main__":
    import json, os, sys
    cases = json.load(open(os.path.join(os.path.dirname(__file__), "calc_cases.json")))
    bad = 0
    for c in cases:
        try: got = calc(c["expr"]); err = None
        except CalcError as e: got, err = None, str(e)
        if "error" in c:
            if err is None: bad += 1; print("FAIL want error", c, got)
        elif err is not None or abs(got - c["value"]) > 1e-9 * max(1, abs(c["value"])): bad += 1; print("FAIL", c, got, err)
        elif "text" in c and fmt(got) != c["text"]: bad += 1; print("FAIL fmt", c, fmt(got))
    print(f"{len(cases) - bad}/{len(cases)} calculator cases pass")
    sys.exit(1 if bad else 0)
