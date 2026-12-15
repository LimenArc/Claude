"""Reads a web_search call out of a model's reply, the same way the app does (ToolCalls.kt). Shared test cases: toolcall_cases.json."""
import json, re

# Questions about what's true now. The 4B model answers some of these from memory (wrongly) instead of searching,
# so the app starts its reply with the opening of a search call and lets the model write the query.
LEAD = "<tool_call>\n<function=web_search>\n<parameter=query>\n"
RECENT = re.compile(r"\b(latest|newest|most recent|recent(ly)?|current(ly)?|now|nowadays|today|tonight|yesterday|tomorrow|"
                    r"this (week|weekend|month|year|season)|last (night|week|weekend)|news|headlines?|weather|forecast|"
                    r"scores?|standings|stock price|price of|exchange rate|who won|still alive|20(2[5-9]|[3-9]\d))\b", re.I)

def wants_search(question):
    return bool(RECENT.search(question))

NAMES = ("web_search", "calculator", "current_time", "notes")
BARE = re.compile(r'\{\s*"name"\s*:\s*"(' + "|".join(NAMES) + r')"')

def _squash(q): return " ".join(q.split())

def check(name, a):
    """Same rules as ToolCalls.check in the app. Returns ("ok", name, args) or ("bad", None, None)."""
    bad = ("bad", None, None)
    if name == "web_search":
        q = _squash(a.get("query", "")) if isinstance(a.get("query"), str) else ""
        return ("ok", name, {"query": q}) if q and len(q) <= 200 else bad
    if name == "calculator":
        e = a.get("expression", "").strip() if isinstance(a.get("expression"), str) else ""
        return ("ok", name, {"expression": e}) if e and len(e) <= 200 else bad
    if name == "current_time":
        tz = str(a.get("timezone", "") or "").strip()
        if len(tz) > 64: return bad
        return ("ok", name, {"timezone": tz} if tz else {})
    if name == "notes":
        act = str(a.get("action", "")).strip().lower()
        if act == "save":
            t = str(a.get("text", "")).strip()
            return ("ok", name, {"action": "save", "text": t}) if t and len(t) <= 2000 else bad
        if act == "list": return ("ok", name, {"action": "list"})
        if act == "search":
            q = _squash(str(a.get("query", "")))
            return ("ok", name, {"action": "search", "query": q}) if q and len(q) <= 200 else bad
        return bad
    return bad

def parse_call(text):
    """Returns ("none", None, None), ("bad", None, None) or ("ok", name, args) for any of the app's tools."""
    i = text.find("<tool_call>")
    if i < 0:
        m = BARE.search(text)
        if not m: return ("none", None, None)
        body = text[m.start():]
    else:
        body = text[i + len("<tool_call>"):]
        j = body.find("</tool_call>")
        if j >= 0: body = body[:j]
    body = body.strip()
    args = {}
    if body.startswith("{"):
        depth, end, ins, esc = 0, -1, False, False
        for k, ch in enumerate(body):
            if ins:
                if esc: esc = False
                elif ch == "\\": esc = True
                elif ch == '"': ins = False
            elif ch == '"': ins = True
            elif ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0: end = k; break
        if end < 0: return ("bad", None, None)
        try: o = json.loads(body[:end + 1])
        except ValueError: return ("bad", None, None)
        if not isinstance(o, dict): return ("bad", None, None)
        name = o.get("name") if isinstance(o.get("name"), str) else ""
        a = o.get("arguments")
        if isinstance(a, str):
            try: a = json.loads(a)
            except ValueError: return ("bad", None, None)
        if isinstance(a, dict):
            for k, v in a.items():
                if isinstance(v, bool): args[k] = "true" if v else "false"
                elif isinstance(v, (str, int, float)): args[k] = str(v)
                else: return ("bad", None, None)
    else:
        m = re.match(r"<function=([\w.-]+)>", body)
        if not m: return ("bad", None, None)
        name = m.group(1)
        rest = body[m.end():].split("</function>")[0]
        for p in re.finditer(r"<parameter=([\w.-]+)>\s*(.*?)\s*</parameter>", rest, re.S): args[p.group(1)] = p.group(2)
        if "<parameter=" in rest and not args: return ("bad", None, None)
    return check(name, args)

def parse(text):
    """The web-search view of parse_call: ("none", None), ("ok", query) or ("bad", None). Other tools count as "tool"."""
    st, name, args = parse_call(text)
    if st != "ok": return (st, None)
    if name == "web_search": return ("ok", args["query"])
    return ("tool", None)

if __name__ == "__main__":
    import os, sys
    cases = json.load(open(os.path.join(os.path.dirname(__file__), "toolcall_cases.json")))
    bad = 0
    for c in cases:
        got = list(parse(c["text"]))
        if got != [c["status"], c.get("query")]: bad += 1; print("FAIL", c, got)
    print(f"{len(cases) - bad}/{len(cases)} tool-call cases pass")
    wc = json.load(open(os.path.join(os.path.dirname(__file__), "wants_search_cases.json")))
    for c in wc:
        if wants_search(c["q"]) != c["search"]: bad += 1; print("FAIL wants_search", c)
    print(f"{len(wc)} wants-search cases checked")
    tc = json.load(open(os.path.join(os.path.dirname(__file__), "tool_calls_cases.json")))
    for c in tc:
        got = list(parse_call(c["text"]))
        want = [c["status"], c.get("name"), c.get("args")]
        if got != want: bad += 1; print("FAIL", c, got)
    print(f"{len(tc)} multi-tool cases checked")
    sys.exit(1 if bad else 0)
