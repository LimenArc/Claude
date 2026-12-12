"""Reads a web_search call out of a model's reply, the same way the app does (ToolCalls.kt). Shared test cases: toolcall_cases.json."""
import json, re

def parse(text):
    """Returns ("none", None) when the reply has no tool call, ("ok", query) for a valid call, ("bad", None) for a broken one."""
    i = text.find("<tool_call>")
    if i < 0:
        # a bare JSON call with the tags left off still counts
        m = re.search(r'\{\s*"name"\s*:\s*"web_search"', text)
        if not m: return ("none", None)
        body = text[m.start():]
    else:
        body = text[i + len("<tool_call>"):]
        j = body.find("</tool_call>")
        if j >= 0: body = body[:j]
    body = body.strip()
    q = None
    if body.startswith("{"):
        # the first complete JSON object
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
        if end < 0: return ("bad", None)
        try: o = json.loads(body[:end + 1])
        except ValueError: return ("bad", None)
        if not isinstance(o, dict) or o.get("name") != "web_search": return ("bad", None)
        a = o.get("arguments")
        if isinstance(a, str):
            try: a = json.loads(a)
            except ValueError: return ("bad", None)
        if isinstance(a, dict) and isinstance(a.get("query"), str): q = a["query"]
    else:
        # the XML form some Qwen templates use: <function=web_search><parameter=query>...</parameter></function>
        m = re.match(r"<function=([\w.-]+)>\s*<parameter=query>\s*(.*?)\s*</parameter>", body, re.S)
        if not m or m.group(1) != "web_search": return ("bad", None)
        q = m.group(2)
    if q is None: return ("bad", None)
    q = " ".join(q.split())
    if not q or len(q) > 200: return ("bad", None)
    return ("ok", q)

if __name__ == "__main__":
    import os, sys
    cases = json.load(open(os.path.join(os.path.dirname(__file__), "toolcall_cases.json")))
    bad = 0
    for c in cases:
        got = list(parse(c["text"]))
        if got != [c["status"], c.get("query")]: bad += 1; print("FAIL", c, got)
    print(f"{len(cases) - bad}/{len(cases)} tool-call cases pass")
    sys.exit(1 if bad else 0)
