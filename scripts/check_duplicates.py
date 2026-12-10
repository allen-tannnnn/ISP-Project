"""Report duplicated widget keys, subheaders, and section calls."""
import ast
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
files = [ROOT / "app.py", *sorted((ROOT / "courtvision").rglob("*.py"))]

keys = defaultdict(list)
headers = defaultdict(list)
defs = defaultdict(list)
app_calls = defaultdict(list)

for path in files:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(ROOT)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            defs[node.name].append(f"{rel}:{node.lineno}")
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "key" and isinstance(kw.value, ast.Constant):
                    keys[kw.value.value].append(f"{rel}:{node.lineno}")
            func = node.func
            if (isinstance(func, ast.Attribute) and func.attr in {"subheader", "header"}
                    and node.args and isinstance(node.args[0], ast.Constant)):
                headers[node.args[0].value].append(f"{rel}:{node.lineno}")
            if path.name == "app.py" and isinstance(func, ast.Name) and func.id.startswith("render_"):
                app_calls[func.id].append(f"{rel}:{node.lineno}")

problems = 0
for title, table in [("widget key", keys), ("subheader", headers),
                     ("function", defs), ("section call in app.py", app_calls)]:
    for name, places in table.items():
        if len(places) > 1:
            problems += 1
            print(f"DUPLICATE {title} {name!r}: {', '.join(places)}")
print("No duplicates found." if not problems else f"{problems} possible duplicate(s).")
sys.exit(1 if problems else 0)