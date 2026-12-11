"""Compare a resolved configuration with a recorded one, key by key.

Pure JSON comparison: it does not import Palintropos and runs nothing.

    tropoi inspect DOC --json > resolved.json
    python3 -I tools/compare_config.py resolved.json RECORDED_config.json [--ignore KEY ...]

resolved.json is the output of `tropoi inspect --json` (its "config" member
is used); the recorded file is a capsule's config.json (its "config" member
if it has one, else the whole object). Prints every differing, missing or
extra key; exit status 0 when there is none.
"""
import json
import math
import sys


def load(path, member):
    data = json.load(open(path, encoding="utf-8"))
    return data.get(member, data) if isinstance(data, dict) else data


def walk(a, b, here, out, ignore):
    if here.lstrip(".") in ignore:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{here}.{k}"
            if p.lstrip(".") in ignore:
                continue
            if k not in a:
                out.append(f"{p.lstrip('.')}: only recorded = {b[k]!r}")
            elif k not in b:
                out.append(f"{p.lstrip('.')}: only resolved = {a[k]!r}")
            else:
                walk(a[k], b[k], p, out, ignore)
        return
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{here}[{i}]", out, ignore)
        return
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) and not isinstance(b, bool):
        if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            return
    elif a == b:
        return
    out.append(f"{here.lstrip('.')}: resolved {a!r} != recorded {b!r}")


def main(argv):
    ignore = set()
    args = []
    it = iter(argv)
    for x in it:
        if x == "--ignore":
            ignore.add(next(it))
        else:
            args.append(x)
    resolved, recorded = load(args[0], "config"), load(args[1], "config")
    out = []
    walk(resolved, recorded, "", out, ignore)
    for line in out:
        print(line)
    print(f"{len(out)} difference(s)" + (f" (ignored: {sorted(ignore)})" if ignore else ""))
    return 1 if out else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
