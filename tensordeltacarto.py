"""CPU exact local floating checkpoint delta audit with protected prefixes."""

import math


def _coordinates(flat_index, shape):
    coordinates = []
    for size in reversed(shape):
        flat_index, index = divmod(flat_index, size)
        coordinates.append(index)
    return coordinates[::-1]


def _largest(rows, limit):
    return sorted(rows, key=lambda item: (-item["absolute_delta"], item["tensor"], item["index"]))[
        :limit
    ]


def _block_changes(name, shape, offset, before, after, delta, limit):
    """Resolve boundary ties by row-major position, independent of torch.topk order."""
    values = delta.abs().reshape(-1)
    threshold = values.topk(limit).values[-1]
    above = (values > threshold).nonzero().flatten().tolist()
    tied = (values == threshold).nonzero().flatten()[: limit - len(above)].tolist()
    left = before.reshape(-1)
    right = after.reshape(-1)
    return [
        {
            "tensor": name,
            "index": _coordinates(offset + i, shape),
            "absolute_delta": float(values[i]),
            "before": float(left[i]),
            "after": float(right[i]),
        }
        for i in above + tied
    ]


def compare(before, after, protect=(), max_chunk=262144, allow_change=None, *, top_changes=0):
    import torch
    from safetensors import safe_open

    if type(top_changes) is not int or not 0 <= top_changes <= 100:
        raise ValueError("top_changes must be an integer from 0 to 100")
    if type(max_chunk) is not int or max_chunk < 1:
        raise ValueError("positive chunk size required")
    if isinstance(protect, (str, bytes)) or protect is None:
        raise ValueError("protect requires a collection of prefixes")
    protect = tuple(protect)
    if any(not isinstance(p, str) or not p for p in protect):
        raise ValueError("nonempty prefixes required")
    if allow_change is not None and (
        not isinstance(allow_change, (list, tuple))
        or any(not isinstance(p, str) or not p for p in allow_change)
    ):
        raise ValueError("allow_change must contain nonempty prefixes")
    rows = []
    largest = []
    issues = []
    with (
        safe_open(str(before), framework="pt", device="cpu") as a,
        safe_open(str(after), framework="pt", device="cpu") as b,
    ):
        ka, kb = set(a.keys()), set(b.keys())
        for p in protect:
            if not any(k.startswith(p) for k in ka):
                issues.append({"prefix": p, "type": "unmatched_protected_prefix"})
        if allow_change is not None:
            for p in allow_change:
                if not any(k.startswith(p) for k in ka):
                    issues.append({"prefix": p, "type": "unmatched_allow_prefix"})
        for k in sorted(ka | kb):
            protected = any(k.startswith(p) for p in protect)
            r = {"tensor": k, "protected": protected}
            if k not in ka or k not in kb:
                r["status"] = "added" if k not in ka else "missing"
                issues.append({"tensor": k, "type": r["status"]})
                rows.append(r)
                continue
            x, y = a.get_slice(k), b.get_slice(k)
            shape = x.get_shape()
            if shape != y.get_shape() or x.get_dtype() != y.get_dtype():
                r["status"] = "shape_or_dtype_changed"
                issues.append({"tensor": k, "type": r["status"]})
                rows.append(r)
                continue
            if x.get_dtype() not in ("F16", "F32", "F64", "BF16"):
                r["status"] = "unsupported_dtype"
                issues.append({"tensor": k, "type": r["status"]})
                rows.append(r)
                continue
            total = math.prod(shape)
            count = 0
            sumd = 0.0
            sumx = 0.0
            mx = 0.0
            finite = True
            row = math.prod(shape[1:]) if shape else 1
            if row > max_chunk:
                raise ValueError("single axis-0 row exceeds max_chunk: " + k)

            def blocks():
                if not shape:
                    yield a.get_tensor(k), b.get_tensor(k)
                else:
                    step = max(1, max_chunk // max(row, 1))
                    for i in range(0, shape[0], step):
                        yield x[i : i + step], y[i : i + step]

            offset = 0
            peaks = []
            for v, w in blocks():
                if v.numel() == 0:
                    continue
                if not bool(torch.isfinite(v).all() and torch.isfinite(w).all()):
                    finite = False
                    break
                changed = int((v != w).sum())
                count += changed
                v = v.double()
                w = w.double()
                delta = w - v
                sumd += float((delta * delta).sum())
                sumx += float((v * v).sum())
                mx = max(mx, float(delta.abs().max()))
                if top_changes and changed and math.isfinite(mx):
                    candidates = _block_changes(
                        k, shape, offset, v, w, delta, min(top_changes, changed)
                    )
                    peaks = _largest(peaks + candidates, top_changes)
                offset += v.numel()
            if not finite or not all(math.isfinite(v) for v in (sumd, sumx, mx)):
                r["status"] = "nonfinite_or_overflow"
                issues.append({"tensor": k, "type": r["status"]})
            else:
                if peaks:
                    largest = _largest(largest + peaks, top_changes)
                rel = math.sqrt(sumd) / math.sqrt(sumx) if sumx else None
                r.update(
                    status="changed" if count else "unchanged",
                    elements=total,
                    changed=count,
                    max_abs=mx,
                    rms=math.sqrt(sumd / total) if total else 0.0,
                    relative_l2=rel if rel is not None and math.isfinite(rel) else None,
                )
                if protected and count:
                    issues.append({"tensor": k, "type": "protected_changed"})
                if (
                    count
                    and allow_change is not None
                    and not any(k.startswith(p) for p in allow_change)
                ):
                    issues.append({"tensor": k, "type": "change_outside_allowlist"})
            rows.append(r)
    groups = {}
    for row in rows:
        prefix = row["tensor"].split(".")[0]
        g = groups.setdefault(
            prefix,
            {
                "group": prefix,
                "tensors": 0,
                "measured_elements": 0,
                "changed_elements": 0,
                "unmeasured_tensors": 0,
                "max_abs": 0.0,
            },
        )
        g["tensors"] += 1
        if "elements" in row:
            g["measured_elements"] += row["elements"]
            g["changed_elements"] += row["changed"]
            g["max_abs"] = max(g["max_abs"], row["max_abs"])
        else:
            g["unmeasured_tensors"] += 1
    report = {
        "pass": not issues,
        "tensors": rows,
        "issues": issues,
        "groups": list(groups.values()),
    }

    if top_changes:
        report["top_changes"] = largest
    return report


def demo(mode, *, top_changes=0):
    import tempfile
    from pathlib import Path

    import torch
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory() as d:
        a = Path(d) / "a.safetensors"
        b = Path(d) / "b.safetensors"
        x = {
            "backbone.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "head.weight": torch.ones(2, 4),
        }
        y = {k: v.clone() for k, v in x.items()}
        y["head.weight"][0, 0] += 0.25
        if mode == "frozen-bug":
            y["backbone.weight"][1, 1] += 0.5
        save_file(x, a)
        save_file(y, b)
        return compare(
            a, b, ["backbone."], max_chunk=4, allow_change=["head."], top_changes=top_changes
        )


__version__ = "0.2.1"


def main(argv=None):
    import argparse
    import json
    import sys

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=f"tensordeltacarto {__version__}")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--summary", action="store_true", help="Print a one-line verdict")
    output.add_argument("--json", action="store_true", help="Print the full JSON report (default)")
    p.add_argument("before", nargs="?")
    p.add_argument("after", nargs="?")
    p.add_argument("--protect", action="append", default=[])
    p.add_argument("--allow-change", action="append", default=None)
    p.add_argument(
        "--top-changes",
        type=int,
        default=0,
        metavar="N",
        help="Show coordinates and values of the N largest measured changes (0..100)",
    )
    p.add_argument(
        "--max-chunk",
        type=int,
        metavar="ELEMENTS",
        help="Maximum elements per CPU block for file comparisons (default 262144)",
    )
    p.add_argument("--demo", choices=["good", "frozen-bug"])
    a = p.parse_args(argv)
    try:
        if a.demo:
            if (
                a.before
                or a.after
                or a.protect
                or a.allow_change is not None
                or a.max_chunk is not None
            ):
                raise ValueError("use --demo alone or supply file paths and policy flags")
            r = demo(a.demo, top_changes=a.top_changes)
        else:
            if not a.before or not a.after:
                raise ValueError("provide two local safetensors files or --demo")
            r = compare(
                a.before,
                a.after,
                a.protect,
                max_chunk=a.max_chunk if a.max_chunk is not None else 262144,
                allow_change=a.allow_change,
                top_changes=a.top_changes,
            )
        if a.summary:
            verdict = "PASS" if r["pass"] else "REVIEW"
            suffix = ""
            if r.get("top_changes"):
                peak = r["top_changes"][0]
                index = ",".join(str(i) for i in peak["index"])
                suffix = f"  peak={peak['tensor']}[{index}]  abs={peak['absolute_delta']}"
            print(
                f"{verdict}  tensors={len(r['tensors'])}  changes={sum(g['changed_elements'] for g in r['groups'])}  issues={len(r['issues'])}{suffix}"
            )
        else:
            print(json.dumps(r, indent=2, allow_nan=False))
        return int(not r["pass"])
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
