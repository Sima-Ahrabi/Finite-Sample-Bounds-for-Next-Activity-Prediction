"""Write a CSV with the case id and selected trace-level attributes of an XES(.gz) log.

    python -I scripts/extract_trace_attribute.py <input.xes.gz> <output.csv> <key> [<key> ...]

Used in Stage D for BPI 2018 (keys: applicant, year). Standard library only.
"""
import csv
import gzip
import os
import sys
import xml.etree.ElementTree as ET


def main(src, dst, keys):
    opener = gzip.open if src.endswith(".gz") else open
    tmp = dst + ".partial"
    n = 0
    with opener(src, "rb") as fin, open(tmp, "w", newline="") as fout:
        w = csv.writer(fout)
        w.writerow(["case"] + keys)
        depth, attrs = 0, None
        for event, elem in ET.iterparse(fin, events=("start", "end")):
            tag = elem.tag.rsplit("}", 1)[-1]
            if event == "start":
                depth += 1
                if tag == "trace":
                    attrs, trace_depth = {}, depth
                continue
            if attrs is not None and depth == trace_depth + 1 and elem.get("key") is not None:
                attrs[elem.get("key")] = elem.get("value")
            depth -= 1
            if tag == "event":
                elem.clear()
            elif tag == "trace":
                if not attrs.get("concept:name"):
                    raise ValueError(f"trace {n} has no concept:name")
                missing = [k for k in keys if k not in attrs]
                if missing:
                    raise ValueError(f"trace {attrs['concept:name']} lacks {missing}")
                w.writerow([attrs["concept:name"]] + [attrs[k] for k in keys])
                n += 1
                attrs = None
                elem.clear()
    if n == 0:
        raise ValueError("no traces found")
    os.replace(tmp, dst)
    print(f"{src}: {n} traces -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
