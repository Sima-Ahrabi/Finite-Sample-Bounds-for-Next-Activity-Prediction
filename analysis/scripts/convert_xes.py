"""Convert an XES(.gz) event log to a flat CSV (self-contained, standard library only).

    python -I scripts/convert_xes.py <input.xes.gz> <output.csv.gz>

Columns: case, activity (concept:name), lifecycle, resource (org:resource), timestamp, file_order
file_order = position of the event in the file (used to break timestamp ties).
"""
import csv
import gzip
import os
import sys
import xml.etree.ElementTree as ET


def local(tag):
    return tag.rsplit("}", 1)[-1]


def main(src, dst):
    """Write to a temporary file first; rename only after a complete, valid parse."""
    opener = gzip.open if src.endswith(".gz") else open
    n_ev = n_tr = 0
    tmp = dst + ".partial"
    with opener(src, "rb") as fin, gzip.open(tmp, "wt", newline="") as fout:
        w = csv.writer(fout)
        w.writerow(["case", "activity", "lifecycle", "resource", "timestamp", "file_order"])
        case = None
        in_trace = in_event = False
        ev = {}
        for event, elem in ET.iterparse(fin, events=("start", "end")):
            tag = local(elem.tag)
            if event == "start":
                if tag == "trace":
                    in_trace, case = True, None
                elif tag == "event":
                    in_event, ev = True, {}
                continue
            # end
            if tag in ("string", "date", "int", "float") and in_trace:
                key, val = elem.get("key"), elem.get("value")
                if in_event:
                    if key in ("concept:name", "lifecycle:transition", "time:timestamp", "org:resource"):
                        ev[key] = val
                elif key == "concept:name" and case is None:
                    case = val
            elif tag == "event":
                missing = [k for k, v in (("case id", case), ("concept:name", ev.get("concept:name")),
                                          ("time:timestamp", ev.get("time:timestamp"))) if not v]
                if missing:
                    os.remove(tmp) if os.path.exists(tmp) else None
                    raise ValueError(f"{src}: event {n_ev} has no {', '.join(missing)}")
                w.writerow([case, ev.get("concept:name"), ev.get("lifecycle:transition", ""),
                            ev.get("org:resource", ""), ev.get("time:timestamp"), n_ev])
                n_ev += 1
                in_event = False
                elem.clear()
            elif tag == "trace":
                n_tr += 1
                in_trace = False
                elem.clear()
    if n_tr == 0 or n_ev == 0:
        os.remove(tmp)
        raise ValueError(f"{src}: no traces or no events found")
    os.replace(tmp, dst)
    print(f"{src}: {n_tr} traces, {n_ev} events -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
