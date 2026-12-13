import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment

Y_UP_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
PRED_TYPES = {"revolute": "rotate", "prismatic": "translate"}
SPLITS = ("hssd", "abo")
REFERENCE = Path(__file__).resolve().parent / "reference" / "paper_joints.json"


def _unit(v):
    if v is None:
        return None
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else None


def axis_angle(d1, d2):
    d1, d2 = _unit(d1), _unit(d2)
    if d1 is None or d2 is None:
        return 90.0
    return float(np.degrees(np.arccos(np.clip(abs(d1 @ d2), 0.0, 1.0))))


def line_distance(o1, d1, o2, d2):
    d1, d2 = _unit(d1), _unit(d2)
    o1, o2 = np.asarray(o1, float), np.asarray(o2, float)
    n = np.cross(d1, d2)
    if np.linalg.norm(n) < 1e-6:
        return float(np.linalg.norm(np.cross(o2 - o1, d2)))
    return float(abs((o2 - o1) @ n) / np.linalg.norm(n))


def bbox_center(path, y_up=False):
    v = np.asarray(trimesh.load(path, process=False, force="mesh").vertices)
    if y_up:
        v = v @ Y_UP_TO_Z_UP.T
    return (v.min(0) + v.max(0)) / 2


def load_gt(obj_dir):
    gt = obj_dir / "gt"
    joints = []
    for k, entry in enumerate(json.loads((gt / "trans.json").read_text())):
        t = entry["trans_info"]
        joints.append({"id": t["id"], "type": t["type"], "origin": t["axis"]["o"],
                       "direction": t["axis"]["d"],
                       "center": bbox_center(gt / "rest" / f"rest_dynamic_{k}.obj", y_up=True)})
    return joints


def load_pred(run):
    joints_file = run / "joints" / "joints.json"
    if not joints_file.exists():
        return []
    joints = json.loads(joints_file.read_text())["joints"]
    parts = []
    for mesh in sorted((run / "final_mesh").glob("*.ply")):
        pid = int(mesh.name.split("_")[0])
        j = joints.get(str(pid), {})
        axis = j.get("axis") or {}
        parts.append({"id": pid, "type": PRED_TYPES.get(j.get("type"), "fixed"),
                      "origin": axis.get("origin"), "direction": axis.get("direction"),
                      "center": bbox_center(mesh)})
    return parts


def evaluate_object(gt, pred):
    match = {}
    if pred:
        cost = np.array([[np.linalg.norm(g["center"] - p["center"]) for p in pred] for g in gt])
        match = dict(zip(*linear_sum_assignment(cost)))
    pairs = []
    for i, g in enumerate(gt):
        p = pred[match[i]] if i in match else None
        ok = p is not None and p["type"] == g["type"]
        pos = None
        if ok and g["type"] == "rotate" and p["direction"] is not None:
            pos = 10 * line_distance(p["origin"], p["direction"], g["origin"], g["direction"])
        pairs.append({"gt_id": g["id"], "gt_type": g["type"],
                      "pred_id": p["id"] if p else None, "pred_type": p["type"] if p else None,
                      "type_match": ok,
                      "axis_angle_deg": axis_angle(p["direction"], g["direction"]) if ok else None,
                      "axis_origin_dist": pos})
    ang = [p["axis_angle_deg"] for p in pairs if p["type_match"]]
    pos = [p["axis_origin_dist"] for p in pairs if p["axis_origin_dist"] is not None]
    summary = {"num_gt": len(gt),
               "type_accuracy": sum(p["type_match"] for p in pairs) / max(len(gt), 1),
               "mean_axis_angle_deg": float(np.mean(ang)) if ang else None,
               "mean_axis_origin_dist": float(np.mean(pos)) if pos else None}
    return {"summary": summary, "pairs": pairs}


def aggregate(summaries):
    def mean(key):
        vals = [s[key] for s in summaries if s[key] is not None]
        return float(np.mean(vals)) if vals else None
    type_acc = mean("type_accuracy")
    return {"n": len(summaries), "ang": mean("mean_axis_angle_deg"),
            "pos": mean("mean_axis_origin_dist"), "type": None if type_acc is None else 100 * type_acc}


def _row(split, name, agg):
    fmt = lambda v: "   n/a" if v is None else f"{v:6.2f}"
    print(f"{split:5s} {name:26s} {agg['n']:3d}  {fmt(agg['ang'])}  {fmt(agg['pos'])}  {fmt(agg['type'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/rest2art"),
                    help="dataset root holding {hssd,abo}-data/<object>/gt")
    ap.add_argument("--outputs", type=Path, default=Path("outputs"),
                    help="directory holding one rest2art output directory per object")
    ap.add_argument("--include-empty", action="store_true",
                    help="count objects with no predicted movable joint as failures instead of skipping them")
    ap.add_argument("--save", type=Path, help="write per-object results to this JSON file")
    args = ap.parse_args()

    reference = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {}
    results = {}
    print(f"{'split':5s} {'':26s} {'n':>3s}  {'Ang.':>6s}  {'Pos.':>6s}  {'Type':>6s}")
    for split in SPLITS:
        root = args.data / f"{split}-data"
        if not root.is_dir():
            continue
        objects, skipped = {}, []
        for obj_dir in sorted(p for p in root.iterdir() if (p / "gt" / "trans.json").exists()):
            pred = load_pred(args.outputs / obj_dir.name)
            if not args.include_empty and not any(p["type"] != "fixed" for p in pred):
                skipped.append(obj_dir.name)
                continue
            objects[obj_dir.name] = evaluate_object(load_gt(obj_dir), pred)
        if objects:
            _row(split, "ours", aggregate([o["summary"] for o in objects.values()]))
            ref = reference.get(split, {})
            same = [ref[o] for o in objects if o in ref]
            if same:
                _row(split, "paper, same objects", aggregate(same))
        if skipped:
            print(f"      skipped {len(skipped)} object(s) with no predicted movable joint")
        results[split] = objects

    if args.save:
        args.save.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
