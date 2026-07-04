import argparse
import os
import pickle
import sys
from pathlib import Path

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
RUN_SCRIPTS_DIR = SCRIPT_DIR.parent / "run" / "scripts"
if str(RUN_SCRIPTS_DIR) not in sys.path:
    sys.path.append(str(RUN_SCRIPTS_DIR))

# Needed when unpickling the new TDL pkl.
from MC_data import MulticellData  # noqa: F401


OLD_EDGE_COLUMNS = [
    "length",
    "angle_mean",
    "angle_diff",
    "vol_mean",
    "vol_diff",
    "shear_mean",
    "shear_diff",
    "length_prev",
    "angle_mean_prev",
    "angle_diff_prev",
    "vol_mean_prev",
    "vol_diff_prev",
    "shear_mean_prev",
    "shear_diff_prev",
]


def resolve_path(path_text):
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    return path.resolve()


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_old_pickle(primary_path, fallback_path):
    try:
        return load_pickle(primary_path), primary_path
    except Exception as exc:
        print(f"[warn] Could not load old pkl at {primary_path}: {type(exc).__name__}: {exc}")
        if fallback_path is None:
            raise
        print(f"[warn] Falling back to {fallback_path}")
        return load_pickle(fallback_path), fallback_path


def dataset_key(data):
    embryo_name = getattr(data, "embryo_name", "")
    return Path(str(embryo_name)).name


def frame_key(data):
    t = getattr(data, "t", None)
    if t is None:
        return None
    return int(torch.as_tensor(t).flatten()[0].item())


def video_key(video):
    if not video:
        return ""
    return dataset_key(video[0])


def index_videos_by_dataset(video_list):
    out = {}
    for video in video_list:
        key = video_key(video)
        if key in out:
            raise ValueError(f"Duplicate dataset key in pkl: {key}")
        out[key] = video
    return out


def align_old_edge_attr_to_new_edges(new_data, old_data):
    new_edges = new_data.edge_index.t().contiguous()
    old_edges = old_data.edge_index.t().contiguous()
    old_attr = old_data.edge_attr

    if new_edges.shape == old_edges.shape and torch.equal(new_edges, old_edges):
        return old_attr, {"edge_order": "same", "missing_edges": 0}

    old_lookup = {tuple(edge.tolist()): i for i, edge in enumerate(old_edges)}
    old_indices = []
    missing = []
    for edge in new_edges:
        key = tuple(edge.tolist())
        idx = old_lookup.get(key)
        if idx is None:
            missing.append(key)
            old_indices.append(-1)
        else:
            old_indices.append(idx)

    if missing:
        raise ValueError(f"{len(missing)} current edges are missing from old pkl, first few: {missing[:5]}")

    return old_attr[torch.tensor(old_indices, dtype=torch.long)], {
        "edge_order": "reordered",
        "missing_edges": 0,
    }


def endpoint_mean_diff(edge_ids, values, num_edges):
    """Aggregate endpoint/incidence values into old mean and abs-diff columns."""
    values = values.to(dtype=torch.float64).cpu()
    edge_ids = edge_ids.to(dtype=torch.long).cpu()

    counts = torch.zeros(num_edges, dtype=torch.long)
    first = torch.zeros(num_edges, dtype=torch.float64)
    second = torch.zeros(num_edges, dtype=torch.float64)
    extras = 0

    for edge_id, value in zip(edge_ids.tolist(), values.tolist()):
        count = int(counts[edge_id].item())
        if count == 0:
            first[edge_id] = value
        elif count == 1:
            second[edge_id] = value
        else:
            extras += 1
        counts[edge_id] += 1

    mean = (first + second) / 2.0
    diff = torch.abs(first - second) / 2.0
    return mean, diff, counts, extras


def reconstruct_old_edge_attr(data):
    edge_attr = data.edge_attr.to(dtype=torch.float64).cpu()
    face_attr = data.face_attr.to(dtype=torch.float64).cpu()
    face_edge_attr = data.face_edge_attr.to(dtype=torch.float64).cpu()
    face_edge_index = data.face_edge_index.to(dtype=torch.long).cpu()

    num_edges = data.edge_index.size(1)
    reconstructed = torch.zeros((num_edges, 14), dtype=torch.float64)

    if edge_attr.size(1) != 2:
        raise ValueError(f"Expected new edge_attr with 2 columns, got {tuple(edge_attr.shape)}")
    if face_attr.size(1) != 4:
        raise ValueError(f"Expected new face_attr with 4 columns, got {tuple(face_attr.shape)}")
    if face_edge_attr.size(1) != 2:
        raise ValueError(f"Expected new face_edge_attr with 2 columns, got {tuple(face_edge_attr.shape)}")
    if face_edge_attr.size(0) != face_edge_index.size(1):
        raise ValueError("face_edge_attr rows do not match face_edge_index columns")

    reconstructed[:, 0] = edge_attr[:, 0]
    reconstructed[:, 7] = edge_attr[:, 1]

    if face_edge_index.numel() == 0:
        stats = {"incidence_count_hist": {0: num_edges}, "extra_incidences": 0}
        return reconstructed, stats

    face_ids = face_edge_index[0]
    edge_ids = face_edge_index[1]

    if int(face_ids.max()) >= face_attr.size(0):
        raise ValueError("face_edge_index has a face id outside face_attr")
    if int(edge_ids.max()) >= num_edges:
        raise ValueError("face_edge_index has an edge id outside edge_index")

    angle_cur = face_edge_attr[:, 0]
    angle_prev = face_edge_attr[:, 1]
    vol_cur = face_attr[face_ids, 0]
    shear_cur = face_attr[face_ids, 1]
    vol_prev = face_attr[face_ids, 2]
    shear_prev = face_attr[face_ids, 3]

    angle_mean, angle_diff, counts, extra_angle = endpoint_mean_diff(edge_ids, angle_cur, num_edges)
    vol_mean, vol_diff, _, extra_vol = endpoint_mean_diff(edge_ids, vol_cur, num_edges)
    shear_mean, shear_diff, _, extra_shear = endpoint_mean_diff(edge_ids, shear_cur, num_edges)

    previous_face_edge_index = getattr(data, "previous_face_edge_index", None)
    previous_face_edge_attr = getattr(data, "previous_face_edge_attr", None)
    previous_face_attr = getattr(data, "previous_face_attr", None)
    use_previous_topology = (
        previous_face_edge_index is not None
        and previous_face_edge_attr is not None
        and previous_face_attr is not None
        and previous_face_edge_index.numel() > 0
    )

    if use_previous_topology:
        previous_face_edge_index = previous_face_edge_index.to(dtype=torch.long).cpu()
        previous_face_edge_attr = previous_face_edge_attr.to(dtype=torch.float64).cpu()
        previous_face_attr = previous_face_attr.to(dtype=torch.float64).cpu()

        previous_face_ids = previous_face_edge_index[0]
        previous_edge_ids = previous_face_edge_index[1]
        if int(previous_face_ids.max()) >= previous_face_attr.size(0):
            raise ValueError("previous_face_edge_index has a face id outside previous_face_attr")
        if int(previous_edge_ids.max()) >= num_edges:
            raise ValueError("previous_face_edge_index has an edge id outside edge_index")

        angle_prev = previous_face_edge_attr[:, 0]
        vol_prev = previous_face_attr[previous_face_ids, 0]
        shear_prev = previous_face_attr[previous_face_ids, 1]
        angle_mean_prev, angle_diff_prev, previous_counts, extra_angle_prev = endpoint_mean_diff(previous_edge_ids, angle_prev, num_edges)
        vol_mean_prev, vol_diff_prev, _, extra_vol_prev = endpoint_mean_diff(previous_edge_ids, vol_prev, num_edges)
        shear_mean_prev, shear_diff_prev, _, extra_shear_prev = endpoint_mean_diff(previous_edge_ids, shear_prev, num_edges)
    else:
        angle_mean_prev, angle_diff_prev, previous_counts, extra_angle_prev = endpoint_mean_diff(edge_ids, angle_prev, num_edges)
        vol_mean_prev, vol_diff_prev, _, extra_vol_prev = endpoint_mean_diff(edge_ids, vol_prev, num_edges)
        shear_mean_prev, shear_diff_prev, _, extra_shear_prev = endpoint_mean_diff(edge_ids, shear_prev, num_edges)

    reconstructed[:, 1] = angle_mean
    reconstructed[:, 2] = angle_diff
    reconstructed[:, 3] = vol_mean
    reconstructed[:, 4] = vol_diff
    reconstructed[:, 5] = shear_mean
    reconstructed[:, 6] = shear_diff
    reconstructed[:, 8] = angle_mean_prev
    reconstructed[:, 9] = angle_diff_prev
    reconstructed[:, 10] = vol_mean_prev
    reconstructed[:, 11] = vol_diff_prev
    reconstructed[:, 12] = shear_mean_prev
    reconstructed[:, 13] = shear_diff_prev

    unique_counts, count_counts = torch.unique(counts, return_counts=True)
    unique_previous_counts, previous_count_counts = torch.unique(previous_counts, return_counts=True)
    stats = {
        "incidence_count_hist": {int(k.item()): int(v.item()) for k, v in zip(unique_counts, count_counts)},
        "previous_incidence_count_hist": {int(k.item()): int(v.item()) for k, v in zip(unique_previous_counts, previous_count_counts)},
        "used_previous_topology": use_previous_topology,
        "extra_incidences": int(extra_angle + extra_vol + extra_shear + extra_angle_prev + extra_vol_prev + extra_shear_prev),
    }
    return reconstructed, stats


def compare_tensors(name, actual, expected, atol, rtol, max_report):
    actual = actual.to(dtype=torch.float64).cpu()
    expected = expected.to(dtype=torch.float64).cpu()
    if actual.shape != expected.shape:
        return {
            "name": name,
            "ok": False,
            "reason": f"shape mismatch actual={tuple(actual.shape)} expected={tuple(expected.shape)}",
        }

    diff = torch.abs(actual - expected)
    tolerance = atol + rtol * torch.abs(expected)
    bad = diff > tolerance
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    bad_count = int(bad.sum().item())

    per_column = []
    if diff.dim() == 2:
        for col in range(diff.size(1)):
            col_bad = int(bad[:, col].sum().item())
            col_max = float(diff[:, col].max().item()) if diff.size(0) else 0.0
            per_column.append((col, OLD_EDGE_COLUMNS[col] if col < len(OLD_EDGE_COLUMNS) else str(col), col_bad, col_max))

    examples = []
    if bad_count > 0:
        bad_locs = torch.nonzero(bad, as_tuple=False)[:max_report]
        for loc in bad_locs:
            idx = tuple(int(x.item()) for x in loc)
            examples.append({
                "index": idx,
                "actual": float(actual[idx].item()),
                "expected": float(expected[idx].item()),
                "abs_diff": float(diff[idx].item()),
            })

    return {
        "name": name,
        "ok": bad_count == 0,
        "reason": "",
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "bad_count": bad_count,
        "numel": diff.numel(),
        "per_column": per_column,
        "examples": examples,
    }


def print_compare_result(result, max_columns=14):
    if result["ok"]:
        print(f"[ok] {result['name']}: exact within tolerance")
        return

    if result.get("reason"):
        print(f"[fail] {result['name']}: {result['reason']}")
        return

    print(
        f"[fail] {result['name']}: bad={result['bad_count']}/{result['numel']} "
        f"max_abs={result['max_abs']:.6g} mean_abs={result['mean_abs']:.6g}"
    )
    if result["per_column"]:
        print("  per-column mismatches:")
        for col, col_name, col_bad, col_max in result["per_column"][:max_columns]:
            if col_bad:
                print(f"    {col:2d} {col_name:16s} bad={col_bad:6d} max_abs={col_max:.6g}")
    if result["examples"]:
        print("  first mismatches:")
        for ex in result["examples"]:
            print(
                f"    idx={ex['index']} actual={ex['actual']:.9g} "
                f"expected={ex['expected']:.9g} abs_diff={ex['abs_diff']:.6g}"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct old 14-d edge_attr from the new face/edge/face-edge schema and compare with old MultiCell.pkl."
    )
    parser.add_argument("--new-pkl", default="../run/MultiCell.pkl")
    parser.add_argument("--old-pkl", default="../../MultiCell/preprocess/MultiCell.pkl")
    parser.add_argument("--fallback-old-pkl", default="../../MultiCell/run/MultiCell.pkl")
    parser.add_argument("--dataset", default=None, help="Dataset folder name, e.g. 1830. Defaults to all datasets in the new pkl.")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--max-report", type=int, default=8)
    parser.add_argument("--max-frame-reports", type=int, default=3)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any mismatch is found.")
    args = parser.parse_args()

    new_pkl = resolve_path(args.new_pkl)
    old_pkl = resolve_path(args.old_pkl)
    fallback_old_pkl = resolve_path(args.fallback_old_pkl) if args.fallback_old_pkl else None

    print(f"[info] new pkl: {new_pkl}")
    print(f"[info] old pkl: {old_pkl}")

    new_video_list = load_pickle(new_pkl)
    old_video_list, old_loaded_path = load_old_pickle(old_pkl, fallback_old_pkl)
    print(f"[info] loaded old pkl from: {old_loaded_path}")

    new_by_dataset = index_videos_by_dataset(new_video_list)
    old_by_dataset = index_videos_by_dataset(old_video_list)

    datasets = [args.dataset] if args.dataset else sorted(new_by_dataset)
    any_failed = False

    for dataset in datasets:
        if dataset not in new_by_dataset:
            raise ValueError(f"Dataset {dataset!r} is not in new pkl. Available: {sorted(new_by_dataset)}")
        if dataset not in old_by_dataset:
            raise ValueError(f"Dataset {dataset!r} is not in old pkl. Available: {sorted(old_by_dataset)}")

        new_video = new_by_dataset[dataset]
        old_video = old_by_dataset[dataset]
        old_by_frame = {frame_key(data): data for data in old_video}

        print(f"\n[dataset] {dataset}")
        print(f"  new frames: {len(new_video)}")
        print(f"  old frames: {len(old_video)}")

        dataset_failed = False
        max_edge_abs = 0.0
        total_edge_bad = 0
        total_edge_numel = 0
        total_col_bad = torch.zeros(14, dtype=torch.long)
        total_col_max = torch.zeros(14, dtype=torch.float64)
        incidence_hists = {}
        previous_incidence_hists = {}
        previous_topology_frames = 0
        edge_order_modes = {}
        detailed_reports = 0

        for frame_idx, new_data in enumerate(new_video):
            key = frame_key(new_data)
            old_data = old_by_frame.get(key)
            if old_data is None:
                print(f"[fail] frame {key}: missing in old pkl")
                dataset_failed = True
                continue

            reconstructed, stats = reconstruct_old_edge_attr(new_data)
            old_edge_attr, edge_align_stats = align_old_edge_attr_to_new_edges(new_data, old_data)

            for count, num_edges in stats["incidence_count_hist"].items():
                incidence_hists[count] = incidence_hists.get(count, 0) + num_edges
            for count, num_edges in stats.get("previous_incidence_count_hist", {}).items():
                previous_incidence_hists[count] = previous_incidence_hists.get(count, 0) + num_edges
            if stats.get("used_previous_topology"):
                previous_topology_frames += 1
            edge_order = edge_align_stats["edge_order"]
            edge_order_modes[edge_order] = edge_order_modes.get(edge_order, 0) + 1

            result = compare_tensors(
                f"frame {key} reconstructed edge_attr",
                reconstructed,
                old_edge_attr,
                args.atol,
                args.rtol,
                args.max_report,
            )
            max_edge_abs = max(max_edge_abs, result.get("max_abs", 0.0))
            total_edge_bad += result.get("bad_count", 0)
            total_edge_numel += result.get("numel", 0)
            for col, _col_name, col_bad, col_max in result.get("per_column", []):
                total_col_bad[col] += col_bad
                total_col_max[col] = max(total_col_max[col], torch.tensor(col_max, dtype=torch.float64))

            if not result["ok"]:
                dataset_failed = True
                if detailed_reports < args.max_frame_reports:
                    print_compare_result(result)
                    print(f"  incidence_count_hist for this frame: {stats['incidence_count_hist']}")
                    if "previous_incidence_count_hist" in stats:
                        print(f"  previous_incidence_count_hist for this frame: {stats['previous_incidence_count_hist']}")
                    print(f"  used_previous_topology: {stats.get('used_previous_topology', False)}")
                    if stats["extra_incidences"]:
                        print(f"  extra incidences ignored: {stats['extra_incidences']}")
                    detailed_reports += 1

            # These should stay identical if only edge feature schema changed.
            for field in ["x", "edge_index", "node_pos", "node_type", "time_until_rearrange", "edge_lose_index"]:
                if hasattr(new_data, field) and hasattr(old_data, field):
                    check = compare_tensors(f"frame {key} {field}", getattr(new_data, field), getattr(old_data, field), args.atol, args.rtol, 0)
                    if not check["ok"]:
                        dataset_failed = True
                        print_compare_result(check)

        print("  edge order modes:", edge_order_modes)
        print("  accumulated incidence_count_hist:", incidence_hists)
        print("  accumulated previous_incidence_count_hist:", previous_incidence_hists)
        print(f"  frames using previous topology: {previous_topology_frames}/{len(new_video)}")
        print(f"  reconstructed edge_attr total_bad={total_edge_bad}/{total_edge_numel} max_abs={max_edge_abs:.6g}")
        print("  reconstructed edge_attr per-column summary:")
        for col, col_name in enumerate(OLD_EDGE_COLUMNS):
            col_bad = int(total_col_bad[col].item())
            col_max = float(total_col_max[col].item())
            status = "ok" if col_bad == 0 else "fail"
            print(f"    [{status}] {col:2d} {col_name:16s} bad={col_bad:7d} max_abs={col_max:.6g}")

        if dataset_failed:
            any_failed = True
            print(f"[dataset fail] {dataset}")
        else:
            print(f"[dataset ok] {dataset}")

    if any_failed and args.strict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
