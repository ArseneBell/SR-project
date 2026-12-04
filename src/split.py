import json
import os
import stat
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def ts_to_iso(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def build_temporal_splits(
    input_parquet: str = "data/events_unique.parquet",
    output_dir: str = "data/splits",
    dev_ratio: float = 0.70,
    delta_days: int = 30,
    n_dev_cutoffs: int = 5,
    n_test_cutoffs: int = 3,
    min_history_ratio: float = 0.20,
    include_target_row_ids: bool = True,
) -> None:
    t0 = time.perf_counter()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    test_file = out_path / "targets_test.parquet"
    if test_file.exists():
        raise FileExistsError(
            f"{test_file} existe déjà et est verrouillé jusqu'à l'étape 8."
        )

    delta_sec = int(delta_days * 86400)

    print(f"[1/4] Chargement de {input_parquet}...")
    table = pq.read_table(
        input_parquet,
        columns=["userId", "movieId", "rating", "timestamp", "event_id"],
    )
    users = table["userId"].to_numpy(zero_copy_only=False)
    items = table["movieId"].to_numpy(zero_copy_only=False)
    ratings = table["rating"].to_numpy(zero_copy_only=False)
    ts = table["timestamp"].to_numpy(zero_copy_only=False)
    event_ids = table["event_id"].to_numpy(zero_copy_only=False)
    n_events = len(ts)

    print("[2/4] Calcul des bornes temporelles et des coupures c_k...")
    t_min = int(ts.min())
    t_max = int(ts.max())
    t_hist_min = int(np.quantile(ts, min_history_ratio))
    t_dev_end = int(np.quantile(ts, dev_ratio))

    dev_last_cutoff = t_dev_end - delta_sec
    test_first_cutoff = t_dev_end + delta_sec
    test_last_cutoff = t_max - delta_sec

    if dev_last_cutoff <= t_hist_min:
        raise ValueError("Fenêtre Dev trop étroite pour ce delta_days.")
    if test_last_cutoff <= test_first_cutoff:
        raise ValueError("Fenêtre Test trop étroite pour ce delta_days.")

    dev_cutoffs = np.linspace(t_hist_min, dev_last_cutoff, n_dev_cutoffs, dtype=np.int64)
    test_cutoffs = np.linspace(test_first_cutoff, test_last_cutoff, n_test_cutoffs, dtype=np.int64)

    print("[3/4] Calcul de I_catalogue(c)...")
    max_item_id = int(items.max())
    item_first_ts = np.full(max_item_id + 1, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(item_first_ts, items, ts)

    known_items = np.nonzero(item_first_ts < np.iinfo(np.int64).max)[0].astype(np.int32)
    pq.write_table(
        pa.table({"movieId": known_items, "first_ts": item_first_ts[known_items]}),
        out_path / "item_first_seen.parquet",
        compression="zstd",
    )

    def extract_targets(cutoffs: np.ndarray, split_name: str, out_file: Path) -> tuple[int, list[dict]]:
        # Dernière coupure c_k strictement inférieure à t
        idx = np.searchsorted(cutoffs, ts, side="left") - 1
        valid = idx >= 0
        c_assigned = np.where(valid, cutoffs[np.maximum(idx, 0)], -1)

        # Fenêtre future (c_k, c_k + Δ] et item dans I_catalogue(c_k)
        valid &= (ts <= c_assigned + delta_sec)
        valid &= (item_first_ts[items] < c_assigned)

        t_users = users[valid]
        t_items = items[valid]
        t_ratings = ratings[valid]
        t_ts = ts[valid]
        t_eids = event_ids[valid]
        t_idx = idx[valid].astype(np.int16)
        t_cutoffs = c_assigned[valid]

        pq.write_table(
            pa.table({
                "event_id": t_eids,
                "userId": t_users,
                "movieId": t_items,
                "rating": t_ratings,
                "timestamp": t_ts,
                "cutoff_id": t_idx,
                "cutoff_ts": t_cutoffs,
            }),
            out_file,
            compression="zstd",
        )

        # Métadonnées détaillées par coupure pour splits.json
        cutoff_details = []
        for k, c_val in enumerate(cutoffs):
            c_int = int(c_val)
            feat_mask = ts < c_int
            k_mask = t_idx == k
            k_eids = t_eids[k_mask]

            entry = {
                "cutoff_id": k,
                "cutoff_ts": c_int,
                "cutoff_iso": ts_to_iso(c_int),
                "window_end_ts": c_int + delta_sec,
                "window_end_iso": ts_to_iso(c_int + delta_sec),
                "n_feature_rows": int(feat_mask.sum()),
                "max_feature_ts": int(ts[feat_mask].max()) if feat_mask.any() else None,
                "n_target_rows": int(len(k_eids)),
            }
            if include_target_row_ids:
                entry["target_event_ids"] = k_eids.tolist()
            cutoff_details.append(entry)

        total_targets = int(len(t_eids))
        print(f"      -> {split_name} : {total_targets:,} cibles sauvegardées dans {out_file}")
        return total_targets, cutoff_details

    print("[4/4] Extraction des cibles Dev et Test et écriture de splits.json...")
    n_targets_dev, dev_details = extract_targets(dev_cutoffs, "Développement", out_path / "targets_dev.parquet")
    n_targets_test, test_details = extract_targets(test_cutoffs, "Test", test_file)

    # Verrouillage physique de la zone Test jusqu'à l'étape 8
    os.chmod(test_file, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    splits_meta = {
        "n_total_events": n_events,
        "t_min": t_min,
        "t_min_iso": ts_to_iso(t_min),
        "t_max": t_max,
        "t_max_iso": ts_to_iso(t_max),
        "dev_ratio": dev_ratio,
        "t_dev_end": t_dev_end,
        "t_dev_end_iso": ts_to_iso(t_dev_end),
        "delta_days": delta_days,
        "delta_sec": delta_sec,
        "embargo": {
            "start_ts": t_dev_end,
            "start_iso": ts_to_iso(t_dev_end),
            "end_ts": int(test_first_cutoff),
            "end_iso": ts_to_iso(int(test_first_cutoff)),
            "duration_sec": int(test_first_cutoff - t_dev_end),
        },
        "partition_sizes": {
            "total_events": n_events,
            "dev_zone_events": int((ts <= t_dev_end).sum()),
            "test_zone_events": int((ts > t_dev_end).sum()),
            "n_targets_dev": n_targets_dev,
            "n_targets_test": n_targets_test,
        },
        "dev_cutoffs": dev_details,
        "test_cutoffs": test_details,
    }

    splits_json_path = out_path / "splits.json"
    with open(splits_json_path, "w", encoding="utf-8") as f:
        json.dump(splits_meta, f, indent=2)

    print(f"Terminé en {time.perf_counter() - t0:.2f}s. Fichier généré : {splits_json_path}")


if __name__ == "__main__":
    build_temporal_splits(
        input_parquet="data/events_unique.parquet",
        output_dir="data/splits",
        dev_ratio=0.70,
        delta_days=30,
        n_dev_cutoffs=5,
        n_test_cutoffs=3,
        include_target_row_ids=True,
    )