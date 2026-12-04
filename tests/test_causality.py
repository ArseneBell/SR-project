import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


SPLITS_DIR = Path("data/splits")
EVENTS_FILE = Path("data/events_unique.parquet")
SPLITS_JSON = SPLITS_DIR / "splits.json"
TARGETS_DEV = SPLITS_DIR / "targets_dev.parquet"
TARGETS_TEST = SPLITS_DIR / "targets_test.parquet"


def _load_splits_meta() -> dict:
    assert SPLITS_JSON.exists(), f"Fichier manquant : {SPLITS_JSON}"
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def test_max_feature_timestamp_strictly_before_cutoff() -> None:
    """Vérifie que max(t_feature) < c pour chaque coupure c (Dev et Test)."""
    meta = _load_splits_meta()
    ts_all = pq.read_table(EVENTS_FILE, columns=["timestamp"])["timestamp"].to_numpy()

    for split_key in ("dev_cutoffs", "test_cutoffs"):
        for entry in meta[split_key]:
            c = entry["cutoff_ts"]
            feat_ts = ts_all[ts_all < c]
            assert len(feat_ts) > 0, f"Aucun événement d'historique avant c={c} ({split_key})"

            max_t_feat = int(feat_ts.max())
            assert max_t_feat < c, (
                f"Fuite temporelle ({split_key}, id={entry['cutoff_id']}): "
                f"max(t_feature)={max_t_feat} >= c={c}"
            )
            if entry["max_feature_ts"] is not None:
                assert entry["max_feature_ts"] == max_t_feat
                assert entry["max_feature_ts"] < c


def test_target_timestamps_within_future_window() -> None:
    """Vérifie que c < t_target <= c + Δ pour toutes les cibles (Dev et Test)."""
    meta = _load_splits_meta()
    delta_sec = meta["delta_sec"]

    for name, path in (("dev", TARGETS_DEV), ("test", TARGETS_TEST)):
        assert path.exists(), f"Fichier manquant : {path}"
        tbl = pq.read_table(path, columns=["timestamp", "cutoff_ts"])
        t_target = tbl["timestamp"].to_numpy()
        c_ts = tbl["cutoff_ts"].to_numpy()

        assert len(t_target) > 0, f"Aucune cible trouvée dans {path}"
        assert np.all(t_target > c_ts), (
            f"Violation c < t_target dans {name} "
            f"(min(t_target - c) = {int((t_target - c_ts).min())})"
        )
        assert np.all(t_target <= c_ts + delta_sec), (
            f"Violation t_target <= c + Δ dans {name} "
            f"(max(t_target - (c + Δ)) = {int((t_target - (c_ts + delta_sec)).max())})"
        )


def test_dev_and_test_targets_strictly_disjoint() -> None:
    """Vérifie que l'intersection entre cibles Dev et Test est strictement vide."""
    dev_tbl = pq.read_table(TARGETS_DEV, columns=["event_id", "userId", "movieId"])
    test_tbl = pq.read_table(TARGETS_TEST, columns=["event_id", "userId", "movieId"])

    # 1. Disjonction stricte sur les identifiants de lignes (event_id)
    dev_eids = dev_tbl["event_id"].to_numpy()
    test_eids = test_tbl["event_id"].to_numpy()
    common_eids = np.intersect1d(dev_eids, test_eids)
    assert len(common_eids) == 0, (
        f"Fuite Dev/Test : {len(common_eids)} event_id en commun."
    )

    # 2. Disjonction stricte sur les couples (userId, movieId)
    dev_pairs = (dev_tbl["userId"].to_numpy().astype(np.int64) << 32) | dev_tbl["movieId"].to_numpy().astype(np.int64)
    test_pairs = (test_tbl["userId"].to_numpy().astype(np.int64) << 32) | test_tbl["movieId"].to_numpy().astype(np.int64)
    common_pairs = np.intersect1d(dev_pairs, test_pairs)
    assert len(common_pairs) == 0, (
        f"Fuite Dev/Test : {len(common_pairs)} couples (u, i) en commun."
    )


def test_embargo_respected() -> None:
    """Vérifie que l'embargo entre la fin du développement et le début du test est >= Δ."""
    meta = _load_splits_meta()
    delta_sec = meta["delta_sec"]

    last_dev_window_end = max(e["window_end_ts"] for e in meta["dev_cutoffs"])
    first_test_cutoff = min(e["cutoff_ts"] for e in meta["test_cutoffs"])

    assert first_test_cutoff - last_dev_window_end >= delta_sec, (
        f"Embargo insuffisant : {first_test_cutoff - last_dev_window_end}s < Δ ({delta_sec}s)"
    )


if __name__ == "__main__":
    # Permet de lancer les tests sans pytest si besoin
    test_max_feature_timestamp_strictly_before_cutoff()
    test_target_timestamps_within_future_window()
    test_dev_and_test_targets_strictly_disjoint()
    test_embargo_respected()
    print("Tous les tests de causalité ont réussi.")