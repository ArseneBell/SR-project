import csv
import os
import shutil
import stat
import time
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq


def prepare_dataset(
    raw_csv: str,
    dataset_name: str,
    audit_csv: str,
    output_parquet: str,
    num_partitions: int = 64,
    tmp_dir: str = "data/.tmp_parts",
) -> None:
    out_path = Path(output_parquet)
    if out_path.exists():
        raise FileExistsError(
            f"Le fichier gelé {output_parquet} existe déjà. "
            "Ne le modifiez pas (supprimez-le manuellement si vous devez relancer)."
        )

    tmp_path = Path(tmp_dir)
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Path(audit_csv).parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    # ==========================================================================
    # PASSE 1 : Partitionnement par hachage sur userId (O(N), RAM constante)
    # ==========================================================================
    print(f"[1/3] Partitionnement de {raw_csv} en {num_partitions} blocs...")
    part_files = [
        open(tmp_path / f"part_{p}.csv", "w", encoding="utf-8", buffering=1024 * 1024)
        for p in range(num_partitions)
    ]

    total_rows = 0
    try:
        with open(raw_csv, "r", encoding="utf-8", buffering=4 * 1024 * 1024) as f:
            reader = csv.reader(f)
            next(reader)  # Ignorer l'en-tête (userId,movieId,rating,timestamp)

            for event_id, row in enumerate(reader, start=1):
                u = int(row[0])
                p = u % num_partitions
                # Format interne : userId,movieId,rating,timestamp,event_id
                part_files[p].write(f"{row[0]},{row[1]},{row[2]},{row[3]},{event_id}\n")
                total_rows += 1
    finally:
        for pf in part_files:
            pf.close()

    print(f"      -> {total_rows:,} lignes partitionnées ({time.perf_counter() - t_start:.2f}s)")

    # ==========================================================================
    # PASSE 2 : Audit + Déduplication déterministe + Export Parquet (O(N))
    # ==========================================================================
    print("[2/3] Audit des doublons, déduplication et export Parquet...")
    t_dedup = time.perf_counter()

    schema = pa.schema([
        ("userId", pa.int32()),
        ("movieId", pa.int32()),
        ("rating", pa.float32()),
        ("timestamp", pa.int64()),
        ("event_id", pa.int64()),
    ])

    unique_pairs = 0
    duplicate_rows = 0
    pairs_with_duplicates = 0
    exact_ts_tie_rows = 0
    pairs_with_exact_ts_ties = 0

    try:
        with pq.ParquetWriter(out_path, schema, compression="zstd") as writer:
            for p in range(num_partitions):
                p_file = tmp_path / f"part_{p}.csv"
                if p_file.stat().st_size == 0:
                    continue

                # best[(u, i)] = (timestamp, event_id, rating)
                best = {}
                dup_pairs = set()
                dup_ts = {}
                tie_pairs = set()

                with open(p_file, "r", encoding="utf-8", buffering=2 * 1024 * 1024) as f:
                    for line in f:
                        u_s, i_s, r_s, t_s, eid_s = line.rstrip("\n").split(",")
                        key = (int(u_s), int(i_s))
                        t = int(t_s)
                        eid = int(eid_s)
                        r = float(r_s)

                        if key not in best:
                            best[key] = (t, eid, r)
                        else:
                            duplicate_rows += 1
                            if key not in dup_pairs:
                                dup_pairs.add(key)
                                dup_ts[key] = {best[key][0]}

                            if t in dup_ts[key]:
                                exact_ts_tie_rows += 1
                                tie_pairs.add(key)
                            else:
                                dup_ts[key].add(t)

                            # Règle déterministe : max(timestamp), puis max(event_id)
                            prev_t, prev_eid, _ = best[key]
                            if t > prev_t or (t == prev_t and eid > prev_eid):
                                best[key] = (t, eid, r)

                unique_pairs += len(best)
                pairs_with_duplicates += len(dup_pairs)
                pairs_with_exact_ts_ties += len(tie_pairs)

                # Écriture directe de la partition dédupliquée dans le Parquet
                if best:
                    u_col, i_col, r_col, t_col, eid_col = [], [], [], [], []
                    for (u, i), (t, eid, r) in best.items():
                        u_col.append(u)
                        i_col.append(i)
                        r_col.append(r)
                        t_col.append(t)
                        eid_col.append(eid)

                    table = pa.Table.from_pydict(
                        {
                            "userId": u_col,
                            "movieId": i_col,
                            "rating": r_col,
                            "timestamp": t_col,
                            "event_id": eid_col,
                        },
                        schema=schema,
                    )
                    writer.write_table(table)

                # Libération immédiate de la partition sur disque
                p_file.unlink()
    finally:
        if tmp_path.exists():
            shutil.rmtree(tmp_path)

    print(f"      -> Export Parquet terminé ({time.perf_counter() - t_dedup:.2f}s)")

    # ==========================================================================
    # PASSE 3 : Sauvegarde de l'audit + Gel du fichier Parquet
    # ==========================================================================
    print("[3/3] Sauvegarde de l'audit et gel du fichier Parquet...")
    dup_rate = round((duplicate_rows / total_rows) * 100, 6) if total_rows > 0 else 0.0

    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow([
            "dataset_name",
            "total_rows",
            "unique_ui_pairs",
            "duplicate_rows",
            "duplicate_rate_pct",
            "pairs_with_duplicates",
            "has_exact_timestamp_ties",
            "exact_timestamp_tie_rows",
            "pairs_with_exact_ts_ties",
        ])
        writer_csv.writerow([
            dataset_name,
            total_rows,
            unique_pairs,
            duplicate_rows,
            dup_rate,
            pairs_with_duplicates,
            exact_ts_tie_rows > 0,
            exact_ts_tie_rows,
            pairs_with_exact_ts_ties,
        ])

    # Verrouillage en lecture seule (0o444)
    os.chmod(out_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    print(f"Terminé en {time.perf_counter() - t_start:.2f}s.")
    print(f"  - Audit : {audit_csv}")
    print(f"  - Données gelées : {output_parquet} (lecture seule)")


if __name__ == "__main__":
    prepare_dataset(
        raw_csv="data/raw/ml-latest/ratings.csv",
        dataset_name="movielens_latest",
        audit_csv="data/dedup_audit.csv",
        output_parquet="data/events_unique.parquet",
        num_partitions=64,  # Passez à 128 si votre fichier dépasse 10 Go
    )