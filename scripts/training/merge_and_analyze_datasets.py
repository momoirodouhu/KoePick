"""Non-destructively merge baseline and edge anchor datasets and quantify spatial expansion.

Original dataset directories are never modified or moved; the merged
`metadata.json` simply references their original `wav_path` / `embed_path` and
records `source_dataset` + `source_anchor_id` for 100% reversibility.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from koepick.audio_qc import stack_speaker_vectors
from koepick.tts_engine import load_speaker_embedding

DEFAULT_SOURCES = [
    "anchors=data/anchors/metadata.json",
    "anchors_edge=data/anchors_edge/metadata.json",
]


def _parse_source_spec(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        name, path_str = spec.split("=", 1)
        return name.strip(), Path(path_str.strip())
    path = Path(spec.strip())
    return path.parent.name or "anchors", path


def _space_metrics(label: str, embs: list) -> dict[str, float]:
    pooled = stack_speaker_vectors(embs, mode="pooled")  # (N, 768)
    flat = stack_speaker_vectors(embs, mode="flat")      # (N, 12288)

    # Mean-pooled centroid distance (1 - cos(x, centroid))
    centroid = pooled.mean(axis=0)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
    rad_dist = 1.0 - (pooled @ centroid)

    # Pairwise & NN similarity in pooled space
    sim_p = pooled @ pooled.T
    tri_i, tri_j = np.triu_indices(len(embs), k=1)
    pair_p = sim_p[tri_i, tri_j]
    np.fill_diagonal(sim_p, -np.inf)
    nn_p = np.max(sim_p, axis=1)

    # Pairwise & NN similarity in flat space
    sim_f = flat @ flat.T
    pair_f = sim_f[tri_i, tri_j]
    np.fill_diagonal(sim_f, -np.inf)
    nn_f = np.max(sim_f, axis=1)

    # PCA variance in pooled space (top 16 components)
    pca = PCA(n_components=min(16, len(embs) - 1, pooled.shape[1]), random_state=42)
    z = pca.fit_transform(pooled)
    z_std_sum = float(np.sum(np.std(z, axis=0)))
    pc_range_sum = float(np.sum(np.max(z, axis=0) - np.min(z, axis=0)))

    metrics = {
        "count": len(embs),
        "pooled_mean_pair_sim": float(np.mean(pair_p)),
        "pooled_min_pair_sim": float(np.min(pair_p)),
        "pooled_nn_sim_p10": float(np.percentile(nn_p, 10)),
        "pooled_nn_sim_p50": float(np.median(nn_p)),
        "flat_mean_pair_sim": float(np.mean(pair_f)),
        "flat_nn_sim_p50": float(np.median(nn_f)),
        "centroid_dist_mean": float(np.mean(rad_dist)),
        "centroid_dist_p90": float(np.percentile(rad_dist, 90)),
        "centroid_dist_max": float(np.max(rad_dist)),
        "pca16_var_ratio": float(np.sum(pca.explained_variance_ratio_)),
        "pca16_std_sum": z_std_sum,
        "pca16_range_sum": pc_range_sum,
    }
    print(f"\n[{label}] (N={metrics['count']})")
    print(
        f"  pooled pair_sim: mean={metrics['pooled_mean_pair_sim']:.4f}, "
        f"min={metrics['pooled_min_pair_sim']:.4f} | "
        f"nn_sim p10={metrics['pooled_nn_sim_p10']:.4f}, p50={metrics['pooled_nn_sim_p50']:.4f}"
    )
    print(
        f"  flat   pair_sim: mean={metrics['flat_mean_pair_sim']:.4f} | "
        f"nn_sim p50={metrics['flat_nn_sim_p50']:.4f}"
    )
    print(
        f"  centroid_dist  : mean={metrics['centroid_dist_mean']:.4f}, "
        f"p90={metrics['centroid_dist_p90']:.4f}, max={metrics['centroid_dist_max']:.4f}"
    )
    print(
        f"  pca16 (pooled) : var_ratio={metrics['pca16_var_ratio']:.4f}, "
        f"std_sum={metrics['pca16_std_sum']:.4f}, range_sum={metrics['pca16_range_sum']:.4f}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Non-destructively merge anchor datasets and measure spatial expansion."
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=DEFAULT_SOURCES,
        help="Input metadata.json specs as 'name=path' or 'path' (default: anchors & anchors_edge).",
    )
    parser.add_argument(
        "--output-meta",
        default="data/anchors_merged/metadata.json",
        help="Output path for the reversible merged metadata.json.",
    )
    args = parser.parse_args()

    merged: list[dict] = []
    seen_ids: set[str] = set()
    baseline_embs = []
    edge_embs = []
    all_embs = []
    collisions = 0

    for raw_source in args.sources:
        source_name, meta_path = _parse_source_spec(raw_source)
        items = json.loads(meta_path.read_text(encoding="utf-8"))
        for item in items:
            embed_path = Path(item["embed_path"])
            wav_path = Path(item["wav_path"])
            if not embed_path.is_file() or not wav_path.is_file():
                raise FileNotFoundError(f"Missing file for {item['anchor_id']} in {source_name}")

            orig_id = str(item["anchor_id"])
            anchor_id = orig_id
            if anchor_id in seen_ids:
                anchor_id = f"{source_name}__{orig_id}"
                collisions += 1
            seen_ids.add(anchor_id)

            entry = dict(item)
            entry["anchor_id"] = anchor_id
            entry["source_dataset"] = source_name
            entry["source_anchor_id"] = orig_id
            merged.append(entry)

            emb = load_speaker_embedding(embed_path)
            all_embs.append(emb)
            if source_name == "anchors_edge":
                edge_embs.append(emb)
            else:
                baseline_embs.append(emb)

    out_path = Path(args.output_meta)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)

    print(f"[merge] Wrote {len(merged)} entries to {out_path} (id_collisions_disambiguated={collisions})")
    print(f"[merge] Sources: {dict(Counter(x['source_dataset'] for x in merged))}")
    print(f"[merge] Genders: {dict(Counter(x['gender'] for x in merged))}")
    print(f"[merge] Ages:    {dict(Counter(x['age'] for x in merged))}")

    if baseline_embs and edge_embs:
        m_base = _space_metrics(f"Baseline ({len(baseline_embs)})", baseline_embs)
        _space_metrics(f"Edge only ({len(edge_embs)})", edge_embs)
        m_all = _space_metrics(f"Merged ({len(all_embs)})", all_embs)

        print(f"\n=== Expansion Delta (Merged {len(all_embs)} vs Baseline {len(baseline_embs)}) ===")
        print(f"  centroid_dist_p90 : {m_base['centroid_dist_p90']:.4f} -> {m_all['centroid_dist_p90']:.4f} ({(m_all['centroid_dist_p90']/m_base['centroid_dist_p90']-1)*100:+.1f}%)")
        print(f"  centroid_dist_max : {m_base['centroid_dist_max']:.4f} -> {m_all['centroid_dist_max']:.4f} ({(m_all['centroid_dist_max']/m_base['centroid_dist_max']-1)*100:+.1f}%)")
        print(f"  pca16_range_sum   : {m_base['pca16_range_sum']:.4f} -> {m_all['pca16_range_sum']:.4f} ({(m_all['pca16_range_sum']/m_base['pca16_range_sum']-1)*100:+.1f}%)")
        print(f"  pca16_std_sum     : {m_base['pca16_std_sum']:.4f} -> {m_all['pca16_std_sum']:.4f} ({(m_all['pca16_std_sum']/m_base['pca16_std_sum']-1)*100:+.1f}%)")
        print(f"  pooled_mean_sim   : {m_base['pooled_mean_pair_sim']:.4f} -> {m_all['pooled_mean_pair_sim']:.4f}")
    elif all_embs:
        _space_metrics(f"Merged ({len(all_embs)})", all_embs)

    if all_embs:
        print(f"\n[Merged] Verified {len(merged)} embeddings with shape {tuple(all_embs[0].shape)}")


if __name__ == "__main__":
    main()
