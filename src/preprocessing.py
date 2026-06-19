"""
Deduplication stage that runs BEFORE chunking.
Reads data/websites.csv, deduplicates at the page level, writes artifacts/websites_dedup.csv.

Stages:
  0 — empty/tiny pages and exact duplicates (by normalized URL or text hash)
  1 — versioned document families: keep the newest revision
  2 — near-duplicate detection via MinHash + LSH (datasketch, BSD license)

CLI:
  python src/preprocessing.py            # full run, write CSV + reports
  python src/preprocessing.py --dry-run  # report only, no files written
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

csv.field_size_limit(10_000_000)

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    WEBSITES_CSV,
    DEDUP_WEBSITES_CSV,
    ARTIFACTS_DIR,
    DEDUP_KEEP,
    NEAR_DUP_METHOD,
    MINHASH_THRESHOLD,
    MINHASH_NUM_PERM,
    MINHASH_SHINGLE,
    EMB_DUP_COSINE,
)


# ---------------------------------------------------------------------------
# Text / URL normalization helpers
# ---------------------------------------------------------------------------

def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _norm_url(url: str) -> str:
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc}{p.path}".rstrip("/").lower()


# ---------------------------------------------------------------------------
# Family key: strip date/version suffixes from a PDF filename stem
# ---------------------------------------------------------------------------

# Matches trailing date/version patterns; applied with re.search(...) + $
# Uses alternation so that ONE iteration of the outer (+) consumes ONE suffix token.
_SUFFIX_RE = re.compile(
    r"(?:"
    r"[_\-\.][vV]\d+"                               # _v2, _V3
    r"|[_\-\.]fin"                                   # _fin
    r"|[_\-\.]\d{4}[_\-\.]\d{2}[_\-\.]\d{2}"       # _2025_07_04
    r"|[_\-\.]\d{1,2}[_\-\.]\d{1,2}[_\-\.]\d{2,4}" # _01.02.2017, _01_02_2021
    r"|[_\-\.]\d{4,8}"                              # _01082025, _1082025, _132025
    r"|[_\-\.]\d{1,2}"                              # trailing _1, _2 (index)
    r")+$",
    re.IGNORECASE,
)


def _family_key(stem: str) -> str:
    """Normalize a PDF filename stem to a family key by stripping date/version suffixes."""
    s = stem.lower().rstrip("_.")
    m = _SUFFIX_RE.search(s)
    if m:
        s = s[: m.start()].rstrip("_.")
    return s or stem.lower()


# ---------------------------------------------------------------------------
# Date parsing from a full filename stem (to pick the "newest" version)
# ---------------------------------------------------------------------------

def _try_ymd(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _parse_date_from_stem(stem: str) -> date | None:
    """Extract the most specific parseable date embedded in a filename stem."""
    s = stem.lower()

    # Patterns with separators (high confidence) ─────────────────────────────
    # YYYY_MM_DD  /  YYYY-MM-DD
    for m in re.finditer(r"(\d{4})[_\-\.](\d{1,2})[_\-\.](\d{1,2})", s):
        d = _try_ymd(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d:
            return d
    # DD_MM_YYYY  /  DD.MM.YYYY  /  DD.MM.YY
    # (?<![a-z\d]) prevents partial match inside a word like "s7_08.09"
    for m in re.finditer(r"(?<![a-z\d])(\d{1,2})[_\-\.](\d{1,2})[_\-\.](\d{2,4})", s):
        day, mon, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if yr < 100:
            yr += 2000
        d = _try_ymd(yr, mon, day)
        if d:
            return d

    # Compact digit runs (no separators) ─────────────────────────────────────
    for m in re.finditer(r"(?<!\d)(\d+)(?!\d)", s):
        digits = m.group(1)
        n = len(digits)
        if n == 8:
            # DDMMYYYY
            d = _try_ymd(int(digits[4:]), int(digits[2:4]), int(digits[:2]))
            if d:
                return d
            # YYYYMMDD
            d = _try_ymd(int(digits[:4]), int(digits[4:6]), int(digits[6:]))
            if d:
                return d
        elif n == 7:
            # DMMYYYY (no leading zero on day)
            d = _try_ymd(int(digits[3:]), int(digits[1:3]), int(digits[:1]))
            if d:
                return d
        elif n == 6:
            # DMYYYY (single-digit day and month, e.g. 132025 = 1/3/2025)
            d = _try_ymd(int(digits[2:]), int(digits[1:2]), int(digits[:1]))
            if d:
                return d
            # DDMMYY
            d = _try_ymd(2000 + int(digits[4:]), int(digits[2:4]), int(digits[:2]))
            if d:
                return d

    return None


def _version_number(stem: str) -> int:
    m = re.search(r"[_\-\.]v(\d+)", stem, re.IGNORECASE)
    return int(m.group(1)) if m else 0


def _pick_representative(rows: list[dict], strategy: str = "newest") -> dict:
    """Select one row from a family group according to strategy."""
    if len(rows) == 1:
        return rows[0]

    def _key(r: dict) -> tuple:
        stem = Path(urlparse(r["url"]).path).stem
        parsed_date = _parse_date_from_stem(stem)
        ver = _version_number(stem)
        # Dated revisions sort by ordinal; version-only by ver*10 (keeps scale compatible)
        date_val = parsed_date.toordinal() if parsed_date else ver * 10
        return (date_val, ver, len(r.get("text", "")), r.get("web_id", ""))

    if strategy == "newest":
        return max(rows, key=_key)
    # fallback: longest text, tie-break by web_id
    return max(rows, key=lambda r: (len(r.get("text", "")), r.get("web_id", "")))


# ---------------------------------------------------------------------------
# Stage 0 — empty pages + exact duplicates
# ---------------------------------------------------------------------------

def stage0_exact(rows: list[dict]) -> tuple[list[dict], dict]:
    seen_url: dict[str, str] = {}   # norm_url → web_id
    seen_hash: dict[str, str] = {}  # text_hash → web_id
    kept: list[dict] = []
    details: list[dict] = []

    for row in rows:
        text = row.get("text", "")
        if len(text.strip()) < 50:
            details.append({"web_id": row["web_id"], "reason": "empty", "url": row["url"]})
            continue

        norm = _norm_url(row.get("url", ""))
        thash = hashlib.md5(_norm_text(text).encode()).hexdigest()

        if norm in seen_url:
            details.append({"web_id": row["web_id"], "reason": "url_dup",
                             "url": row["url"], "kept_web_id": seen_url[norm]})
            continue
        if thash in seen_hash:
            details.append({"web_id": row["web_id"], "reason": "text_dup",
                             "url": row["url"], "kept_web_id": seen_hash[thash]})
            continue

        seen_url[norm] = row["web_id"]
        seen_hash[thash] = row["web_id"]
        kept.append(row)

    report = {
        "removed_empty": sum(1 for d in details if d["reason"] == "empty"),
        "removed_url_dup": sum(1 for d in details if d["reason"] == "url_dup"),
        "removed_text_dup": sum(1 for d in details if d["reason"] == "text_dup"),
        "details": details,
    }
    return kept, report


# ---------------------------------------------------------------------------
# Stage 1 — versioned document families
# ---------------------------------------------------------------------------

def stage1_families(rows: list[dict], strategy: str = "newest") -> tuple[list[dict], dict]:
    html_rows = [r for r in rows if r.get("kind") != "document"]
    doc_rows = [r for r in rows if r.get("kind") == "document"]

    families: dict[str, list[dict]] = defaultdict(list)
    for row in doc_rows:
        stem = Path(urlparse(row["url"]).path).stem
        families[_family_key(stem)].append(row)

    kept_docs: list[dict] = []
    collapsed_log: list[dict] = []

    for fam_key, members in sorted(families.items()):
        rep = _pick_representative(members, strategy)
        kept_docs.append(rep)
        if len(members) > 1:
            rep_stem = Path(urlparse(rep["url"]).path).stem
            rep_date = _parse_date_from_stem(rep_stem)
            collapsed_log.append({
                "family": fam_key,
                "count_before": len(members),
                "kept_web_id": rep["web_id"],
                "kept_url": rep["url"],
                "kept_date": rep_date.isoformat() if rep_date else None,
                "removed": [
                    {
                        "web_id": m["web_id"],
                        "url": m["url"],
                        "stem": Path(urlparse(m["url"]).path).stem,
                    }
                    for m in members if m["web_id"] != rep["web_id"]
                ],
            })

    report = {
        "families_total": len(families),
        "families_collapsed": len(collapsed_log),
        "docs_removed": sum(c["count_before"] - 1 for c in collapsed_log),
        "families": collapsed_log,
    }
    return html_rows + kept_docs, report


# ---------------------------------------------------------------------------
# Stage 2 — near-duplicate detection via MinHash + LSH
# ---------------------------------------------------------------------------

def _shingles(text: str, n: int) -> set[str]:
    words = _norm_text(text).split()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i: i + n]) for i in range(len(words) - n + 1)}


def stage2_minhash(
    rows: list[dict],
    threshold: float,
    num_perm: int,
    shingle_n: int,
) -> tuple[list[dict], dict]:
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        print("[dedup] datasketch not installed — skipping near-dup stage (pip install datasketch)")
        return rows, {"skipped": True, "reason": "datasketch_missing"}

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes: dict[str, MinHash] = {}

    for row in rows:
        wid = row["web_id"]
        mh = MinHash(num_perm=num_perm, seed=42)
        for shingle in _shingles(row.get("text", ""), shingle_n):
            mh.update(shingle.encode("utf-8"))
        minhashes[wid] = mh
        try:
            lsh.insert(wid, mh)
        except ValueError:
            pass  # shouldn't happen after stage 0

    # Union-Find to build clusters
    parent: dict[str, str] = {r["web_id"]: r["web_id"] for r in rows}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for row in rows:
        wid = row["web_id"]
        for cand in lsh.query(minhashes[wid]):
            if cand != wid:
                union(wid, cand)

    clusters: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        clusters[find(row["web_id"])].append(row)

    kept: list[dict] = []
    cluster_log: list[dict] = []

    for _root, members in sorted(clusters.items()):
        rep = max(members, key=lambda r: (len(r.get("text", "")), r.get("web_id", "")))
        kept.append(rep)
        if len(members) > 1:
            cluster_log.append({
                "size": len(members),
                "kept_web_id": rep["web_id"],
                "kept_url": rep["url"],
                "removed": [
                    {"web_id": m["web_id"], "url": m["url"]}
                    for m in members if m["web_id"] != rep["web_id"]
                ],
            })

    report = {
        "method": "minhash",
        "threshold": threshold,
        "clusters_found": len(cluster_log),
        "pages_removed": sum(c["size"] - 1 for c in cluster_log),
        "clusters": cluster_log,
    }
    return kept, report


def stage2_embedding(
    rows: list[dict],
    cosine_threshold: float,
) -> tuple[list[dict], dict]:
    """Fallback near-dup using bge-m3 embeddings (O(n²), only for small corpora)."""
    import numpy as np
    from FlagEmbedding import FlagModel

    model = FlagModel("BAAI/bge-m3", use_fp16=True)
    texts = [_norm_text(r.get("text", ""))[:2000] for r in rows]
    embs = model.encode(texts, batch_size=32, show_progress_bar=True)
    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    embs = embs / norms

    n = len(rows)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        parent[find(a)] = find(b)

    for i in range(n):
        for j in range(i + 1, n):
            if float(np.dot(embs[i], embs[j])) >= cosine_threshold:
                union(i, j)

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    kept: list[dict] = []
    cluster_log: list[dict] = []

    for _root, idxs in sorted(clusters.items()):
        best = max(idxs, key=lambda i: (len(rows[i].get("text", "")), rows[i].get("web_id", "")))
        kept.append(rows[best])
        if len(idxs) > 1:
            cluster_log.append({
                "size": len(idxs),
                "kept_web_id": rows[best]["web_id"],
                "kept_url": rows[best]["url"],
                "removed": [
                    {"web_id": rows[i]["web_id"], "url": rows[i]["url"]}
                    for i in idxs if i != best
                ],
            })

    report = {
        "method": "embedding",
        "threshold": cosine_threshold,
        "clusters_found": len(cluster_log),
        "pages_removed": sum(c["size"] - 1 for c in cluster_log),
        "clusters": cluster_log,
    }
    return kept, report


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_dedup(dry_run: bool = False) -> None:
    from collections import Counter

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    with open(WEBSITES_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(dict(row))

    n_start = len(rows)
    kinds_start = Counter(r.get("kind", "?") for r in rows)
    print(f"Loaded {n_start} pages  ({dict(kinds_start)})  from {WEBSITES_CSV.name}")

    # ── Stage 0 ──────────────────────────────────────────────────────────────
    rows, r0 = stage0_exact(rows)
    n0 = len(rows)
    print(
        f"Stage 0 (exact dedup): -{n_start - n0} "
        f"({r0['removed_empty']} empty, {r0['removed_url_dup']} url-dup, "
        f"{r0['removed_text_dup']} text-dup) → {n0} remain"
    )

    # ── Stage 1 ──────────────────────────────────────────────────────────────
    rows, r1 = stage1_families(rows, DEDUP_KEEP)
    n1 = len(rows)
    print(
        f"Stage 1 (version families): -{n0 - n1} "
        f"({r1['families_collapsed']} families collapsed) → {n1} remain"
    )
    top_fams = sorted(r1["families"], key=lambda x: x["count_before"], reverse=True)[:5]
    for fam in top_fams:
        kept_name = fam["kept_url"].split("/")[-1].split("?")[0]
        print(f"  {fam['family']}: {fam['count_before']} → 1  (kept {kept_name})")

    # ── Stage 2 ──────────────────────────────────────────────────────────────
    if NEAR_DUP_METHOD == "minhash":
        rows, r2 = stage2_minhash(rows, MINHASH_THRESHOLD, MINHASH_NUM_PERM, MINHASH_SHINGLE)
    else:
        rows, r2 = stage2_embedding(rows, EMB_DUP_COSINE)
    n2 = len(rows)
    skipped = r2.get("skipped", False)
    print(
        f"Stage 2 (near-dup {r2.get('method', NEAR_DUP_METHOD)}): "
        + ("skipped" if skipped else f"-{n1 - n2} ({r2['clusters_found']} clusters) → {n2} remain")
    )

    kinds_final = Counter(r.get("kind", "?") for r in rows)
    print(f"\nTotal: {n_start} → {n2} pages  (removed {n_start - n2})")
    print(f"By kind — before: {dict(kinds_start)}   after: {dict(kinds_final)}")

    if dry_run:
        print("\n[dry-run] No files written.")
        _write_reports(r0, r1, r2, n_start, n2, dry_run=True)
        return

    # ── Write deduped CSV ────────────────────────────────────────────────────
    DEDUP_WEBSITES_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["web_id", "url", "kind", "title", "text"]
    rows_sorted = sorted(rows, key=lambda r: r.get("web_id", ""))
    with open(DEDUP_WEBSITES_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows_sorted)
    print(f"\nWrote {len(rows_sorted)} rows → {DEDUP_WEBSITES_CSV}")

    _write_reports(r0, r1, r2, n_start, n2)


def _write_reports(r0: dict, r1: dict, r2: dict, n_start: int, n_final: int,
                   dry_run: bool = False) -> None:
    json_path = ARTIFACTS_DIR / "dedup_report.json"
    txt_path = ARTIFACTS_DIR / "dedup_report.txt"

    if not dry_run:
        full = {"n_start": n_start, "n_final": n_final,
                "stage0": r0, "stage1": r1, "stage2": r2}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(full, f, ensure_ascii=False, indent=2)
        print(f"Wrote {json_path}")

    lines: list[str] = [
        f"Deduplication report",
        f"{'=' * 60}",
        f"Input:   {n_start} pages",
        f"Output:  {n_final} pages",
        f"Removed: {n_start - n_final} ({(n_start - n_final) / max(n_start, 1) * 100:.1f}%)",
        "",
        f"Stage 0 — exact dedup",
        f"{'-' * 40}",
        f"  Empty pages:     {r0['removed_empty']}",
        f"  URL duplicates:  {r0['removed_url_dup']}",
        f"  Text duplicates: {r0['removed_text_dup']}",
        "",
        f"Stage 1 — version families  (strategy: {DEDUP_KEEP})",
        f"{'-' * 40}",
        f"  Families with >1 version: {r1['families_collapsed']}",
        f"  Documents removed:        {r1['docs_removed']}",
        "",
    ]
    for fam in sorted(r1["families"], key=lambda x: x["count_before"], reverse=True):
        kept_name = fam["kept_url"].split("/")[-1].split("?")[0]
        date_str = f"  date={fam['kept_date']}" if fam["kept_date"] else ""
        lines.append(f"  {fam['family']:40s}  {fam['count_before']} → 1"
                     f"  kept={fam['kept_web_id']} ({kept_name}){date_str}")
        for rem in fam["removed"]:
            lines.append(f"    - removed {rem['web_id']:6s} {rem['stem']}")

    skipped = r2.get("skipped", False)
    lines += [
        "",
        f"Stage 2 — near-duplicates ({r2.get('method', '?')}  threshold={r2.get('threshold', '?')})",
        f"{'-' * 40}",
    ]
    if skipped:
        lines.append(f"  Skipped: {r2.get('reason', '')}")
    else:
        lines += [
            f"  Clusters found: {r2['clusters_found']}",
            f"  Pages removed:  {r2['pages_removed']}",
            "",
        ]
        for cl in r2.get("clusters", [])[:20]:
            lines.append(f"  Cluster size={cl['size']}  kept={cl['kept_web_id']} {cl['kept_url']}")
            for rem in cl["removed"]:
                lines.append(f"    - removed {rem['web_id']:6s} {rem['url']}")

    report_text = "\n".join(lines) + "\n"
    print("\n" + report_text)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"Wrote {txt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deduplicate websites.csv before chunking")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report only, do not write output files")
    args = parser.parse_args()
    run_dedup(dry_run=args.dry_run)
