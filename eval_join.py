"""
eval_join.py - gold standard for the join of PFAF plants with Wikipedia articles.

The join (spark_join.py) pairs a PFAF plant with a Wikipedia article by the Latin name. A person
checks a random sample of the pairs: is the article really about this plant? The checked sample is
the gold standard; from it we estimate the precision of the join, per match type and overall
(the strata are weighted by their size). A second, smaller sample of the plants that were NOT
joined says how many of them do have an article (so the recall of the join can be estimated).

    python eval_join.py sample              # writes eval/join_gold.tsv and eval/join_missing.tsv
                                            #  (open them, fill the columns correct / has_article)
    python eval_join.py score               # DokuWiki tables with the estimates

join_gold.tsv     correct = y (the article is about this plant, taxon or its synonym) | n | ? (unsure)
join_missing.tsv  has_article = y (an English Wikipedia article about the plant exists) | n | ?
"""

import argparse
import csv
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLANTS_WIKI = os.path.join(HERE, "data", "joined", "plants_wiki.tsv")
GOLD = os.path.join(HERE, "eval", "join_gold.tsv")
MISSING = os.path.join(HERE, "eval", "join_missing.tsv")
SEED = 2026
PER_TYPE = {"taxobox": 20, "redirect": 15, "binomial": 15, "title": 15}
MISSING_SAMPLE = 30
GOLD_COLUMNS = ["latin_name", "wiki_title", "wiki_match", "wiki_taxon", "wiki_lead", "correct", "note"]
MISSING_COLUMNS = ["latin_name", "common_name", "family", "has_article", "wiki_title_found", "note"]


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path, columns, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_sample(plants, seed=SEED, per_type=None, missing_count=MISSING_SAMPLE):
    """Stratified random sample of the joined pairs and a random sample of the plants without a pair."""
    per_type = per_type or PER_TYPE
    rng = random.Random(seed)
    gold = []
    for match, count in per_type.items():
        stratum = sorted((p for p in plants if p["wiki_match"] == match), key=lambda p: p["latin_name"])
        for plant in rng.sample(stratum, min(count, len(stratum))):
            lead = " ".join((plant.get("wiki_lead") or "").split())
            gold.append({"latin_name": plant["latin_name"], "wiki_title": plant["wiki_title"],
                         "wiki_match": match, "wiki_taxon": plant.get("wiki_taxon", ""),
                         "wiki_lead": lead[:160], "correct": "", "note": ""})
    unmatched = sorted((p for p in plants if not p["wiki_match"]), key=lambda p: p["latin_name"])
    missing = [{"latin_name": p["latin_name"], "common_name": p.get("common_name", ""),
                "family": p.get("family", ""), "has_article": "", "wiki_title_found": "", "note": ""}
               for p in rng.sample(unmatched, min(missing_count, len(unmatched)))]
    return gold, missing


def wilson(successes, total, z=1.96):
    """95 % Wilson interval of a proportion (a sample of a few dozen pairs is small)."""
    if not total:
        return 0.0, 0.0
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def judged(rows, column):
    """(yes, no, unsure) counts; empty cells are not judged yet."""
    values = [(r.get(column) or "").strip().lower() for r in rows]
    return values.count("y"), values.count("n"), values.count("?")


def estimate(plants, gold, missing):
    """Precision of the join per match type and overall, share of the unjoined plants with an article,
    and the estimated recall. Unsure pairs count as not correct (the pessimistic reading)."""
    sizes = {}
    for plant in plants:
        sizes[plant["wiki_match"]] = sizes.get(plant["wiki_match"], 0) + 1
    joined = sum(count for match, count in sizes.items() if match)
    result = {"types": [], "joined": joined, "unjoined": sizes.get("", 0)}
    precision_total = 0.0
    for match in PER_TYPE:
        rows = [r for r in gold if r["wiki_match"] == match]
        yes, no, unsure = judged(rows, "correct")
        checked = yes + no + unsure
        p = yes / checked if checked else 0.0
        low, high = wilson(yes, checked)
        result["types"].append({"match": match, "size": sizes.get(match, 0), "checked": checked, "correct": yes,
                                "wrong": no, "unsure": unsure, "precision": p, "low": low, "high": high})
        precision_total += sizes.get(match, 0) * p
    result["precision"] = precision_total / joined if joined else 0.0
    yes, no, unsure = judged(missing, "has_article")
    checked = yes + no + unsure
    share = yes / checked if checked else 0.0
    result["missing"] = {"checked": checked, "has_article": yes, "none": no, "unsure": unsure, "share": share,
                         "interval": wilson(yes, checked)}
    result["recall"] = None                          # not estimated until the sample is checked
    if checked:
        true_found = joined * result["precision"]
        missed = result["unjoined"] * share
        result["recall"] = true_found / (true_found + missed) if true_found + missed else 0.0
    return result


def fmt(value):
    return f"{value * 100:.0f} %"


def print_report(result):
    print("^ Match type ^ Pairs in the join ^ Checked ^ Correct ^ Wrong ^ Unsure ^ Precision ^ 95 % interval ^")
    for t in result["types"]:
        print(f"| {t['match']} | {t['size']} | {t['checked']} | {t['correct']} | {t['wrong']} | {t['unsure']} | "
              f"{fmt(t['precision'])} | {fmt(t['low'])} - {fmt(t['high'])} |")
    checked = sum(t["checked"] for t in result["types"])
    correct = sum(t["correct"] for t in result["types"])
    print(f"| **whole join (weighted by the size of the type)** | **{result['joined']}** | **{checked}** | **{correct}** | "
          f"| | **{fmt(result['precision'])}** | |")
    m = result["missing"]
    print()
    if not m["checked"]:
        print("Recall of the join: not estimated (fill the column has_article in eval/join_missing.tsv).")
        return
    print("^ Plants without a pair ^ Checked ^ Article exists ^ No article ^ Unsure ^ Share with an article ^")
    print(f"| {result['unjoined']} | {m['checked']} | {m['has_article']} | {m['none']} | {m['unsure']} | "
          f"{fmt(m['share'])} ({fmt(m['interval'][0])} - {fmt(m['interval'][1])}) |")
    print()
    print(f"Estimated recall of the join: {fmt(result['recall'])}")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="gold standard of the PFAF - Wikipedia join")
    parser.add_argument("command", choices=["sample", "score"])
    parser.add_argument("--plants", default=PLANTS_WIKI)
    parser.add_argument("--gold", default=GOLD)
    parser.add_argument("--missing", default=MISSING)
    args = parser.parse_args(argv)
    plants = read_tsv(args.plants)
    if args.command == "sample":
        gold, missing = make_sample(plants)
        write_tsv(args.gold, GOLD_COLUMNS, gold)
        write_tsv(args.missing, MISSING_COLUMNS, missing)
        print(f"wrote {len(gold)} pairs to {args.gold} and {len(missing)} plants to {args.missing}")
        return
    print_report(estimate(plants, read_tsv(args.gold), read_tsv(args.missing)))


if __name__ == "__main__":
    main()
