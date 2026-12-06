"""
eval_queries.py - evaluation of the search results (Konzultacia 5).

Compares, for 15 queries (1-10 used while developing, 11-15 held out), our indexes with Google and with the search of the crawled
domain (pfaf.org):

    old        own TF index of part 1 (IDF smooth)                  indexer.py
    lucene_or  Lucene index, default OR                            lucene_index.py
    lucene_and Lucene index, all words required (AND)
    lucene_fz  Lucene index, OR + fuzzy (~1) on every word
    lucene_auto Lucene index, any word but all words first, typo repaired when nothing matches
    google     google.com, query "site:pfaf.org <query>"            eval/google_results.json
    site       the search box at the top of pfaf.org (Google Custom Search)   eval/external_results.json
    name       pfaf.org database search "Search by name"            eval/external_results.json

The Google and pfaf.org results were collected by hand on 30. 11. 2026 and are stored in
eval/*.json (they cannot be re-run offline). Our indexes are run live.

Relevance is judged by rules over the PFAF fields of every plant (see QUERIES), so all
systems are judged by the same independent criterion. Metrics: P@5, P@10, nDCG@10 and the
measures of the lecture on evaluation (ir_metrics.py): recall, average precision / MAP,
11-point interpolated precision and F1. The relevant set R of a query is known exactly (the rule
is evaluated over all plants), so recall needs no pooling.

    python eval_queries.py                  # DokuWiki tables for the report
    python eval_queries.py -k 5             # rows shown per query

Needs both indexes (python indexer.py build, python lucene_search.py build) and PyLucene
(run it in the Docker image, see README.md).
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from urllib.parse import unquote

import indexer
import ir_metrics as ir
from lucene_index import INDEX_DIR, PLANTS_WIKI_PATH, Searcher

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, "eval")

TEXT_FIELDS = ("summary", "physical_characteristics", "edible_uses", "medicinal_uses", "other_uses",
               "special_uses", "cultivation", "known_hazards", "habitats", "propagation",
               "weed_potential_text", "carbon_farming")
N_FIXING = re.compile(r"fix(?:es|ing)? nitrogen|nitrogen.fix")


def alltext(row):
    return " ".join(row.get(f) or "" for f in TEXT_FIELDS).lower()


def names(row):
    return ((row.get("common_name") or "") + " " + (row.get("wiki_common_names") or "")).lower()


def rating(row, field):
    try:
        return int(row.get(field) or 0)
    except ValueError:
        return 0


# Each query: id, text, type, description of relevance, gain(row) -> 0, 1 or 2.
def _okra(r):
    if r["latin_name"].lower() == "abelmoschus esculentus":
        return 2
    return 1 if re.search(r"\bokra\b", names(r)) else 0


def _silver_fir(r):
    if r["latin_name"].lower() == "abies alba":
        return 2
    return 1 if "silver fir" in names(r) else 0


def _rosemary(r):
    if r["latin_name"].lower() == "rosmarinus officinalis":
        return 2
    return 1 if "rosemary" in names(r) else 0


WOUND = re.compile(r"wound|cuts|ulcer|sores|vulnerary|bruise|boil")


def _wound(r):
    uses = (r.get("medicinal_uses") or "").lower()
    return int(("poultice" in uses and WOUND.search(uses) is not None)
               or re.search(r"wound[- ]heal|vulnerary", uses) is not None)


def _typo(r):
    name = r["latin_name"].lower()
    if name == "rosmarinus officinalis":
        return 2
    return 1 if name.startswith("rosmarinus") else 0


QUERIES = [
    ("okra", "common name", "Abelmoschus esculentus = 2; another plant with 'okra' in a name = 1", _okra),
    ("silver fir", "common name (wiki)", "Abies alba = 2; another plant with 'silver fir' in a name = 1", _silver_fir),
    ("rosemary", "common name, many meanings",
     "Rosmarinus officinalis = 2; another plant with 'rosemary' in a name = 1", _rosemary),
    ("nitrogen fixing hedge", "uses, several words",
     "text says it fixes nitrogen AND hedge is in the uses/summary",
     lambda r: int(bool(N_FIXING.search(alltext(r))) and
                   "hedge" in ((r.get("other_uses") or "") + (r.get("special_uses") or "") +
                               (r.get("summary") or "")).lower())),
    ("edible fruit shade tolerant", "uses + condition",
     "edibility rating >= 3, fruit in the edible uses, care says semi-shade or full shade",
     lambda r: int(rating(r, "edibility_rating") >= 3 and "fruit" in (r.get("edible_uses") or "").lower()
                   and re.search(r"semi-shade|full shade", (r.get("care") or "").lower()) is not None)),
    ("wound healing poultice", "medicinal use",
     "medicinal uses mention a poultice for wounds, cuts, ulcers, sores or boils, or wound healing",
     lambda r: _wound(r)),
    ("rosmarnus", "typo in a name", "Rosmarinus officinalis = 2; another Rosmarinus = 1", _typo),
    ("drought tolerant ground cover", "natural language, condition",
     "text mentions drought and ground cover",
     lambda r: int("drought" in alltext(r) and "ground cover" in alltext(r))),
    ("plants for sore throat", "natural language, medicinal",
     "medicinal uses mention sore throat",
     lambda r: int("sore throat" in (r.get("medicinal_uses") or "").lower())),
    ("edible plants for clay soil", "natural language, condition",
     "edibility rating >= 4 and the page says it grows in heavy (clay) soils",
     lambda r: int(rating(r, "edibility_rating") >= 4 and "heavy (clay)" in alltext(r))),
    # held-out test queries (added after the Lucene 'auto' mode was designed, each run once)
    ("edible leaves for salad", "natural language, uses",
     "edibility rating >= 3 and the edible uses mention leaves and salad",
     lambda r: int(rating(r, "edibility_rating") >= 3 and "salad" in (r.get("edible_uses") or "").lower()
                   and "leaves" in (r.get("edible_uses") or "").lower())),
    ("plants for cough", "natural language, medicinal",
     "medicinal uses mention cough",
     lambda r: int(re.search(r"\bcough", (r.get("medicinal_uses") or "").lower()) is not None)),
    ("dye plants", "short, uses",
     "the other uses mention a dye",
     lambda r: int(re.search(r"\bdye", (r.get("other_uses") or "").lower()) is not None)),
    ("lavander", "typo in a common name",
     "Lavandula angustifolia = 2; another Lavandula or a plant called lavender = 1",
     lambda r: 2 if r["latin_name"].lower() == "lavandula angustifolia" else
     int(r["latin_name"].lower().startswith("lavandula") or "lavender" in names(r))),
    ("wild strawberry", "common name, two words",
     "Fragaria vesca = 2; another plant with 'strawberry' in a name = 1",
     lambda r: 2 if r["latin_name"].lower() == "fragaria vesca" else int("strawberry" in names(r))),
]
N_DEV = 10            # the first 10 queries were used to find and fix the problems, the rest is the test set

SYSTEMS = [("google", "Google (site:pfaf.org)"), ("site", "pfaf.org search bar"),
           ("name", "pfaf.org search by name"), ("old", "old index"), ("lucene_or", "Lucene OR"),
           ("lucene_and", "Lucene AND"), ("lucene_fz", "Lucene fuzzy"), ("lucene_auto", "Lucene auto")]
SHOWN = ("google", "site", "old", "lucene_or", "lucene_auto")      # columns of the per-query tables
LUCENE_OPTIONS = {"lucene_or": {}, "lucene_and": {"operator": "and"}, "lucene_fz": {"fuzzy": True},
                  "lucene_auto": {"operator": "auto"}}
BOOST_SWEEP = (1.0, 3.0, 10.0)


# ---------------------------------------------------------------- plants and judgments
class Plants:
    def __init__(self, path):
        with open(path, encoding="utf-8", newline="") as f:
            self.rows = list(csv.DictReader(f, delimiter="\t"))
        self.key = {}
        for row in self.rows:
            self.key.setdefault(self.norm(row["latin_name"]), row["latin_name"])
        self.by_name = {row["latin_name"]: row for row in self.rows}
        self.gains = {}
        for qid, query in enumerate(QUERIES):
            gain = query[3]
            self.gains[qid] = {row["latin_name"]: gain(row) for row in self.rows}

    @staticmethod
    def norm(text):
        return re.sub(r"\s+", " ", re.sub(r"[_+]|%20", " ", text)).strip().lower()

    def resolve(self, text):
        """Name as written on pfaf.org -> a plant of our data, ('genus', name) or None."""
        key = self.norm(text)
        if key in self.key:
            return self.key[key]
        starts = [k for k in self.key if k.startswith(key + " ") or (len(key) >= 3 and k.startswith(key))]
        if starts:
            shortest = min(starts, key=len)
            if all(k.startswith(shortest) for k in starts):
                return self.key[shortest]
        if " " not in key and any(k.startswith(key + " ") for k in self.key):
            return ("genus", text)
        return None

    def genus_gain(self, genus, qid):
        low = genus.lower() + " "
        best = max((g for name, g in self.gains[qid].items() if name.lower().startswith(low)), default=0)
        return min(best, 1)          # a genus page is never "the best answer"


def resolve_title(plants, title):
    tokens = plants.norm(re.split(r" - | pfaf plant|\.\.\.", title, flags=re.I)[0]).split()
    if tokens and tokens[0] == "pfaf":                 # "PFAF Plant Database ...": a site page
        return "page"
    for count in range(min(len(tokens), 4), 0, -1):
        found = plants.resolve(" ".join(tokens[:count]))
        if found and count == 1 and not isinstance(found, tuple):
            found = ("genus", tokens[0])             # a lone first word is a genus page
        if found:
            return found
    return None


def external_rows(plants, qid, items):
    """items: list of ('plant', name) / ('title', title) / ('page', label) -> [(label, gain)]."""
    rows, seen = [], set()
    for kind, value in items:
        if kind == "page":
            rows.append((f"[page] {value}", 0))
            continue
        found = plants.resolve(value) if kind == "plant" else resolve_title(plants, value)
        if found == "page":
            rows.append((f"[page] {value}", 0))
        elif found is None:
            rows.append((f"[not crawled] {value}", None))    # a plant page we do not have: not judged
        elif isinstance(found, tuple):
            gain = plants.genus_gain(found[1], qid)
            rows.append((f"{found[1]} (genus)", gain))
        elif found in seen:
            rows.append((f"{found} (duplicate)", 0))
        else:
            seen.add(found)
            rows.append((found, plants.gains[qid][found]))
    return rows


def site_items(paths):
    items = []
    for path in paths:
        match = re.search(r"latinname=([^&]+)", path, flags=re.I)
        if match:
            items.append(("plant", unquote(match.group(1))))
        elif "cmspage" in path:
            items.append(("page", "cmspage " + path.rsplit("=", 1)[-1]))
        else:
            items.append(("page", path.strip("/").split("/")[-1][:40] or path))
    return items


# ---------------------------------------------------------------- metrics
def dcg(gains):
    return sum(g / math.log2(rank + 2) for rank, g in enumerate(gains))


def metrics(rows, ideal_gains):
    gains = [g for _, g in rows if g is not None][:10]      # condensed list: unjudged items left out
    gains += [0] * (10 - len(gains))
    p5 = sum(1 for g in gains[:5] if g > 0) / 5
    p10 = sum(1 for g in gains if g > 0) / 10
    ideal = dcg(sorted(ideal_gains, reverse=True)[:10])
    return p5, p10, (dcg(gains) / ideal if ideal else 0.0)


def timed(function, repeat=20):
    function()
    started = time.perf_counter()
    for _ in range(repeat):
        function()
    return (time.perf_counter() - started) / repeat * 1000.0


def mark(gain):
    if gain is None:
        return ""
    return " ✔✔" if gain >= 2 else (" ✔" if gain else "")


def cell(label, gain):
    label = label.replace("|", "-")                  # a pipe would break the wiki table
    label = label if len(label) <= 34 else label[:33] + "…"
    return label + mark(gain)


# ---------------------------------------------------------------- main
def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="evaluation: our indexes vs Google vs pfaf.org")
    parser.add_argument("-k", type=int, default=5, help="rows shown per query (metrics always use 10)")
    parser.add_argument("--plants", default=PLANTS_WIKI_PATH)
    parser.add_argument("--old-index", default=indexer.INDEX_DIR)
    parser.add_argument("--new-index", default=INDEX_DIR)
    parser.add_argument("--eval-dir", default=EVAL_DIR)
    args = parser.parse_args(argv)

    plants = Plants(args.plants)
    with open(os.path.join(args.eval_dir, "external_results.json"), encoding="utf-8") as f:
        external = json.load(f)["queries"]
    with open(os.path.join(args.eval_dir, "google_results.json"), encoding="utf-8") as f:
        google = json.load(f)["queries"]
    old = indexer.Index(args.old_index)

    scores = {system: [] for system, _ in SYSTEMS}          # (p5, p10, ndcg) per query
    lecture = []             # per query: relevant count, top-10 flags of all systems, full rankings of ours
    times = []
    total_text = []
    with Searcher(args.new_index) as new:
        for qid, (text, kind, description, _gain) in enumerate(QUERIES):
            ideal = [g for g in plants.gains[qid].values() if g]
            ext, goo = external[text], google[text]
            lists = {
                "google": external_rows(plants, qid, [("title", t) if k == "plant" else ("page", t)
                                                      for t, k in goo]),
                "site": external_rows(plants, qid, site_items(ext["pfaf_site_search"]["top"])),
                "name": external_rows(plants, qid, [("plant", n) for n in ext["pfaf_name_search"]["top"]]),
            }
            old_hits = [old.docs[d]["latin_name"] for d, _ in old.search(text, "smooth", 10)]
            lists["old"] = [(n, plants.gains[qid].get(n, 0)) for n in old_hits]
            hits, ms, fallback = {}, {}, False
            for system, opt in LUCENE_OPTIONS.items():
                outcome = new.search(text, 10, **opt)
                hits[system] = outcome["hits"]
                if system == "lucene_auto":
                    fallback = outcome["fuzzy_fallback"]
                lists[system] = [(str(r["latin_name"]), plants.gains[qid].get(str(r["latin_name"]), 0))
                                 for r in outcome["results"]]
                ms[system] = timed(lambda opt=opt: new.search(text, 10, **opt))
            ms["old"] = timed(lambda: old.search(text, "smooth", 10))
            times.append((text, ms))
            hits["old"] = len({d for term in set(indexer.tokenize(text))
                               for d, _ in old.postings.get(term, ())})
            for system, _ in SYSTEMS:
                scores[system].append(metrics(lists[system], ideal))

            relevant = {n for n, g in plants.gains[qid].items() if g}
            depth = len(plants.rows)                      # the whole ranking: every returned plant
            full = {"old": [old.docs[d]["latin_name"] for d, _ in old.search(text, "smooth", depth)]}
            for system, opt in LUCENE_OPTIONS.items():
                full[system] = [str(r["latin_name"]) for r in new.search(text, depth, **opt)["results"]]
            lecture.append({
                "r": len(relevant),
                "top": {s: [g > 0 for _, g in lists[s] if g is not None][:10] for s, _ in SYSTEMS},
                "full": {s: [n in relevant for n in names] for s, names in full.items()},
            })

            print(f"\n===== Query {qid + 1}: {text} ({kind}) =====\n")
            print(f"Relevant (rule over PFAF data): {description}; {len(ideal)} plants of "
                  f"{len(plants.rows)} are relevant.\n")
            print("^ # ^ " + " ^ ".join(dict(SYSTEMS)[s] for s in SHOWN) + " ^")
            for rank in range(args.k):
                row = [cell(*lists[s][rank]) if rank < len(lists[s]) else "" for s in SHOWN]
                print(f"| {rank + 1} | " + " | ".join(row) + " |")
            print("\nHits: google " + ext_total(goo) + ", pfaf.org bar " + ext["pfaf_site_search"]["total"] +
                  f", pfaf.org name search {ext['pfaf_name_search']['total']}, old {hits['old']}, "
                  f"Lucene OR {hits['lucene_or']}, AND {hits['lucene_and']}, fuzzy {hits['lucene_fz']}, "
                  f"auto {hits['lucene_auto']}" + (" (after the fuzzy fallback)." if fallback else "."))
            total_text.append(text)

    count = len(total_text)
    groups = (("queries 1-%d (used to find the problems)" % N_DEV, range(0, N_DEV)),
              ("queries %d-%d (held-out test set)" % (N_DEV + 1, count), range(N_DEV, count)),
              ("all %d queries" % count, range(0, count)))

    print("\n===== Summary: nDCG@10 per query =====\n")
    print("^ Query ^ " + " ^ ".join(label for _, label in SYSTEMS) + " ^")
    for qid, text in enumerate(total_text):
        print(f"| {qid + 1}. {text} | " + " | ".join(f"{scores[s][qid][2]:.2f}" for s, _ in SYSTEMS) + " |")
    for title, ids in groups:
        ids = list(ids)
        print(f"| **mean, {title}** | " +
              " | ".join(f"**{sum(scores[s][i][2] for i in ids) / len(ids):.2f}**" for s, _ in SYSTEMS) + " |")

    for title, ids in groups:
        ids = list(ids)
        print(f"\n===== Summary: means over {title} =====\n")
        print("^ System ^ P@5 ^ P@10 ^ nDCG@10 ^")
        for system, label in SYSTEMS:
            p5, p10, ndcg = (sum(scores[system][i][m] for i in ids) / len(ids) for m in range(3))
            print(f"| {label} | {p5:.2f} | {p10:.2f} | {ndcg:.2f} |")

    own = [s for s, _ in SYSTEMS if s in lecture[0]["full"]]
    label_of = dict(SYSTEMS)

    print("\n===== Summary: lecture measures, top 10 results (all systems) =====\n")
    print("^ System ^ P@10 ^ R@10 ^ AP@10 ^")
    for system, label in SYSTEMS:
        rows = [(ir.precision_at(q["top"][system], 10), ir.recall_at(q["top"][system], 10, q["r"]),
                 ir.average_precision(q["top"][system], q["r"], cutoff=10, denominator=min(q["r"], 10)))
                for q in lecture]
        print(f"| {label} | " + " | ".join(f"{ir.mean(r[m] for r in rows):.2f}" for m in range(3)) + " |")

    print("\n===== Summary: lecture measures, whole ranking (our systems) =====\n")
    print("^ System ^ MAP ^ P11 (11-point) ^ R@100 ^ P (all returned) ^ R (all returned) ^ F1 (all returned) ^")
    for system in own:
        flags = [(q["full"][system], q["r"]) for q in lecture]
        sets = [ir.set_measures(f, r) for f, r in flags]
        cells = [ir.mean(ir.average_precision(f, r) for f, r in flags),
                 ir.mean(ir.eleven_point_average(f, r) for f, r in flags),
                 ir.mean(ir.recall_at(f, 100, r) for f, r in flags)]
        cells += [ir.mean(x[m] for x in sets) for m in range(3)]
        print(f"| {label_of[system]} | " + " | ".join(f"{c:.2f}" for c in cells) + " |")

    print("\n===== Summary: average precision per query (our systems) =====\n")
    print("^ Query ^ relevant ^ " + " ^ ".join(label_of[s] for s in own) + " ^")
    ap = {s: [ir.average_precision(q["full"][s], q["r"]) for q in lecture] for s in own}
    for qid, text in enumerate(total_text):
        print(f"| {qid + 1}. {text} | {lecture[qid]['r']} | " + " | ".join(f"{ap[s][qid]:.2f}" for s in own) + " |")
    for title, ids in groups:
        ids = list(ids)
        print(f"| **MAP, {title}** | | " + " | ".join(f"**{ir.mean(ap[s][i] for i in ids):.2f}**" for s in own) + " |")

    print("\n===== Summary: interpolated precision at 11 recall levels (our systems, mean over queries) =====\n")
    print("^ Recall ^ " + " ^ ".join(label_of[s] for s in own) + " ^")
    curves = {s: [ir.interpolated_precision(q["full"][s], q["r"]) for q in lecture] for s in own}
    for index, level in enumerate(ir.LEVELS):
        print(f"| {level:.1f} | " + " | ".join(f"{ir.mean(c[index] for c in curves[s]):.2f}" for s in own) + " |")

    print("\n===== Summary: time per query (ms, our systems) =====\n")
    print("^ Query ^ old ^ Lucene OR ^ Lucene AND ^ Lucene fuzzy ^ Lucene auto ^")
    for text, ms in times:
        print(f"| {text} | {ms['old']:.1f} | {ms['lucene_or']:.1f} | {ms['lucene_and']:.1f} | "
              f"{ms['lucene_fz']:.1f} | {ms['lucene_auto']:.1f} |")

    print("\n===== Summary: Lucene auto, weight of the 'all words' clause =====\n")
    print("^ Boost ^ P@5 (1-10) ^ nDCG@10 (1-10) ^ P@5 (test) ^ nDCG@10 (test) ^")
    import lucene_index
    default_boost = lucene_index.COORD_BOOST
    with Searcher(args.new_index) as new:
        for boost in BOOST_SWEEP:
            lucene_index.COORD_BOOST = boost
            rows = []
            for qid, query in enumerate(QUERIES):
                found = [(str(r["latin_name"]), plants.gains[qid].get(str(r["latin_name"]), 0))
                         for r in new.search(query[0], 10, operator="auto")["results"]]
                rows.append(metrics(found, [g for g in plants.gains[qid].values() if g]))
            cells = []
            for ids in (range(0, N_DEV), range(N_DEV, count)):
                ids = list(ids)
                cells += [f"{sum(rows[i][m] for i in ids) / len(ids):.2f}" for m in (0, 2)]
            print(f"| {boost:g} | " + " | ".join(cells) + " |")
    lucene_index.COORD_BOOST = default_boost
    print("\n(✔ = relevant, ✔✔ = the best answer; [page] = a non-plant page of pfaf.org, counts as "
          "not relevant; (genus) = a genus page, judged by the best plant of the genus.)")


def ext_total(google_rows):
    return f"{len(google_rows)} shown"


if __name__ == "__main__":
    main()
