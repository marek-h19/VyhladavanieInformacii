# PFAF plant search (VI 2026)

Crawler, regex extractor, own TF index with several IDF methods (part 1), Spark
processing with a Wikipedia join (part 2), a PyLucene index (part 3) and its evaluation (part 4) for
[pfaf.org](https://pfaf.org).
Part 1 uses only the Python standard library (`requests` for the crawler, `tiktoken`
optional for token counts); part 2 needs `pyspark` and Java 17+.
No database, no pandas, no NLTK.

## Part 1: crawl, extract, index

```
pip install requests tiktoken
python pfaf_crawler.py --max-fetches 0   # crawl everything, resumable (data/pages.tsv)
python extract_all.py                    # data/raw_html -> data/plants_full.tsv
python indexer.py build                  # data/index/
python indexer.py search "edible fruit shade" --idf smooth -k 10
python indexer.py compare "nitrogen fixing hedge"   # DokuWiki tables, all IDF methods
python stats.py                          # statistics table for the report
python -m unittest test_extractor test_indexer -v
```

Edit the contact address in `HEADERS` (`pfaf_crawler.py`) before crawling.
`retry_failed.py` re-downloads plants that failed with a timeout.

## Part 2: Spark and Wikipedia

```
pip install pyspark                      # needs a JDK 17 or newer (java -version)
python spark_extract.py --out data/plants_full_spark.tsv     # extraction as a Spark job
python spark_wiki.py C:\dumps\enwiki   # dump -> data/wiki/
python spark_join.py                     # data/plants_full.tsv + data/wiki -> data/joined/
python -m unittest test_wiki_parse test_spark_pipeline -v   # parser and Spark tests
```

* `spark_wiki.py` accepts one file, a glob (`dumps\enwiki*.bz2`) or a folder with dump parts.
  A numbered part of the dump (`enwiki-latest-pages-articlesN.xml-p...bz2`) is enough for a
  trial run. On Windows download **all numbered parts** into one folder and pass the folder:
  `python spark_wiki.py C:\dumps\enwiki`. Each part is one Spark task, so all cores work.
* `--reader python` (default on Windows) streams every dump file with Python's `bz2` module
  and needs no Hadoop file system. `--reader hadoop` (default on Linux/WSL) splits even one
  big `.bz2` file into blocks. Both give the same result (checked by a test).
* Measured here: about 20 MB/s of uncompressed wikitext per core (decompression dominates).
* All jobs run with `--master local[*]`; the same code runs on a cluster by passing another
  `--master`. Use `--memory 8g` for the full dump.
* No `winutils.exe` is needed: the jobs avoid Hadoop file operations (the workers read the
  files themselves, results are written with the csv module, not with `df.write`). If Spark
  cannot start a Python worker, set `PYSPARK_PYTHON` to your python.exe.

## Part 3: Lucene index (PyLucene)

PyLucene cannot be installed with `pip` on Windows; use the Docker image `coady/pylucene`
(Lucene 10). The project folder is mounted into the container, so the data and the index
stay on your disk:

```
docker run -it --rm -v ${PWD}:/work -w /work coady/pylucene bash     # PowerShell, in the project folder
# inside the container:
python lucene_search.py build                           # data/joined/plants_wiki.tsv -> data/index_lucene
python lucene_search.py search "silver fir"
python lucene_search.py search "edible fruit shade" --mode and
python lucene_search.py search "plants for sore throat" --mode auto   # all words first, stop words dropped, typo repair
python lucene_search.py search '"nitrogen fixing" family:Fabaceae edibility>=3'
python lucene_search.py search "rosmarinus offcinalis" --fuzzy
python indexer.py search "silver fir" --engine lucene   # the same, from the part-1 application
python indexer.py build                                  # old index (needed once for the comparison)
python compare_queries.py                                # old vs new index, DokuWiki tables
python -m unittest test_lucene_index test_query_syntax -v
```

Query language: `AND OR NOT + -`, `"phrase"~slop`, `word~1` (fuzzy), `abies*` (prefix),
`field:value`, filters `family:` `category:` `status:` `care:` `match:` `wiki:yes|no`,
ranges `edibility>=4` `medicinal>=3` `otheruses<=2` `hardiness:7` `wikilen>=20000`
(details in `query_syntax.py`). `test_query_syntax.py` needs no Lucene and runs anywhere.
`lucene_index.py` starts the JVM on import (PyLucene's `lucene.initVM`).

## Part 4: evaluation

```
# inside the Docker container, after `python indexer.py build` and `python lucene_search.py build`
python eval_queries.py -k 5              # DokuWiki tables: 15 queries, P@5, P@10, nDCG@10, MAP, 11-point precision, F1, timings
python eval_join.py score                # precision of the PFAF - Wikipedia join (gold standard)
```

`eval_queries.py` compares the old index, Lucene (OR, AND, fuzzy, auto) with Google
(`site:pfaf.org <query>`), the search bar of pfaf.org and the "Search by name" form of pfaf.org.
The external results were collected by hand on 30. 11. 2026 and are stored in
`eval/google_results.json` and `eval/external_results.json` (they cannot be re-run offline).
Relevance is a rule over the PFAF fields of every plant (see `QUERIES` in the script), the same
for all systems. Queries 1-10 were used to find problems of the search (stop words in AND queries,
OR overweighting one name word), queries 11-15 are a held-out test set.

The Lucene mode `auto` (`--mode auto`, `operator="auto"` in `Searcher`) is OR plus a boosted AND
clause (all words first), stop words are dropped (`query_syntax.drop_stopwords`) and a query without
any hit is repeated with fuzzy words. The default mode stays `or`.

Measures from the lecture "Hodnotenie uspesnosti" are in `ir_metrics.py`: precision and recall of a
set, recall@k, average precision (AP, MAP), 11-point interpolated precision (P11) and F1.
`test_ir_metrics.py` reproduces the examples of the lecture (AP 0.56 and 0.62, MAP 0.59, P11 0.61).
`eval_queries.py` prints P@10, R@10 and AP@10 for all systems (Google and the pfaf.org search
return only 10 results, so AP@10 uses the denominator min(r, 10)) and MAP, P11, R@100 and
P/R/F1 of the whole result for our systems. R@10 is bounded by 10/r, so it is only used to
compare systems; set-based F1 ignores the order of the ranking.

Gold standards: the relevance rule of every query (automatic, not judged by a person) and, for the
join, a hand-checked sample. `python eval_join.py sample` draws a random sample of 65 joined pairs
(20 taxobox, 15 each redirect, binomial, title; seed 2026) to `eval/join_gold.tsv` and 30
unmatched plants to `eval/join_missing.tsv`. The column `correct` (y / n / ?) of the first file is
filled by a person; `python eval_join.py score` prints the precision per match type with a 95 %
Wilson interval and for the whole join (weighted by the size of the type, `?` counts as wrong).
Filling `has_article` in the second file adds an estimate of the recall of the join. The sample is
small and judged by one person, so the numbers are orientation only. Running `sample` again
overwrites the checked files.

## Files

| File | Purpose |
|---|---|
| `pfaf_crawler.py` | crawler: robots.txt, retries, resume, saves HTML and logs every fetch |
| `diverse_frontier.py` | frontier that prefers pages revealing new plant clusters |
| `extractor.py` | regex extraction of 27 fields by element id |
| `extract_all.py` | re-extracts all saved pages, prints field coverage |
| `indexer.py` | inverted TF index, IDF methods `classic`, `smooth`, `max`, CLI search |
| `stats.py` | crawl statistics, tiktoken token counts |
| `retry_failed.py` | retries failed plant downloads |
| `spark_common.py` | SparkSession, paths, TSV helpers shared by the Spark jobs |
| `spark_extract.py` | PFAF extraction as a Spark job (same result as `extract_all.py`) |
| `wiki_parse.py` | regex parser of dump records: taxobox, lead, categories, redirects, name keys |
| `spark_wiki.py` | Spark job: Wikipedia dump -> taxobox articles and redirects of PFAF genera |
| `spark_join.py` | Spark job: join of PFAF plants with Wikipedia articles, join statistics |
| `lucene_index.py` | PyLucene: fields, analyzers, index building, searcher |
| `lucene_search.py` | application: build and search the Lucene index (CLI) |
| `query_syntax.py` | filter/range syntax around the Lucene query parser (no Lucene needed) |
| `compare_queries.py` | old index vs Lucene index on the same queries (DokuWiki tables) |
| `test_extractor.py`, `test_indexer.py` | unit tests of part 1 |
| `test_lucene_index.py`, `test_query_syntax.py` | unit tests of the Lucene index and the query syntax |
| `test_wiki_parse.py`, `test_spark_pipeline.py` | unit tests of the parser and the Spark pipeline |
| `eval_queries.py` | evaluation: 15 queries, Google / pfaf.org / old index / Lucene, P@k, nDCG, MAP, P11 |
| `ir_metrics.py`, `test_ir_metrics.py` | measures from the lecture (recall, AP, MAP, P11, F1) and their tests |
| `eval_join.py`, `test_eval_join.py` | gold standard of the join: sample, precision, estimated recall, tests |
| `eval/` | Google and pfaf.org results collected on 30. 11. 2026 (JSON), join gold standard (`join_gold.tsv`, `join_missing.tsv`) |
