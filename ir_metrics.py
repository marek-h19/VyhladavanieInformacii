"""
ir_metrics.py - the evaluation measures of the lecture "Hodnotenie uspesnosti" (no Lucene needed).

A ranked result list is a list of booleans ("flags": is the result relevant?), r is the number
of all relevant documents of the query (|R|). For our own indexes r is known exactly because the
relevance rule is evaluated over every plant, so the "recall problem" of the lecture (slide 20)
does not occur.

    precision / recall / F1 of a set      slides 4-5 and 26    P = TP/|I|, R = TP/|R|, F1 = 2PR/(P+R)
    average_precision                      slides 23-24         P at the rank of every relevant document,
                                                                 0 for relevant documents that were not returned
    interpolated_precision (11 points)     slides 16-22         P_interp(r) = max P(r') over r' >= r
    mean                                   MAP, P11             average over the queries
"""

LEVELS = tuple(i / 10 for i in range(11))


def precision_at(flags, k):
    top = flags[:k]
    return sum(top) / k if k else 0.0


def recall_at(flags, k, r):
    return sum(flags[:k]) / r if r else 0.0


def f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def set_measures(flags, r):
    """Precision, recall and F1 of the whole returned set (the lecture's I, R and RI)."""
    returned = len(flags)
    hits = sum(flags)
    precision = hits / returned if returned else 0.0
    recall = hits / r if r else 0.0
    return precision, recall, f1(precision, recall)


def average_precision(flags, r, cutoff=None, denominator=None):
    """Mean of P@rank over the relevant documents (the lecture's AP, slide 23).
    Relevant documents that were not returned count as 0, so the sum is divided by r.
    cutoff limits the list (AP@k); denominator replaces r, e.g. min(r, k) for a short list
    (slide 21: with k results the recall cannot reach 100 % if r > k)."""
    total, found = 0.0, 0
    for rank, flag in enumerate(flags[:cutoff], 1):
        if flag:
            found += 1
            total += found / rank
    divisor = denominator if denominator is not None else r
    return total / divisor if divisor else 0.0


def interpolated_precision(flags, r):
    """Interpolated precision at the 11 recall levels 0.0, 0.1 ... 1.0 (slides 16 and 21):
    the highest precision at any recall >= the level, 0 when the level is not reached."""
    points, found = [], 0
    for rank, flag in enumerate(flags, 1):
        if flag:
            found += 1
            points.append((found / r, found / rank))
    values = []
    for level in LEVELS:
        values.append(max((p for rec, p in points if rec >= level - 1e-12), default=0.0))
    return values


def eleven_point_average(flags, r):
    values = interpolated_precision(flags, r)
    return sum(values) / len(values)


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0
