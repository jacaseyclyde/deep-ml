import math


def dcg_at_k(rels, k):
    # TODO: sum of rels[i] / log2(i + 2) over the first k entries
    return sum([rels[i] / math.log2(i + 2) for i in range(min(k, len(rels)))])


def ndcg_at_k(rels, k):
    # TODO: dcg / ideal dcg (rels sorted descending), 0.0 if ideal is 0, rounded to 4 decimals
    dcg = dcg_at_k(rels, k)
    idcg = dcg_at_k(sorted(rels, reverse=True), k)
    if idcg == 0:
        return 0.0
    else:
        return round(dcg / idcg, 4)


def mrr(ranked_lists):
    # TODO: mean over queries of 1 / (rank of first relevant), 0 if none, rounded to 4 decimals
    rank_of_first_rel = []
    for ranked_list in ranked_lists:
        rank_of_first_rel.append(next(( 1 / (i + 1) for i, value in enumerate(ranked_list) if value > 0), 0))

    return round(sum(rank_of_first_rel) / len(rank_of_first_rel), 4)


def map_at_k(ranked_lists, k):
    # TODO: mean over queries of average precision at k (denominator min(k, R)), rounded to 4 decimals
    precisions = []
    for ranked_list in ranked_lists:
        sum_P_at_i = 0
        R = 0
        for i, rel in enumerate(ranked_list):
            if rel > 0:
                R += 1
                if i < k:
                    sum_P_at_i += R / (i + 1)

        if R == 0:
            precisions.append(0)
        else:
            precisions.append(sum_P_at_i / min(k, R))
    return round(sum(precisions) / len(precisions), 4)
        
