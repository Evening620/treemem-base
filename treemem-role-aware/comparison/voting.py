"""Two-stage plurality. Only path IDs and submitted answers are observed."""

from collections import Counter, defaultdict


def plurality(counts):
    if not counts:
        return "", False
    best = max(counts.values())
    tied = [key for key, count in counts.items() if count == best]
    return tied[0], len(tied) > 1


def root_vote(leaves):
    # Within each root keep leaf traversal order for ties, as in Brief.
    # Across roots break ties in original root draw order, never by subtree size.
    groups = defaultdict(Counter)
    flat = Counter()
    for leaf in leaves:
        branch = groups[leaf["path"][0]]
        answer = leaf["answer"]
        if answer:
            branch[answer] += 1
            flat[answer] += 1
    roots = []
    votes = Counter()
    for index, counts in sorted(groups.items()):
        answer, tie = plurality(counts)
        roots.append(dict(root=index, counts=dict(counts), answer=answer, tie=tie))
        if answer:
            votes[answer] += 1
    result, tie = plurality(votes)
    return dict(
        roots=roots,
        counts=dict(votes),
        tie=tie,
        prediction=result,
        flat_prediction=plurality(flat)[0],
    )
