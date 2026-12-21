from collections import Counter

def cohens_kappa(rater1: list, rater2: list) -> float:
    """
    Returns Cohen's kappa as a float.
    """
    if not len(rater1) == len(rater2):
        raise KeyError("There is a mismatch of keys between the two sets")

    n = len(rater1)

    # P_e: Expected probability, the matching labels
    matching: int = 0
    for rating1, rating2 in zip(rater1, rater2):
        if rating1 == rating2:
            matching += 1
    
    p_o = matching / n

    # p_o: Observed probability
    # We want to go through each the rates once each OR we can do a vectorised one with numpy, i think we should do numpy
    labels1: Counter = Counter(rater1) # O(n)
    labels2: Counter = Counter(rater2) # O(n)

    p_e = 0.0
    for label in labels1: # Another O(n), 
        p_e += labels1[label]/n * labels2[label]/n
    if p_e == 1.0:
        return 1.0
    return (p_o - p_e) / (1.0 - p_e)
