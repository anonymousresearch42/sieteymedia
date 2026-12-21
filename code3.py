# ============================================================
# SIETE Y MEDIA
# PURE-THRESHOLD NASH EQUILIBRIUM ANALYSIS
# ============================================================

import functools
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# PARAMETERS
# ------------------------------------------------------------

CARD_VALUES = [0.5, 1, 2, 3, 4, 5, 6, 7]

P = {
    0.5: 0.30,
    1.0: 0.10,
    2.0: 0.10,
    3.0: 0.10,
    4.0: 0.10,
    5.0: 0.10,
    6.0: 0.10,
    7.0: 0.10
}

MAX_SCORE = 7.5

SCORES = [i * 0.5 for i in range(16)]
IDX = {s: i for i, s in enumerate(SCORES)}

# ------------------------------------------------------------
# FINAL DISTRIBUTION UNDER THRESHOLD T
# ------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def final_distribution(score, threshold):
    """
    Final-score distribution starting from 'score'
    using threshold policy:
        hit if score < threshold
        stand otherwise

    Busts are recorded as score 0.
    """

    dist = np.zeros(len(SCORES))

    if score >= threshold or score >= MAX_SCORE:
        dist[IDX[score]] = 1.0
        return tuple(dist)

    for card, prob in P.items():

        nxt = score + card

        if nxt <= MAX_SCORE:

            sub = final_distribution(nxt, threshold)

            for i, value in enumerate(sub):
                dist[i] += prob * value

        else:
            # bust
            dist[IDX[0.0]] += prob

    return tuple(dist)

# ------------------------------------------------------------
# STARTING DISTRIBUTION
# ------------------------------------------------------------

def starting_distribution(threshold):

    dist = np.zeros(len(SCORES))

    for card, prob in P.items():

        sub = final_distribution(card, threshold)

        for i, value in enumerate(sub):
            dist[i] += prob * value

    return dist

# ------------------------------------------------------------
# WIN PROBABILITY
# ------------------------------------------------------------

def win_probability(T1, T2):
    """
    Probability Player 1 wins when using
    threshold T1 against threshold T2.

    Ties receive half credit.
    """

    d1 = starting_distribution(T1)
    d2 = starting_distribution(T2)

    pwin = 0.0

    for s1, p1 in zip(SCORES, d1):

        for s2, p2 in zip(SCORES, d2):

            if s1 > s2:
                pwin += p1 * p2

            elif s1 == s2:
                pwin += 0.5 * p1 * p2

    return pwin

# ------------------------------------------------------------
# PAYOFF MATRIX
# ------------------------------------------------------------

thresholds = SCORES.copy()

payoff_matrix = pd.DataFrame(
    index=thresholds,
    columns=thresholds,
    dtype=float
)

for T1 in thresholds:

    for T2 in thresholds:

        payoff_matrix.loc[T1, T2] = win_probability(T1, T2)

# ------------------------------------------------------------
# BEST RESPONSES
# ------------------------------------------------------------

best_responses = {}

for Topp in thresholds:

    column = payoff_matrix[Topp]

    best_value = column.max()

    BR = []

    for T in thresholds:

        if abs(column[T] - best_value) < 1e-12:
            BR.append(T)

    best_responses[Topp] = BR

# ------------------------------------------------------------
# PURE SYMMETRIC NASH EQUILIBRIA
# ------------------------------------------------------------

nash_equilibria = []

for T in thresholds:

    # Fixed line: check if T is a best response to itself
    if T in best_responses[T]:
        nash_equilibria.append(T)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

print("=" * 60)
print("BEST RESPONSES")
print("=" * 60)

for T in thresholds:

    print(
        f"Opponent Threshold = {T:3.1f} "
        f"-> Best Responses = {best_responses[T]}"
    )

print()
print("=" * 60)
print("PURE SYMMETRIC NASH EQUILIBRIA")
print("=" * 60)

print(nash_equilibria)

for T in nash_equilibria:

    print()
    print(f"T* = {T}")
    print(
        f"P(win | T*, T*) = "
        f"{payoff_matrix.loc[T,T]:.6f}"
    )

print()
print("=" * 60)
print("PAYOFF MATRIX")
print("=" * 60)

print(payoff_matrix.round(6))

# ------------------------------------------------------------
# VERIFICATION OF T*=5
# ------------------------------------------------------------

Tstar = 5.0

print()
print("=" * 60)
print("CHECKING T*=5")
print("=" * 60)

print("Best responses to 5.0:")
print(best_responses[Tstar])

print()
print("Payoff at (5,5):")
print(payoff_matrix.loc[5.0, 5.0])

profitable = False

for alt in thresholds:

    diff = payoff_matrix.loc[alt, 5.0] - payoff_matrix.loc[5.0, 5.0]

    if diff > 1e-12:

        profitable = True

        print(
            f"Profitable deviation found: "
            f"{alt}  gain={diff:.12f}"
        )

if not profitable:
    print("No profitable deviation from T*=5.0 found.")
