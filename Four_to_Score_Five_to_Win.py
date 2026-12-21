# -*- coding: utf-8 -*-
"""
Four to Score, Five to Win: Optimal Play in Siete y Media

A self-contained, single-cell analysis.

Model assumptions
-----------------
* Card values are 0.5, 1, 2, ..., 7.
* The infinite-deck model draws independently with probabilities
  P(0.5) = 0.30 and P(k) = 0.10 for k = 1, ..., 7.
* A score above 7.5 is a bust. For the expected-score objective, a bust
  has payoff 0.
* In the head-to-head model, a bust is represented by score 0; a non-bust
  beats a bust, and two busts split the tie (payoff 0.5 each). All other
  equal final scores also split the tie.
* The finite-deck model uses 12 half-point cards and four cards of each
  value 1, ..., 7 (40 cards total), drawn without replacement. This is a
  one-player expected-score model; it does not model two players drawing
  sequentially from the same shared deck.

The head-to-head tie convention is made explicit because the original
notebook treated a double bust inconsistently in two different routines.
If the rules of the manuscript award a double bust differently, change the
explicit tie convention in the head-to-head payoff and bust-transition code.
"""

from collections import defaultdict, deque
from functools import lru_cache

# ---------------------------------------------------------------------
# PARAMETERS AND VALIDATION
# ---------------------------------------------------------------------

CARD_VALUES = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
# Scores are stored in half-point units to avoid floating-point cache keys.
CARD_UNITS = (1, 2, 4, 6, 8, 10, 12, 14)
CARD_PROBS = (0.30, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10)
MAX_UNITS = 15                    # 7.5 points
SCORE_UNITS = tuple(range(16))    # 0, 0.5, ..., 7.5
THRESHOLD_UNITS = SCORE_UNITS
TOL = 1e-12

assert abs(sum(CARD_PROBS) - 1.0) < TOL
assert all(2 * value == units for value, units in zip(CARD_VALUES, CARD_UNITS))


def points(units):
    """Convert integer half-point units to score points."""
    return units / 2.0


def fmt_score(units):
    return f"{points(units):.1f}"


# ---------------------------------------------------------------------
# PART I. INFINITE DECK: MAXIMIZE EXPECTED FINAL SCORE
# ---------------------------------------------------------------------
# Bellman equation:
# V(x) = max{x, sum_c p(c) V(x+c) 1[x+c <= 7.5]}.
# Bust outcomes contribute zero to expected score.

@lru_cache(maxsize=None)
def expected_score_value(score_units):
    if score_units >= MAX_UNITS:
        return points(score_units)

    stand_value = points(score_units)
    draw_value = 0.0
    for card_units, probability in zip(CARD_UNITS, CARD_PROBS):
        if score_units + card_units <= MAX_UNITS:
            draw_value += probability * expected_score_value(score_units + card_units)
        # If the draw busts, its expected-score contribution is zero.
    return max(stand_value, draw_value)


def expected_score_action(score_units):
    if score_units >= MAX_UNITS:
        return "stand"
    stand_value = points(score_units)
    draw_value = 0.0
    for card_units, probability in zip(CARD_UNITS, CARD_PROBS):
        if score_units + card_units <= MAX_UNITS:
            draw_value += probability * expected_score_value(score_units + card_units)
    return "hit" if draw_value > stand_value + TOL else "stand"


expected_score_policy = {
    x: expected_score_action(x) for x in SCORE_UNITS
}
expected_score_start = expected_score_value(0)
expected_score_threshold_units = next(
    x for x in SCORE_UNITS if expected_score_policy[x] == "stand"
)

print("=" * 76)
print("FOUR TO SCORE, FIVE TO WIN: OPTIMAL PLAY IN SIETE Y MEDIA")
print("=" * 76)
print("\nPART I — INFINITE DECK: MAXIMIZE EXPECTED SCORE")
print("Score   V(score)     Optimal action")
for x in SCORE_UNITS:
    print(f"{fmt_score(x):>5}   {expected_score_value(x):>9.6f}     {expected_score_policy[x]}")
print(f"\nExpected score from the start, V(0): {expected_score_start:.8f}")
print(
    "Optimal threshold: "
    f"{points(expected_score_threshold_units):.1f} "
    "(hit below it; stand at or above it)."
)


# ---------------------------------------------------------------------
# PART II. INFINITE DECK: HEAD-TO-HEAD COMPETITION
# ---------------------------------------------------------------------
# A threshold T means hit while current score < T and stand otherwise.
# Final outcomes are indexed 0..15 in half-point units; index 0 is bust.
# A non-bust beats a bust. Two busts tie and each receive 0.5.

@lru_cache(maxsize=None)
def final_distribution_from_score(score_units, threshold_units):
    distribution = [0.0] * (MAX_UNITS + 1)

    if score_units >= threshold_units or score_units >= MAX_UNITS:
        distribution[score_units] = 1.0
        return tuple(distribution)

    for card_units, probability in zip(CARD_UNITS, CARD_PROBS):
        next_score = score_units + card_units
        if next_score <= MAX_UNITS:
            continuation = final_distribution_from_score(next_score, threshold_units)
            for i, p in enumerate(continuation):
                distribution[i] += probability * p
        else:
            distribution[0] += probability  # bust

    return tuple(distribution)


def initial_final_distribution(threshold_units):
    """Final-score distribution after a random opening card and optimal play."""
    distribution = [0.0] * (MAX_UNITS + 1)
    for card_units, probability in zip(CARD_UNITS, CARD_PROBS):
        continuation = final_distribution_from_score(card_units, threshold_units)
        for i, p in enumerate(continuation):
            distribution[i] += probability * p
    return tuple(distribution)


def head_to_head_payoff(distribution_1, distribution_2):
    """Expected win payoff: win=1, loss=0, tie=0.5 (including double bust)."""
    payoff = 0.0
    for score_1, probability_1 in enumerate(distribution_1):
        for score_2, probability_2 in enumerate(distribution_2):
            if score_1 > score_2:
                payoff += probability_1 * probability_2
            elif score_1 == score_2:
                payoff += 0.5 * probability_1 * probability_2
    return payoff


thresholds = list(THRESHOLD_UNITS)
final_distributions = {
    threshold: initial_final_distribution(threshold) for threshold in thresholds
}

# Rows are the player's threshold; columns are the opponent's threshold.
payoff_matrix = [
    [head_to_head_payoff(final_distributions[t1], final_distributions[t2])
     for t2 in thresholds]
    for t1 in thresholds
]

pure_threshold_best_responses = {}
for opponent_threshold in thresholds:
    column_values = [payoff_matrix[player][opponent_threshold] for player in thresholds]
    best_value = max(column_values)
    pure_threshold_best_responses[opponent_threshold] = [
        player for player, value in enumerate(column_values)
        if abs(value - best_value) <= TOL
    ]

pure_threshold_nash = [
    threshold for threshold in thresholds
    if threshold in pure_threshold_best_responses[threshold]
]

print("\nPART II — HEAD-TO-HEAD PLAY: PURE-THRESHOLD STRATEGIES")
print("Opponent T   Best pure-threshold response(s)   P(win) at best response")
for opponent_threshold in thresholds:
    responses = pure_threshold_best_responses[opponent_threshold]
    best_value = max(payoff_matrix[player][opponent_threshold] for player in thresholds)
    response_text = ", ".join(fmt_score(r) for r in responses)
    print(
        f"{fmt_score(opponent_threshold):>9}   "
        f"{response_text:<33}   {best_value:.8f}"
    )

print("\nPure-threshold symmetric Nash equilibrium/equilibria:",
      [points(t) for t in pure_threshold_nash])

# Dynamic-programming best response. This allows any score-dependent stopping
# policy, not just threshold policies. The probability of busting on a draw is
# multiplied by the double-bust tie payoff (0.5 * P(opponent busts)). This fixes
# the inconsistency in the original notebook's competitive Bellman recursion.

def optimal_state_dependent_response(opponent_threshold_units):
    opponent_distribution = final_distributions[opponent_threshold_units]
    double_bust_payoff = 0.5 * opponent_distribution[0]

    def stand_reward(score_units):
        reward = 0.0
        for opponent_score, probability in enumerate(opponent_distribution):
            if score_units > opponent_score:
                reward += probability
            elif score_units == opponent_score:
                reward += 0.5 * probability
        return reward

    value = {MAX_UNITS: stand_reward(MAX_UNITS)}
    action = {MAX_UNITS: "stand"}

    for score_units in range(MAX_UNITS - 1, -1, -1):
        draw_value = 0.0
        for card_units, probability in zip(CARD_UNITS, CARD_PROBS):
            next_score = score_units + card_units
            if next_score <= MAX_UNITS:
                draw_value += probability * value[next_score]
            else:
                draw_value += probability * double_bust_payoff

        stand_value = stand_reward(score_units)
        if draw_value > stand_value + TOL:
            value[score_units] = draw_value
            action[score_units] = "hit"
        else:
            value[score_units] = stand_value
            action[score_units] = "stand"

    # The first card is random and cannot itself bust.
    start_win_probability = sum(
        probability * value[card_units]
        for card_units, probability in zip(CARD_UNITS, CARD_PROBS)
    )
    actions_after_opening_card = tuple(action[x] for x in range(1, MAX_UNITS + 1))

    # A policy is a threshold policy only if it hits on an initial segment of
    # attainable scores and then stands on every subsequent score.
    first_stand_position = next(
        (i for i, a in enumerate(actions_after_opening_card) if a == "stand"),
        len(actions_after_opening_card)
    )
    is_threshold_policy = (
        actions_after_opening_card
        == ("hit",) * first_stand_position
        + ("stand",) * (len(actions_after_opening_card) - first_stand_position)
    )
    response_threshold = (
        first_stand_position + 1
        if is_threshold_policy else None
    )

    return {
        "value": start_win_probability,
        "action": action,
        "actions": actions_after_opening_card,
        "is_threshold": is_threshold_policy,
        "threshold_units": response_threshold,
    }


state_dependent_responses = {
    opponent_threshold: optimal_state_dependent_response(opponent_threshold)
    for opponent_threshold in thresholds
}

print("\nPART IIb — BEST RESPONSE ALLOWING STATE-DEPENDENT POLICIES")
print("Opponent T   Optimal response policy                 P(win)")
for opponent_threshold in thresholds:
    response = state_dependent_responses[opponent_threshold]
    if response["is_threshold"]:
        policy_label = f"threshold {points(response['threshold_units']):.1f}"
    else:
        hit_scores = [
            fmt_score(i + 1) for i, a in enumerate(response["actions"]) if a == "hit"
        ]
        policy_label = "non-threshold; hit at " + ", ".join(hit_scores)
    print(
        f"{fmt_score(opponent_threshold):>9}   "
        f"{policy_label:<38}   {response['value']:.8f}"
    )

# Verify the title's central competitive result against the unrestricted
# score-dependent response class.
response_to_4 = state_dependent_responses[8]
response_to_5 = state_dependent_responses[10]
full_policy_nash = []
for threshold in thresholds:
    response = state_dependent_responses[threshold]
    threshold_policy = tuple(
        "hit" if score < threshold else "stand"
        for score in range(1, MAX_UNITS + 1)
    )
    if response["actions"] == threshold_policy:
        full_policy_nash.append(threshold)

print("\nAgainst opponent threshold 4.0:")
print(
    f"  Optimal response = {points(response_to_4['threshold_units']):.1f}; "
    f"P(win) = {response_to_4['value']:.8f}"
)
print("Against opponent threshold 5.0:")
print(
    f"  Optimal response = {points(response_to_5['threshold_units']):.1f}; "
    f"P(win) = {response_to_5['value']:.8f}"
)
print("Symmetric equilibria verified against state-dependent deviations:",
      [points(t) for t in full_policy_nash])

# Optional: set this to True to print the complete 16 x 16 payoff matrix.
PRINT_FULL_PAYOFF_MATRIX = False
if PRINT_FULL_PAYOFF_MATRIX:
    header = "T1\\T2  " + " ".join(f"{points(t):>7.1f}" for t in thresholds)
    print("\nFULL PURE-THRESHOLD PAYOFF MATRIX (rows = T1, columns = T2)")
    print(header)
    for i, row in enumerate(payoff_matrix):
        print(f"{points(thresholds[i]):>5.1f}  " + " ".join(f"{v:7.4f}" for v in row))


# ---------------------------------------------------------------------
# PART III. FINITE 40-CARD DECK: EXACT DYNAMIC PROGRAMMING
# ---------------------------------------------------------------------
# There are 12 cards worth 0.5 and four cards of each value 1,...,7.
# The state is (current score, remaining card counts), so decisions use the
# actual composition remaining after the cards already drawn.

INITIAL_COUNTS = (12, 4, 4, 4, 4, 4, 4, 4)
assert sum(INITIAL_COUNTS) == 40


@lru_cache(maxsize=None)
def finite_expected_score_value(score_units, remaining_counts):
    if score_units >= MAX_UNITS or sum(remaining_counts) == 0:
        return points(score_units)

    cards_left = sum(remaining_counts)
    stand_value = points(score_units)
    draw_value = 0.0

    for card_index, count in enumerate(remaining_counts):
        if count == 0:
            continue
        next_score = score_units + CARD_UNITS[card_index]
        if next_score <= MAX_UNITS:
            next_counts = list(remaining_counts)
            next_counts[card_index] -= 1
            draw_value += (count / cards_left) * finite_expected_score_value(
                next_score, tuple(next_counts)
            )
        # A bust contributes zero to expected final score.

    return max(stand_value, draw_value)


def finite_state_action(score_units, remaining_counts):
    """Return the optimal action and its stand/draw values at an exact state."""
    if score_units >= MAX_UNITS or sum(remaining_counts) == 0:
        return "stand", points(score_units), None

    cards_left = sum(remaining_counts)
    stand_value = points(score_units)
    draw_value = 0.0

    for card_index, count in enumerate(remaining_counts):
        if count == 0:
            continue
        next_score = score_units + CARD_UNITS[card_index]
        if next_score <= MAX_UNITS:
            next_counts = list(remaining_counts)
            next_counts[card_index] -= 1
            draw_value += (count / cards_left) * finite_expected_score_value(
                next_score, tuple(next_counts)
            )

    action = "hit" if draw_value > stand_value + TOL else "stand"
    return action, stand_value, draw_value


def finite_reachable_policy_summary(initial_counts):
    """Check decisions over every non-bust state reachable from this deck."""
    initial_counts = tuple(initial_counts)
    queue = deque([(0, initial_counts)])
    seen = {(0, initial_counts)}
    actions_by_score = defaultdict(set)

    while queue:
        score_units, remaining_counts = queue.popleft()

        if 0 < score_units < MAX_UNITS:
            action, _, _ = finite_state_action(score_units, remaining_counts)
            actions_by_score[score_units].add(action)

        # Explore every possible safe draw, regardless of earlier optimal
        # stopping choices, so that all reachable decision states are checked.
        for card_index, count in enumerate(remaining_counts):
            if count == 0:
                continue
            next_score = score_units + CARD_UNITS[card_index]
            if next_score <= MAX_UNITS:
                next_counts = list(remaining_counts)
                next_counts[card_index] -= 1
                next_state = (next_score, tuple(next_counts))
                if next_state not in seen:
                    seen.add(next_state)
                    queue.append(next_state)

    ordered_scores = sorted(actions_by_score)
    mixed_scores = [
        score for score in ordered_scores if len(actions_by_score[score]) > 1
    ]
    uniform_actions = [
        next(iter(actions_by_score[score]))
        for score in ordered_scores
        if len(actions_by_score[score]) == 1
    ]
    is_threshold = (
        not mixed_scores
        and uniform_actions
        == ["hit"] * uniform_actions.count("hit")
        + ["stand"] * uniform_actions.count("stand")
    )
    threshold_units = None
    if is_threshold:
        stand_scores = [
            score for score in ordered_scores
            if actions_by_score[score] == {"stand"}
        ]
        threshold_units = stand_scores[0] if stand_scores else MAX_UNITS

    return {
        "actions_by_score": dict(actions_by_score),
        "mixed_scores": mixed_scores,
        "is_threshold": is_threshold,
        "threshold_units": threshold_units,
        "reachable_states": len(seen),
    }


finite_start_value = finite_expected_score_value(0, INITIAL_COUNTS)
finite_policy = finite_reachable_policy_summary(INITIAL_COUNTS)

print("\nPART III — FINITE DECK: 40 CARDS, WITHOUT REPLACEMENT")
print(f"Optimal expected score from the start: {finite_start_value:.8f}")
print(f"Memoized dynamic-programming states: {finite_expected_score_value.cache_info().currsize}")
print(f"Reachable non-bust states checked: {finite_policy['reachable_states']}")
if finite_policy["is_threshold"]:
    print(
        "Optimal policy over all reachable states is a threshold: "
        f"hit below {points(finite_policy['threshold_units']):.1f}, "
        f"stand at or above it."
    )
else:
    print("The finite-deck policy is composition-dependent; no single threshold applies.")


# ---------------------------------------------------------------------
# PART IIIb. FINITE-DECK COMPOSITION EXPERIMENTS
# ---------------------------------------------------------------------

def analyze_deck(label, counts):
    counts = tuple(counts)
    value = finite_expected_score_value(0, counts)
    policy = finite_reachable_policy_summary(counts)
    if policy["is_threshold"]:
        policy_text = f"threshold {points(policy['threshold_units']):.1f}"
    else:
        mixed = ", ".join(fmt_score(s) for s in policy["mixed_scores"])
        policy_text = f"composition-dependent (mixed action at {mixed})"
    return {
        "label": label,
        "cards": sum(counts),
        "expected_score": value,
        "policy": policy_text,
        "reachable_states": policy["reachable_states"],
    }


no_sixes_or_sevens = list(INITIAL_COUNTS)
no_sixes_or_sevens[6] = 0
no_sixes_or_sevens[7] = 0

no_half_one_two = list(INITIAL_COUNTS)
no_half_one_two[0] = 0
no_half_one_two[1] = 0
no_half_one_two[2] = 0

deck_experiments = [
    analyze_deck("Full deck", INITIAL_COUNTS),
    analyze_deck("No 6 or 7", no_sixes_or_sevens),
    analyze_deck("No 0.5, 1, or 2", no_half_one_two),
]

print("\nFINITE-DECK COMPOSITION EXPERIMENTS")
print("Deck                     Cards   Optimal E[score]   Policy")
for result in deck_experiments:
    print(
        f"{result['label']:<24} "
        f"{result['cards']:>5}   "
        f"{result['expected_score']:>16.8f}   "
        f"{result['policy']}"
    )


# ---------------------------------------------------------------------
# FINAL CHECKS AND SUMMARY
# ---------------------------------------------------------------------

assert abs(expected_score_start - 4.75112192) < 1e-8
assert expected_score_threshold_units == 8       # 4.0 points
assert pure_threshold_best_responses[8] == [10]   # vs T_opponent = 4.0, best T=5.0
assert pure_threshold_nash == [10]               # T*=5.0 on the threshold grid
assert abs(response_to_4["value"] - 0.5219323499050704) < 1e-10
assert response_to_4["is_threshold"] and response_to_4["threshold_units"] == 10
assert response_to_5["is_threshold"] and response_to_5["threshold_units"] == 10
assert full_policy_nash == [10]
assert abs(finite_start_value - 4.74075120948186) < 1e-10
assert finite_policy["is_threshold"] and finite_policy["threshold_units"] == 8

print("\nFINAL SUMMARY")
print(f"Infinite-deck expected-score optimum: {expected_score_start:.8f} (threshold 4.0)")
print(f"Best response to opponent threshold 4.0: 5.0 (P(win)={response_to_4['value']:.8f})")
print(f"Symmetric Nash threshold: 5.0 (P(win)=0.50000000)")
print(f"Finite-deck expected-score optimum: {finite_start_value:.8f} (threshold 4.0)")
print("All numerical and policy consistency checks passed.")
