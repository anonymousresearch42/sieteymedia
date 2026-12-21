
# ------------------------------------------------------------
# EXPLICIT NASH EQUILIBRIUM SEARCH
# ------------------------------------------------------------
def find_nash_equilibria():
    """Identifies fixed points T_opp == T_player_opt (pure symmetric equilibria)."""
    nash_points = []
    payoff_matrix = pd.DataFrame(index=SCORES, columns=SCORES)

    for T1 in SCORES:
        for T2 in SCORES:
            opp_dist = initial_rival_distribution(T2)
            t1_dist = initial_rival_distribution(T1)

            p_win = 0.0
            for s1, p1 in t1_dist.items():
                for s2, p2 in opp_dist.items():
                    if s1 > s2:
                        p_win += p1 * p2
                    elif s1 == s2 and s1 > 0:
                        p_win += 0.5 * p1 * p2  # Tie
            payoff_matrix.loc[T1, T2] = p_win

    # Check pure equilibria where BR(T) == T
    for T in SCORES:
        br, _, _ = solve_best_response(T)
        if br == T:
            nash_points.append(T)

    return nash_points, payoff_matrix

nash_eq, matrix = find_nash_equilibria()

print("\n" + "=" * 60)
print("NASH EQUILIBRIUM ANALYSIS")
print("=" * 60)
print(f"Symmetric Nash Equilibrium threshold found: T* = {nash_eq}")
for eq in nash_eq:
    print(f"If both players use T* = {eq}, win probability is {matrix.loc[eq, eq]:.4f} (50/50 split)")
