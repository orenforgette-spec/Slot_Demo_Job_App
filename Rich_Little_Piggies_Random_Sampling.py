import numpy as np
"""

Prepared by Oren Forgette - October 2025

E-mail: OrenForgette@gmail.com

Purpose: This program simulates batches of randomly generated slot machine grids 
and bonus states, evaluating each to calculate the corresponding payout.
runtime about 5 min per 100 batches or (1_000_000 outcomes)
"""
# ----------------------------
# 🎰 Simulation Parameters
# ----------------------------
n = 10_000         # Number of spins per batch
batches = 1000       # Number of batches to simulate
pay = 0.0           # Total accumulated payout

# ----------------------------
# 🎲 Symbol & Probability Settings
# ----------------------------
# Wild symbol probability configurations (for red bonus)
p_wilds_list = [8, 15, 30, 45, 60, 75, 100, 8]

# ----------------------------
# 💰 Bonus & Jackpot States
# ----------------------------
bonus_state = np.zeros(9, dtype=int)  # Tracks active bonus positions
jackpot_pay = np.zeros(4)             # Jackpot payout accumulation

# ----------------------------
# 🧮 Payline Definitions
# Each sub-array defines a line across the 5 reels.
# Format: [row, col, row, col, row, col, row, col, row, col]
# ----------------------------
paylines =np.array( [
            [1,0,1,1,1,2,1,3,1,4],  [0,0,0,1,0,2,0,3,0,4],  [2,0,2,1,2,2,2,3,2,4],
            [0,0,1,1,2,2,1,3,0,4],  [2,0,1,1,0,2,1,3,2,4],  [1,0,0,1,0,2,0,3,1,4],
            [1,0,2,1,2,2,2,3,1,4],  [0,0,0,1,1,2,2,3,2,4],  [2,0,2,1,1,2,0,3,0,4],
            [1,0,0,1,1,2,0,3,1,4],  [1,0,2,1,1,2,2,3,1,4],  [0,0,1,1,1,2,1,3,2,4],
            [2,0,1,1,1,2,1,3,0,4],  [1,0,1,1,0,2,1,3,2,4],  [1,0,1,1,2,2,1,3,0,4],
            [0,0,1,1,0,2,1,3,0,4],  [2,0,1,2,2,2,1,3,2,4],  [0,0,0,1,2,2,0,3,0,4],
            [2,0,2,1,0,2,2,3,2,4],  [1,0,0,1,2,2,0,3,1,4],  [1,0,2,1,0,2,2,3,1,4],
            [0,0,2,1,0,2,2,3,0,4],  [2,0,0,1,2,2,0,3,2,4],  [0,0,2,1,2,2,2,3,0,4],
            [2,0,0,1,0,2,0,3,2,4]])

# ----------------------------
# 💵 Symbol Payout Matrix
# Columns correspond to matches (3, 4, or 5 symbols)
# Rows correspond to symbol types (10 total symbols)
# ----------------------------
symbol_pays = np.array([
    [0.20, 1.25, 2.00],  # Symbol 0
    [0.10, 0.25, 0.60],  # Symbol 1
    [0.10, 0.25, 0.60],  # Symbol 2
    [0.05, 0.20, 0.60],  # Symbol 3
    [0.05, 0.20, 0.60],  # Symbol 4
    [0.05, 0.20, 0.60],  # Symbol 5
    [0.15, 0.40, 1.00],  # Symbol 6
    [0.10, 0.25, 0.60],  # Symbol 7
    [0.15, 0.60, 1.25],  # Symbol 8
    [0.15, 0.40, 1.00],  # Symbol 9
    ])
class Probability:
    def __init__(self):
        # ----------------------------
        # 🎲 Symbol probabilities
        # ----------------------------
        self.p_symbol_list = np.array([18, 18, 18, 18, 18, 20, 20, 18, 18, 18, 0])
    def get_reels(self, num_wild):
        """
        Generate all possible reel column combinations and their probabilities.

        Each column consists of:
            - 3 visible symbol positions
            - 3 bonus indicators (for possible bonus symbols)

        Mystery symbols (ID=11) can replace 1–3 visible symbols.
        All mysteries on the same reel reveal the same symbol type.
        """
        
        self.p_symbol_list[10] = num_wild  # set wild count dynamically
        reel_length = np.sum(self.p_symbol_list)
        # Result containers
        reels_list = []
        p_list = []

        # ----------------------------
        # 🌀 Mystery symbol probabilities
        # ----------------------------
        # Probability of reels with 0–3 mystery symbols
        p_mystery_cases = {
            0: 142 / 192,  # no mystery
            1: 4 / 192,    # 1 mystery
            2: 4 / 192,    # 2 mysteries
            3: 42 / 192,   # all 3 mystery
        }

        # Probability that a symbol position reveals a bonus additionally
        p_bonus_on  = 1 / 23
        p_bonus_off = 22 / 23

        # ----------------------------
        # 🧮 Case 3: all three symbols are mysteries
        # ----------------------------
        col = np.full(6, 0)
        col[:3] = 11  # 11 = placeholder for mystery symbol
        p_mystery = p_mystery_cases[3]

        for bonus_0 in (0, 1):
            pb_0 = p_bonus_on if bonus_0 else p_bonus_off
            col[3] = bonus_0
            for bonus_1 in (0, 1):
                pb_1 = p_bonus_on if bonus_1 else p_bonus_off
                col[4] = bonus_1
                for bonus_2 in (0, 1):
                    pb_2 = p_bonus_on if bonus_2 else p_bonus_off
                    col[5] = bonus_2
                    reels_list.append(col.copy())
                    p_list.append(p_mystery * pb_0 * pb_1 * pb_2)

        # ----------------------------
        # 🧩 Cases 0–2: generate symbol/mystery combinations
        # ----------------------------
        for num_mystery in range(3):  # 0, 1, or 2 mystery symbols
            p_mystery = p_mystery_cases[num_mystery]

            for s0 in range(11):
                p0 = self.p_symbol_list[s0] / reel_length
                for s1 in range(11):
                    p1 = self.p_symbol_list[s1] / reel_length
                    for s2 in range(11):
                        p2 = self.p_symbol_list[s2] / reel_length
                        base_col = np.array([s0, s1, s2, 0, 0, 0])

                        # --- Case 0: no mystery ---
                        if num_mystery == 0:
                            reels_list.append(base_col.copy())
                            p_list.append(p_mystery * p0 * p1 * p2)

                        # --- Case 1: one mystery ---
                        if num_mystery == 1:
                            # equally likely to appear in any of the 3 positions
                            for pos in range(3):
                                col = base_col.copy()
                                col[pos] = 11
                                for bonus_0 in (0, 1):
                                    pb_0 = p_bonus_on if bonus_0 else p_bonus_off
                                    col[3] = bonus_0
                                    reels_list.append(col.copy())
                                    p_list.append((p_mystery / 3) * p0 * p1 * p2 * pb_0)

                        # --- Case 2: two mysteries ---
                        if num_mystery == 2:
                            # equally likely which 1 of 3 is NOT mystery
                            for pos in range(3):
                                col = np.full(6, 0)
                                col[:3] = 11
                                col[pos] = base_col[pos]  # one visible symbol remains
                                for bonus_0 in (0, 1):
                                    pb_0 = p_bonus_on if bonus_0 else p_bonus_off
                                    col[3] = bonus_0
                                    for bonus_1 in (0, 1):
                                        pb_1 = p_bonus_on if bonus_1 else p_bonus_off
                                        col[4] = bonus_1
                                        reels_list.append(col.copy())
                                        p_list.append((p_mystery / 3) * p0 * p1 * p2 * pb_0 * pb_1)

        # Convert results to arrays
        return np.array(reels_list), np.array(p_list)
    def get_mystery_symbol(self, num_wild):
        """
        Generate the list of possible symbols that a mystery symbol can reveal,
        along with their probabilities.  A mystery can reveal any symbol or bonus besides another mystery.

        Parameters
        ----------
        num_wild : int
            The number of wild symbols (index 10), which affects the
            relative probabilities of all other symbols.

        Returns
        -------
        tuple of np.ndarray
            (symbol_list, probability_list)
            - symbol_list: array of symbol IDs (0–10)
            - probability_list: corresponding probabilities for each symbol
        """

        # Adjust wild count dynamically
        self.p_symbol_list[10] = num_wild

        # Normalize weights to probabilities
        total_weight = np.sum(self.p_symbol_list)
        p_list = self.p_symbol_list / total_weight

        # Symbol IDs: 0 through 10
        symbol_list = np.arange(11)

        return symbol_list, p_list
    
    def bonus_up(self, bonus_state_list, pb_list):
        """
        Generate all possible bonus state updates and their probabilities.

        The bonus system has three possible bonus types.
        This function enumerates all ways a bonus can transform:
          - Trigger a bonus (1/26 chance)
          - Increase in size (8/26 chance)
          - Remain unchanged (17/26 chance)
        and appends the resulting states and probabilities.

        Parameters
        ----------
        bonus_state_list : list
            List to append new bonus states (each is a 9-element np.array).
        pb_list : list
            List to append corresponding probabilities.

        Returns
        -------
        tuple
            (bonus_state_list, pb_list)
        """

        base_state = np.zeros(9, dtype=int)

        # 1️⃣ Case 1: New bonus triggered
        trigger_prob = 1 / 26
        for bonus_index in range(3):  # three possible bonuses
            state = base_state.copy()
            state[bonus_index] = 1
            pb_list.append(trigger_prob * (1 / 3))
            bonus_state_list.append(state)

        # 2️⃣ Case 2: Bonus increases in size
        increase_prob = 8 / 26
        for bonus_index in range(3):
            if bonus_index in (0, 1):  # first two bonuses increase by a fixed increment (red and blue)
                state = base_state.copy()
                state[3 + bonus_index] = 1  # positions 3 or 4
                pb_list.append(increase_prob * (1 / 3))
                bonus_state_list.append(state)
            else:
                # third bonus (yellow) increases variably (27 possible increments)
                for increment in range(27):
                    variable_prob = 1 / 27
                    for jackpot_type in range(4):  # mini, minor, maxi, major
                        state = base_state.copy()
                        pb3 = [6/22, 6/22, 5/22, 5/22][jackpot_type]
                        state[5 + jackpot_type] = increment + 1
                        pb_list.append(increase_prob * (1 / 3) * variable_prob * pb3)
                        bonus_state_list.append(state)

        # 3️⃣ Case 3: Bonus remains unchanged
        static_prob = 17 / 26
        for _ in range(3):  # for each bonus position
            state = base_state.copy()
            pb_list.append(static_prob / 3)
            bonus_state_list.append(state)

        return bonus_state_list, pb_list

    def get_bonus(self, num_bonus):
        """
        Generate all possible bonus state changes and their probabilities.

        Depending on how many bonuses are currently active (1, 2, or 3),
        this enumerates all possible outcomes for the next state:
          - How many bonuses trigger
          - Whether bonuses act independently or together
          - How each sub-bonus and jackpot may evolve

        Parameters
        ----------
        num_bonus : int
            The number of currently active bonuses (1, 2, or 3).

        Returns
        -------
        tuple of np.ndarray
            (bonus_state_list, pb_list)
            - bonus_state_list: all possible 9-element bonus state vectors
            - pb_list: corresponding probabilities
        """

        temp_bonus_state_list, temp_pb_list = self.bonus_up([], [])

        bonus_state_list = []
        pb_list = []

        # Define index groups that correspond to different bonus areas
        bonus_0 = [0, 3, 113] #(blue)
        bonus_1 = [1, 4, 114] #(red)  #else is yellow
        

        # 1️⃣ Single active bonus
        if num_bonus == 1:
            # Same probabilities as base bonus progression
            bonus_state_list, pb_list = temp_bonus_state_list, temp_pb_list

        # 2️⃣ Two active bonuses
        elif num_bonus == 2:
            for independent_case in [True, False]:
                if independent_case:
                    # 5/6 chance bonuses behave independently
                    pb = 5 / 6
                    for idx1 in range(len(temp_bonus_state_list)):
                        for idx2 in range(len(temp_bonus_state_list)):
                            s1 = self.get_set(idx1, bonus_0, bonus_1)
                            s2 = self.get_set(idx2, bonus_0, bonus_1)

                            # Only combine if they belong to different sets (no repeats)
                            if len({s1, s2}) == 2 and idx2 > idx1:
                                state = temp_bonus_state_list[idx1] + temp_bonus_state_list[idx2]
                                p = pb * temp_pb_list[idx1] * temp_pb_list[idx2]
                                bonus_state_list.append(state.copy())
                                pb_list.append(3 * p)

                else:
                    # 1/6 chance both bonuses trigger together
                    pb = 1 / 6
                    for pos in range(3):
                        state = np.zeros(9, dtype=int)
                        state[:3] = 1
                        state[pos] = 0
                        bonus_state_list.append(state.copy())
                        pb_list.append(pb / 3)

        # 3️⃣ Three active bonuses
        elif num_bonus == 3:
            pb = 1 / 2

            for all_triggered in [True, False]:
                if all_triggered:
                    # 1/2 chance all bonuses trigger
                    state = np.zeros(9, dtype=int)
                    state[:3] = 1
                    bonus_state_list.append(state.copy())
                    pb_list.append(pb)

                else:
                    # Remaining 1/2 chance split between 1/12 (two triggered) and 5/12 (independent)
                    for two_triggered_case in [True, False]:
                        if two_triggered_case:
                            # 1/12 total → pb1=1/6 of pb=1/2
                            pb1 = 1 / 6
                            for idx in range(len(temp_bonus_state_list)):
                                state = temp_bonus_state_list[idx].copy()

                                if idx in bonus_0:
                                    state[1], state[2] = 1, 1
                                elif idx in bonus_1:
                                    state[0], state[2] = 1, 1
                                else:
                                    state[0], state[1] = 1, 1

                                bonus_state_list.append(state.copy())
                                pb_list.append(pb * pb1 * temp_pb_list[idx])

                        else:
                            # 5/12 total → pb1=5/6 of pb=1/2 (independent case)
                            pb1 = 5 / 6
                            for idx0 in range(len(temp_bonus_state_list)):
                                for idx1 in range(len(temp_bonus_state_list)):
                                    for idx2 in range(len(temp_bonus_state_list)):
                                        s1 = self.get_set(idx0, bonus_0, bonus_1)
                                        s2 = self.get_set(idx1, bonus_0, bonus_1)
                                        s3 = self.get_set(idx2, bonus_0, bonus_1)

                                        # Combine only if all three come from different sets
                                        if len({s1, s2, s3}) == 3 and idx2 > idx1 > idx0:
                                            state = (
                                                temp_bonus_state_list[idx0]
                                                + temp_bonus_state_list[idx1]
                                                + temp_bonus_state_list[idx2]
                                            )
                                            p = pb * pb1 * temp_pb_list[idx0] * temp_pb_list[idx1] * temp_pb_list[idx2]
                                            bonus_state_list.append(state.copy())
                                            pb_list.append(27 * p)

        return np.array(bonus_state_list), np.array(pb_list)

    
    def get_set(self, idx, bonus_0, bonus_1):
        """
        Determine which bonus group an index belongs to.

        Parameters
        ----------
        idx : int
            The index being checked.
        bonus_0 : list[int]
            Index list associated with the first bonus.
        bonus_1 : list[int]
            Index list associated with the second bonus.

        Returns
        -------
        int
            0 if the index belongs to bonus_0,
            1 if it belongs to bonus_1,
            2 otherwise (implicit third bonus).
        """
        if idx in bonus_0:
            return 0
        elif idx in bonus_1:
            return 1
        return 2
    
    def get_jackpots(self):
        """
        Define the jackpot tiers and their trigger probabilities.

        Returns
        -------
        tuple of np.ndarray
            (jackpot_list, probability_list)
            - jackpot_list: jackpot IDs (0–6)
            - probability_list: corresponding trigger probabilities
        """

        # Define jackpots as (id, probability) pairs
        jackpots = [
            (0, 137_484 / 200_000),  # none
            (1, 1 / 200_000),        # mega
            (2, 15 / 200_000),       # grand
            (3, 12_500 / 200_000),   # major
            (4, 15_000 / 200_000),   # maxi
            (5, 17_500 / 200_000),   # minor
            (6, 17_500 / 200_000),   # mini
        ]

        # Unzip into separate arrays
        jackpot_ids, probabilities = zip(*jackpots)

        return np.array(jackpot_ids), np.array(probabilities)
                            
def evaluate(table,mystery_symbol):  #evaluates each payline and return the sum of the pay from each line
    table = np.where(table == 11, mystery_symbol, table)
    linepays = [0 for _ in range(25)]   # Stores the payout for each of the 25 paylines.
    length = [0 for _ in range(25)]
    for symbol in range(10):
        wild_table = np.where(table == 10, symbol, table)
        idx = 0  # Payline index counter
        for line in paylines:
            if wild_table[line[0], line[1]] == symbol:
                if wild_table[line[0], line[1]] == wild_table[line[2], line[3]]:
                    if wild_table[line[2], line[3]] == wild_table[line[4], line[5]]:
                        if wild_table[line[4], line[5]] == wild_table[line[6], line[7]]:
                            if wild_table[line[6], line[7]] == wild_table[line[8], line[9]]:
                                # 🎯 5 of a kind
                                if length[idx] < 5:
                                    linepays[idx] = symbol_pays[symbol, 2]
                                    length[idx] = 5
                            elif length[idx] < 4:
                                # 🎯 4 of a kind
                                linepays[idx] = symbol_pays[symbol, 1]
                                length[idx] = 4
                        elif length[idx] < 3:
                            # 🎯 3 of a kind
                            linepays[idx] = symbol_pays[symbol, 0]
                            length[idx] = 3
            idx += 1
    return sum(linepays)


prob = Probability()

# --- Precompute all combinations and probabilities ---
bonus_state_list, pb_list = [[] for _ in range(3)], [[] for _ in range(3)]
bonus_state_index_list = [[] for _ in range(3)]

# Generate bonus probabilities for 1, 2, and 3 active bonuses
for i in range(3):
    bonus_state_list[i], pb_list[i] = prob.get_bonus(i + 1)

# Generate reel and mystery symbol probabilities for each wild level (red bonus) (8 wilds base game)
reel_list, p_reel_list = [[] for _ in range(len(p_wilds_list))], [[] for _ in range(len(p_wilds_list))]
reel_index_list = [[] for _ in range(len(p_wilds_list))]
mystery_list, p_mystery_list = [[] for _ in range(len(p_wilds_list))], [[] for _ in range(len(p_wilds_list))]
mystery_index_list = [[] for _ in range(len(p_wilds_list))]

for i, num_wild in enumerate(p_wilds_list):
    reel_list[i], p_reel_list[i] = prob.get_reels(num_wild)
    mystery_list[i], p_mystery_list[i] = prob.get_mystery_symbol(num_wild)

# Jackpots (yellow bonus)
temp_jackpot_list, p_jackpot_list = prob.get_jackpots()

# --- Simulation setup ---
for batch in range(batches):
    # Randomize all probability-driven index lists
    for i in range(len(p_wilds_list)):
        reel_index_list[i] = np.random.choice(len(reel_list[i]), size=(n, 5), p=p_reel_list[i])
        mystery_index_list[i] = np.random.choice(len(mystery_list[i]), size=n, p=p_mystery_list[i])

    for i in range(3):
        bonus_state_index_list[i] = np.random.choice(len(bonus_state_list[i]), size=n, p=pb_list[i])

    jackpot_list = np.random.choice(temp_jackpot_list, size=(n, 100), p=p_jackpot_list)

    reels_index = [0] * 7
    bonus_index = [0, 0, 0]
    jackpot_index = 0

    # --- Spin loop ---
    for i in range(n):
        # Base spin
        reels = np.array([reel_list[0][idx] for idx in reel_index_list[0][i]]).T
        pay += evaluate(reels, mystery_list[0][mystery_index_list[0][i]])
        
        
        # Check number of active bonuses
        num_bonus = np.sum(reels[3:6])
        if num_bonus > 0:
            num_bonus = min(num_bonus, 3)
            bonus_state += bonus_state_list[num_bonus - 1][bonus_state_index_list[num_bonus - 1][bonus_index[num_bonus - 1]]]
            bonus_index[num_bonus - 1] += 1

        # --- Triggered Bonus Round ---
        if np.sum(bonus_state[:3]) > 0:
            pay += 1  # Bonus refunds spin cost

            # Free Game Calculation (blue bonus)
            if bonus_state[0]:
                fg = 100 if bonus_state[3] > 90 else 9 + bonus_state[3]
                bonus_state[0] = bonus_state[3] = 0
            else:
                fg = 7  #default if blue bonus is not triggered

            # Jackpot size setup
            if bonus_state[2]:
                jackpot_pay[0] = bonus_state[8] / 4 + 17.5
                jackpot_pay[1] = bonus_state[7] / 4 + 10
                jackpot_pay[2] = bonus_state[6] / 4 + 7.5
                jackpot_pay[3] = bonus_state[5] / 4 + 2.5
                bonus_state[5:9] = 0

            # --- Free Games ---
            for fg_idx in range(fg):
                # Adjust wild level for second bonus
                if bonus_state[1]:
                    wild_state = bonus_state[4] if bonus_state[4] < 6 else 5
                    reels = np.array([reel_list[wild_state + 1][idx]
                                      for idx in reel_index_list[wild_state + 1][reels_index[wild_state]]]).T
                    if fg_idx + 1 == fg:
                        bonus_state[1] = bonus_state[4] = 0
                else:
                    wild_state = 6
                    reels = np.array([reel_list[wild_state + 1][idx]
                                      for idx in reel_index_list[wild_state + 1][reels_index[wild_state]]]).T

                # Evaluate free game result
                pay += evaluate(reels, mystery_list[0][mystery_index_list[wild_state + 1][reels_index[wild_state]]])
                reels_index[wild_state] += 1

                # Jackpot triggers
                if bonus_state[2]:
                    jp_val = jackpot_list[jackpot_index, fg_idx]
                    
                    if jp_val == 1:
                        pay += 12_500   # Mega
                    elif jp_val == 2:
                        pay += 750     # Grand
                    elif jp_val == 3:
                        pay += jackpot_pay[0]; jackpot_pay[0] = 17.5
                    elif jp_val == 4:
                        pay += jackpot_pay[1]; jackpot_pay[1] = 10
                    elif jp_val == 5:
                        pay += jackpot_pay[2]; jackpot_pay[2] = 7.5
                    elif jp_val == 6:
                        pay += jackpot_pay[3]; jackpot_pay[3] = 2.5

                    if fg_idx + 1 == fg:
                        bonus_state[2] = 0
                        jackpot_index += 1
                        
# --- RTP output ---
print(pay / n / batches)
