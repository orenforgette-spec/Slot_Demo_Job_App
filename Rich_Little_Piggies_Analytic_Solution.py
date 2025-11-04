import numpy as np
import math
import itertools
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
"""

Prepared by Oren Forgette - October 2025

E-mail: OrenForgette@gmail.com

Purpose: Analytically determines the RTP by computing the weighted probability

of each state and its corresponding individual RTP

"""

# Runtime is about 15 minutes
class Bonus:
    def get_p_mys(self, mys_pos):
        """
        Calculate the probability that a mystery symbol reveals a bonus coin.

        Notes:
            - Mystery can reveal any symbol besides another mystery.
            - A bonus coin appears only from a mystery symbol.
            - A bonus coin may appear in addition to a symbol.

        Args:
            mys_pos (int): Position index of the mystery symbol.

        Returns:
            float: Probability of a mystery appearing in a column.
        """
        probabilities = {
            0: 142 / 192,
            1: 4 / 192,
            2: 4 / 192,
            3: 42 / 192
        }

        # Default to 0 if mys_pos is not a valid key
        return probabilities.get(mys_pos, 0.0)
    def get_p_activation(self):
        """
        Compute the probability distribution of bonus activations.
        
        Each mystery symbol has a 1/23 chance of revealing a bonus coin.
        The calculation iterates over all possible combinations of
        mystery symbol positions and aggregates probabilities for
        0, 1, 2, or 3 bonus activations.
        
        Returns:
            list[float]: Probabilities [P(0 bonus), P(1 bonus), P(2 bonus), P(3 bonus)]
        """
        pbonus = [0.0, 0.0, 0.0, 0.0]
        positions = range(4)

        # Iterate over all combinations of mystery states for 5 positions
        for mys_combo in itertools.product(positions, repeat=5):
            probs = [self.get_p_mys(m) for m in mys_combo]
            base_prob = math.prod(probs)
            mystery_count = sum(mys_combo)

            # P(0 bonus coins)
            pbonus[0] += base_prob * (22 / 23) ** mystery_count

            # P(1 bonus coin)
            pbonus[1] += base_prob * (22 / 23) ** (mystery_count - 1) * (mystery_count / 23)

            # P(2 bonus coins)
            if mystery_count > 1:
                combinations = math.comb(mystery_count, 2)
                pbonus[2] += base_prob * (22 / 23) ** (mystery_count - 2) * combinations / (23 ** 2)

        # P(3 bonus coins) = 1 - sum of the others bonus coins capped at 3
        pbonus[3] = 1 - sum(pbonus[:3])

        return pbonus
    def get_pos3(self, r_transform, b_transform, y_transform, red, blue, yellow):
        """
        Compute the positions of bonus states in the coordinate space of the Markov matrix.

        Args:
            r_transform (list[float]): Red transformation states.
            b_transform (list[float]): Blue transformation states.
            y_transform (list[float]): Yellow transformation states.
            red (int): Red position offset.
            blue (int): Blue position offset.
            yellow (int): Yellow position offset.

        Returns:
            list[int]: List of position indices representing bonus states.
        """

        def get_pos(transform, i, offset, scale=1):
            """Helper to compute position contribution for a given color transform."""
            if i == 0:
                return 0
            elif i == 1:
                return scale * (offset + 1 if transform[0] > transform[1] else offset)
            elif i == 2:
                return scale * (offset + 1)
            return 0

        # Constants for scaling based on original formula
        BLUE_SCALE = 92 * 6
        YELLOW_SCALE = 6

        bonus_pos = []
        for i0 in range(len(r_transform)):
            pos0 = get_pos(r_transform, i0, red)
            for i1 in range(len(b_transform)):
                pos1 = get_pos(b_transform, i1, blue, BLUE_SCALE)
                for i2 in range(len(y_transform)):
                    pos2 = get_pos(y_transform, i2, yellow, YELLOW_SCALE)
                    bonus_pos.append(pos0 + pos1 + pos2)

        return bonus_pos
    def mult3(self, r_transform, b_transform, y_transform, r_state, b_state, y_state, pbonus):
        """
        Compute the combined transformation probabilities for red, blue, and yellow bonus states.

        Notes:
            - A bonus coin may randomly trigger a bonus, increase its size, or nothing.
            - bonus_0 (blue): number of free games (default 7 if not triggered) (min value 9)
            - bonus_1 (red): number of wilds on reel (default 8 if not triggered) (min value 15)
            - bonus_2 (yellow): jackpots (6 total; 4 can increase in size)
            - All bonus sizes reset after trigger.
            
            Bonus trigger probabilities:
                * 3 active bonuses:
                    - 1/2 of the time → all 3 triggered
                    - 1/12 of the time → 2 triggered
                    - 5/12 of the time → follow transformation matrix
                * 2 active bonuses:
                    - 1/6 of the time → both triggered
                    - otherwise follow transformation matrix

        Args:
            r_transform (list[float]): Red transformation probabilities.
            b_transform (list[float]): Blue transformation probabilities.
            y_transform (list[float]): Yellow transformation probabilities.
            r_state (int): Current red state index.
            b_state (int): Current blue state index.
            y_state (int): Current yellow state index.
            pbonus (list[float]): Probabilities [p0, p1, p2, p3].

        Returns:
            list[float]: Combined bonus transformation probabilities.
        """
        t1, t2, t3 = pbonus[1], pbonus[2], pbonus[3]
        t_total = t1 + t2 + t3

        bonus = []
        n_r, n_b, n_y = len(r_transform), len(b_transform), len(y_transform)

        for r_idx in range(n_r):
            r_val = r_transform[r_idx]
            for b_idx in range(n_b):
                b_val = b_transform[b_idx]
                for y_idx in range(n_y):
                    y_val = y_transform[y_idx]

                    val = (t3 / t_total / 2 * 5 / 6 * r_val * b_val * y_val)

                    # --- Conditions for matching states ---
                    if r_idx == r_state:
                        val += t2 / t_total * b_val * y_val / 3 * 5 / 6
                        if b_idx == b_state:
                            val += t1 / t_total * y_val / 3
                        if y_idx == y_state:
                            val += t1 / t_total * b_val / 3

                    if b_idx == b_state:
                        val += t2 / t_total * r_val * y_val / 3 * 5 / 6
                        if y_idx == y_state:
                            val += t1 / t_total * r_val / 3

                    if y_idx == y_state:
                        val += t2 / t_total * r_val * b_val / 3 * 5 / 6

                    # --- Zero-state interactions ---
                    if r_idx == 0:
                        if b_idx == 0:
                            val += t3 / t_total / 3 / 2 / 6 * y_val
                            if y_idx == 0:
                                val += t3 / t_total / 2
                            if y_idx == y_state:
                                val += t2 / t_total * 1 / 6 / 3
                        if y_idx == 0:
                            val += t3 / t_total / 2 / 6 * b_val / 3
                            if b_idx == b_state:
                                val += t2 / t_total * 1 / 6 / 3

                    if b_idx == 0:
                        if y_idx == 0:
                            val += t3 / t_total / 2 / 6 * r_val / 3
                            if r_idx == r_state:
                                val += t2 / t_total * 1 / 6 / 3

                    bonus.append(val)

        return bonus
    def get_axis_probs(self,pos, max_pos, pd, pn, pup):
        """Return transition probabilities [down, (stay), up] for one axis."""
        """also returns neutral state"""
        if pos == 0:
            return [pd + pn, pup],0  # bottom boundary → no stay
        elif pos == max_pos:
            return [pd, pup + pn],1  # top boundary → no stay
        else:
            return [pd, pn, pup],1  # interior → down, stay, up 
    def get_steady_state(self):
        """
        Calculate the steady-state distribution for the bonus feature.

        Builds the Markov transition matrix using self.get_axis_probs(),
        self.mult3(), and self.get_pos3(), then finds the left eigenvector
        (steady-state) by solving A.T * v = v.
        """

        # Transition probability parameters
        pd, pup, pn = 1/26, 8/26, 17/26
        num_states = 6 * 92**2

        # Initialize storage for transition data
        bonus = [[] for _ in range(num_states)]
        bonus_pos = [[] for _ in range(num_states)]

        # Precompute activation probabilities
        pbonus = self.get_p_activation()

        # ---------------------------
        # Build all transitions
        # ---------------------------
        for state in range(num_states):
            red_idx, red = divmod(state, 6)
            blue, yellow = divmod(red_idx, 92)

            # Get per-axis transition probabilities and current states
            r_transform, r_state = self.get_axis_probs(red, 5, pd, pn, pup)
            b_transform, b_state = self.get_axis_probs(blue, 91, pd, pn, pup)
            y_transform, y_state = self.get_axis_probs(yellow, 91, pd, pn, pup)

            # Compute transition probabilities and destination indices
            bonus[state] = self.mult3(r_transform, b_transform, y_transform,
                                      r_state, b_state, y_state, pbonus)

            bonus_pos[state] = self.get_pos3(r_transform, b_transform, y_transform,
                                             red, blue, yellow)

        # ---------------------------
        # Assemble sparse matrix in COO format
        # ---------------------------
        data, row, col = [], [], []

        for origin_state, transitions in enumerate(bonus):
            destinations = bonus_pos[origin_state]
            for prob, dest in zip(transitions, destinations):
                data.append(prob)
                col.append(dest)
                row.append(origin_state)

        # Convert to sparse CSR matrix
        A = coo_matrix((data, (row, col)), shape=(num_states, num_states)).tocsr()

        # ---------------------------
        # Compute steady-state (left eigenvector)
        # ---------------------------
        A_T = A.T
        values, vectors = eigsh(A_T, k=1, sigma=1)

        # Normalize eigenvector
        steady_state = vectors[:, 0].real
        steady_state /= np.sum(steady_state)

        return steady_state
class Line_Pays:
    def evaluate(self, p_symbol_list):
        """
        Evaluate all paylines and return the total expected payout.

        Rules:
            - Line pays must occur on adjacent reels, starting from the leftmost reel.
            - Only the highest and longest win on each line is paid.
            - Multiple wins on different lines are all counted.
            - Wilds (symbol #10) can substitute for any symbol except bonus coins.
        """
        pay = 0.0
        mystery = [0, 0, 0, 0, 0]

        # -----------------------------------
        # Payline and symbol payout setup
        # -----------------------------------
        paylines = np.array([
            [1,0,1,1,1,2,1,3,1,4], [0,0,0,1,0,2,0,3,0,4], [2,0,2,1,2,2,2,3,2,4],
            [0,0,1,1,2,2,1,3,0,4], [2,0,1,1,0,2,1,3,2,4], [1,0,0,1,0,2,0,3,1,4],
            [1,0,2,1,2,2,2,3,1,4], [0,0,0,1,1,2,2,3,2,4], [2,0,2,1,1,2,0,3,0,4],
            [1,0,0,1,1,2,0,3,1,4], [1,0,2,1,1,2,2,3,1,4], [0,0,1,1,1,2,1,3,2,4],
            [2,0,1,1,1,2,1,3,0,4], [1,0,1,1,0,2,1,3,2,4], [1,0,1,1,2,2,1,3,0,4],
            [0,0,1,1,0,2,1,3,0,4], [2,0,1,2,2,2,1,3,2,4], [0,0,0,1,2,2,0,3,0,4],
            [2,0,2,1,0,2,2,3,2,4], [1,0,0,1,2,2,0,3,1,4], [1,0,2,1,0,2,2,3,1,4],
            [0,0,2,1,0,2,2,3,0,4], [2,0,0,1,2,2,0,3,2,4], [0,0,2,1,2,2,2,3,0,4],
            [2,0,0,1,0,2,0,3,2,4]
        ])

        symbol_pays = np.array([
            [0.20, 1.25, 2.00],  # 0
            [0.10, 0.25, 0.60],  # 1
            [0.10, 0.25, 0.60],  # 2
            [0.05, 0.20, 0.60],  # 3
            [0.05, 0.20, 0.60],  # 4
            [0.05, 0.20, 0.60],  # 5
            [0.15, 0.40, 1.00],  # 6
            [0.10, 0.25, 0.60],  # 7
            [0.15, 0.60, 1.25],  # 8
            [0.15, 0.40, 1.00],  # 9
        ])

        total_symbols = sum(p_symbol_list)

        # -----------------------------------
        # Evaluate each symbol type
        # -----------------------------------
        for symbol in range(10):
            p_symbol = p_symbol_list[symbol]
            p_wild = p_symbol_list[10]

            # Base probability matrices
            p_square = (p_symbol + p_wild) / total_symbols
            base_table = np.full((3, 5), p_square)
            wild_table = np.full((3, 5), p_wild / total_symbols)
            temp_table = base_table.copy()
            temp_wild_table = wild_table.copy()

            # -----------------------------------
            # Mystery symbol loop (present / not present)
            # -----------------------------------
            for mys_sym in range(2):
                if mys_sym:  # Mystery symbol present
                    m_prob = (p_symbol + p_wild) / total_symbols
                    p_flag = 1
                else:
                    m_prob = 1 - (p_symbol + p_wild) / total_symbols
                    p_flag = 0

                # Nested loops over all mystery symbol positions (5 reels × 8 possibilities)
                for mys_pos_0 in range(8):
                    table, mystery = self.get_mystery(base_table, mystery, 0, mys_pos_0, temp_table, p_flag)
                    wm_table = self.get_mystery(wild_table.copy(), mystery, 0, mys_pos_0, temp_wild_table, 1)[0]
                    wnm_table = self.get_mystery(wild_table.copy(), mystery, 0, mys_pos_0, temp_wild_table, 0)[0]

                    for mys_pos_1 in range(8):
                        table, mystery = self.get_mystery(table, mystery, 1, mys_pos_1, temp_table, p_flag)
                        wm_table = self.get_mystery(wm_table, mystery, 1, mys_pos_1, temp_wild_table, 1)[0]
                        wnm_table = self.get_mystery(wnm_table, mystery, 1, mys_pos_1, temp_wild_table, 0)[0]

                        for mys_pos_2 in range(8):
                            table, mystery = self.get_mystery(table, mystery, 2, mys_pos_2, temp_table, p_flag)
                            wm_table = self.get_mystery(wm_table, mystery, 2, mys_pos_2, temp_wild_table, 1)[0]
                            wnm_table = self.get_mystery(wnm_table, mystery, 2, mys_pos_2, temp_wild_table, 0)[0]

                            for mys_pos_3 in range(8):
                                table, mystery = self.get_mystery(table, mystery, 3, mys_pos_3, temp_table, p_flag)
                                wm_table = self.get_mystery(wm_table, mystery, 3, mys_pos_3, temp_wild_table, 1)[0]
                                wnm_table = self.get_mystery(wnm_table, mystery, 3, mys_pos_3, temp_wild_table, 0)[0]

                                for mys_pos_4 in range(8):
                                    table, mystery = self.get_mystery(table, mystery, 4, mys_pos_4, temp_table, p_flag)
                                    wm_table = self.get_mystery(wm_table, mystery, 4, mys_pos_4, temp_wild_table, 1)[0]
                                    wnm_table = self.get_mystery(wnm_table, mystery, 4, mys_pos_4, temp_wild_table, 0)[0]

                                    # Compute mystery symbol combination probability
                                    p_mystery = 1
                                    for j in mystery:
                                        if j == 0:
                                            p_mystery *= 142 / 192
                                        elif j == 1:
                                            p_mystery *= 4 / 192 / 3
                                        elif j == 2:
                                            p_mystery *= 4 / 192 / 3
                                        elif j == 3:
                                            p_mystery *= 42 / 192

                                    # -----------------------------------
                                    # Evaluate all paylines
                                    # -----------------------------------
                                    for line in paylines:
                                        prob3 = m_prob * p_mystery * table[line[0], line[1]] * table[line[2], line[3]] * table[line[4], line[5]]
                                        pay += prob3 * symbol_pays[symbol, 0] * (1 - table[line[6], line[7]])

                                        prob4 = prob3 * table[line[6], line[7]]
                                        pay += prob4 * (
                                            symbol_pays[symbol, 1] * (1 - table[line[8], line[9]])
                                            + table[line[8], line[9]] * symbol_pays[symbol, 2]
                                        )

                                        # -----------------------------------
                                        # Wild adjustment — remove double counts
                                        # -----------------------------------
                                        if mys_sym:
                                            prob3wm = (p_wild / total_symbols) * p_mystery * wm_table[line[0], line[1]] * wm_table[line[2], line[3]] * wm_table[line[4], line[5]]
                                            prob3wnm = (p_symbol / total_symbols) * p_mystery * wnm_table[line[0], line[1]] * wnm_table[line[2], line[3]] * wnm_table[line[4], line[5]]
                                            pay -= symbol_pays[symbol, 0] * (1 - table[line[6], line[7]]) * (prob3wm + prob3wnm)

                                            prob4wm = prob3wm * wm_table[line[6], line[7]]
                                            prob4wnm = prob3wnm * wnm_table[line[6], line[7]]
                                            pay -= symbol_pays[symbol, 1] * (1 - table[line[8], line[9]]) * (prob4wm + prob4wnm)

                                            if symbol > 0:
                                                pay -= prob4wm * wm_table[line[8], line[9]] * symbol_pays[symbol, 2]
                                                pay -= prob4wnm * wnm_table[line[8], line[9]] * symbol_pays[symbol, 2]
                                        else:
                                            prob3wnm = m_prob * p_mystery * wnm_table[line[0], line[1]] * wnm_table[line[2], line[3]] * wnm_table[line[4], line[5]]
                                            pay -= symbol_pays[symbol, 0] * (1 - table[line[6], line[7]]) * prob3wnm

                                            prob4wnm = prob3wnm * wnm_table[line[6], line[7]]
                                            pay -= symbol_pays[symbol, 1] * (1 - table[line[8], line[9]]) * prob4wnm

                                            if symbol > 0:
                                                pay -= prob4wnm * wnm_table[line[8], line[9]] * symbol_pays[symbol, 2]

        return pay
    def get_mystery(self, table, mystery, num_mys, mys_pos, temp_table, p):
        """
        Update the table and mystery arrays based on the mystery position.

        All mysteries reveal the same symbol, but depending on `mys_pos`,
        different rows or columns are replaced by probability `p` or restored
        from `temp_table`.

        Parameters
        ----------
        table : np.ndarray
            The current symbol probability table.
        mystery : np.ndarray
            Array tracking which type of mystery is applied.
        num_mys : int
            Index of the current mystery being processed.
        mys_pos : int
            Mystery position flag (0–7) determining the transformation pattern.
        temp_table : np.ndarray
            Original table used for restoring values.
        p : float
            Probability or weight value to insert.

        Returns
        -------
        table, mystery : tuple
        Updated table and mystery arrays.
        """

        # Reset to baseline
        mystery[num_mys] = 0
        table[:, num_mys] = temp_table[:, num_mys]

        # Define row operations by position
        if mys_pos in (1, 2, 3):  # reveal specific row symbol
            mystery[num_mys] = 1
            table[:, num_mys] = temp_table[:, num_mys]
            table[mys_pos - 1, num_mys] = p

        elif mys_pos in (4, 5, 6):  # replace all rows with p except one original
            mystery[num_mys] = 2
            table[:, num_mys] = p
            table[mys_pos - 4, num_mys] = temp_table[mys_pos - 4, num_mys]

        elif mys_pos == 7:  # full replacement
            mystery[num_mys] = 3
            table[:, num_mys] = p

        return table, mystery
    def get_pays(self):
        """
        Calculate the total payout for different numbers of wild symbols.

        Iterates through predefined wild symbol counts, updates the paytable,
        and evaluates the resulting total line pay using `evaluate()`.

        Returns:
            list[float]: Expected payouts corresponding to each wild count.
        """
        # Number of wild symbols to test (increases the probability of wilds)
        wild_counts = [8, 15, 30, 45, 60, 75, 100]

        # Base symbol distribution (last index = wilds)
        base_symbol_weights = np.array([18, 18, 18, 18, 18, 20, 20, 18, 18, 18, 0])

        pay_list = []

        for wild_count in wild_counts:
            symbol_weights = base_symbol_weights.copy()
            symbol_weights[10] = wild_count  # Assign wild count
            total_pay = self.evaluate(symbol_weights)
            pay_list.append(total_pay)

        return pay_list
class Jackpots:
    def get_j_pays(self, free_games, yellow):
        """
        Calculate the average expected jackpot payout based on:
          - the number of free games
          - the jackpot level increases (yellow)

        Jackpot probabilities and base pay values are derived from
        internal configuration, and incremental growth is modeled 
        using exponential decay probabilities.

        Args:
            blue (int): Number of free games (affects jackpot hit frequency).
            yellow (int): Number of jackpot level increases.

        Returns:
            float: Average expected jackpot payout.
        """

        # Base probabilities of hitting each jackpot (out of 200,000)
        jackpot_probs = {
            "mega": 1 / 200_000,
            "grand": 15 / 200_000,
            "major": 12_500 / 200_000,
            "maxi": 15_000 / 200_000,
            "minor": 17_500 / 200_000,
            "mini": 17_500 / 200_000,
        }

        # Corresponding payout values for each jackpot tier
        jackpot_values = {
            "mega": 12_500,
            "grand": 750,
            "major": 17.5,
            "maxi": 10,
            "minor": 7.5,
            "mini": 2.5,
        }

        # --- Base Expected Jackpot Payout ---
        pay = sum(jackpot_probs[j] * jackpot_values[j] for j in jackpot_probs)
        pay *= free_games  # scale by number of free games

        # --- Incremental Jackpot Growth ---
        # Probabilities that jackpots increase with each game
        p_inc = {
            "major": 5 / 22,
            "maxi": 5 / 22,
            "minor": 6 / 22,
            "mini": 6 / 22,
        }

        # Add contributions from progressive jackpots (based on number of spins)
        """jackpots may randomly increase by an amount between 0.25 and 6.75
        for each increase in jackpot size"""
        pay += (
            ((1 - (1 - jackpot_probs["major"]) ** free_games) * p_inc["major"] +
             (1 - (1 - jackpot_probs["maxi"]) ** free_games) * p_inc["maxi"])
            * (yellow + 1) * 3.5
        )

        pay += (
            ((1 - (1 - jackpot_probs["minor"]) ** free_games) * p_inc["minor"] +
             (1 - (1 - jackpot_probs["mini"]) ** free_games) * p_inc["mini"])
            * (yellow + 1) * 3.5
        )

        return pay
# --- Instantiate Core Components ---
line_pays = Line_Pays()
bonus_state = Bonus()
jackpot = Jackpots()

# --- Compute Base Elements ---
steady_state = bonus_state.get_steady_state()  # Steady-state distribution of bonus states
pays = line_pays.get_pays()            # Expected line pays for each wild configuration
p_activation = bonus_state.get_p_activation()  # Probability of bonus activation outcomes

# --- Compute Trigger Probabilities ---
p_trigger = [0, 0, 0]

# Single bonus trigger probability
p_trigger[0] = (
    p_activation[1] / 26
    + p_activation[2] * 5 / 6 * 25 / 26**2 * 2
    + p_activation[3] / 2 * 5 / 6 * 25 * 25 / 26**3 * 3
) / 3

# Double bonus trigger probability
p_trigger[1] = (
    p_activation[2] * (1 / 6 + 5 / 6 / 26**2)
    + p_activation[3] / 2 * (1 / 6 * 25 / 26  + 5 / 6 * 25 / 26**3 * 3)
) / 3

# Triple bonus trigger probability
p_trigger[2] = p_activation[3] / 2 * (1 + 1 / 6 / 26 + 5 / 6 / 26**3)

# --- Initialize RTP with Base Game Pay ---
rtp = pays[0] + sum(p_trigger)
"""any combination of bonus coins may trigger the bonus and return 1 spin"""
# --- Combine Bonus and Jackpot Contributions ---
for i, prob_state in enumerate(steady_state):
    red_idx, red = divmod(i, 6)
    blue, yellow = divmod(red_idx, 92)

    # All three bonuses active
    rtp += (
        p_trigger[2]
        * ((9 + blue) * pays[red + 1] + jackpot.get_j_pays(9 + blue, yellow))
        * prob_state
    )

    # Two bonuses active (different possible interactions)
    rtp += p_trigger[1] * (9 + blue) * (pays[0] + pays[red + 1]) * prob_state
    rtp += p_trigger[1] * 7 * (pays[0] + pays[red + 1]) * prob_state
    rtp += p_trigger[1] * jackpot.get_j_pays(9 + blue, yellow) * prob_state
    rtp += p_trigger[1] * jackpot.get_j_pays(7, yellow) * prob_state

    # One bonus active
    rtp += p_trigger[0] * pays[0] * (9 + blue + 7) * prob_state
    rtp += p_trigger[0] * pays[red + 1] * 7 * prob_state
    rtp += p_trigger[0] * jackpot.get_j_pays(7, yellow) * prob_state

print(rtp)  