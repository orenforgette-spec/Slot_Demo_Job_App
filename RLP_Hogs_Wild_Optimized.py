import numpy as np
import math
from scipy.optimize import differential_evolution, LinearConstraint

"""
Oren Forgette
objective
optimize distribution of random variables to give desired results
"""

"""
===========================================================
Fixed Variables
===========================================================
"""

symbol_pays = np.array([          #the amount each symbol pays
    [0.2, 1.25, 2],
    [0.1, 0.25, 0.6],
    [0.1, 0.25, 0.6],
    [0.05, 0.2, 0.6],
    [0.05, 0.2, 0.6],
    [0.05, 0.2, 0.6],
    [0.15, 0.4, 1],
    [0.1, 0.25, 0.6],
    [0.15, 0.6, 1.25],
    [0.15, 0.4, 1]
])
num_wilds=[10,15,30,45,60,75,100]    # the number of wilds in the base game
# and each of the 6 bonus levels
pay_jackpot = np.array([2.5, 7.5, 10, 17.5, 750, 12500])
#the base pay of each jackpot

"""
===========================================================
Desired Results 
===========================================================
"""

desired_rtp = 0.96
# the average return to player normalized to wager per spin
desired_trigger_rate = 1 / 30
#the probability atleast one bonus will trigger per spin
desired_up_rate = 1 / 6
# the probability any bonus will increase in size per spin
"""
===========================================================
Optimization 1
===========================================================
Finds a combination of mystery probabilities and per mystery
transition probabilities that correspond with the desired
per spin transition rate probabilities
"""

class Optimize:
    def __init__(self,desired_trigger_rate,desired_up_rate):
        """solving for these parameters"""
        self.desired_trigger_rate = desired_trigger_rate
        self.desired_up_rate = desired_up_rate
        
    def get_p_transition(self,p_m,pup,pd):
        p_mys = [0.0] * 16   # the probability x mysterys will occur per spin
        
        # -----------------------------
        # Multinomial expansion (5 trials)
        # -----------------------------
        """all combinations of mystery symbols to 
        find probability of total num of mystery"""
        p_mys[0]  = p_m[0]**5

        p_mys[1]  = (
            5  * p_m[0]**4 * p_m[1]
        )

        p_mys[2]  = (
            10 * p_m[0]**3 * p_m[1]**2 +
             5 * p_m[0]**4 * p_m[2]
        )

        p_mys[3]  = (
             5 * p_m[0]**4 * p_m[3] +
            20 * p_m[0]**3 * p_m[1] * p_m[2] +
            10 * p_m[0]**2 * p_m[1]**3
        )

        p_mys[4]  = (
            20 * p_m[0]**3 * p_m[1] * p_m[3] +
            10 * p_m[0]**3 * p_m[2]**2 +
             5 * p_m[0]    * p_m[1]**4 +
            30 * p_m[0]**2 * p_m[1]**2 * p_m[2]
        )

        p_mys[5]  = (
            20 * p_m[0]    * p_m[1]**3 * p_m[2] +
            30 * p_m[0]**2 * p_m[1]**2 * p_m[3] +
            30 * p_m[0]**2 * p_m[1]    * p_m[2]**2 +
            20 * p_m[0]**3 * p_m[2]    * p_m[3]
        )

        p_mys[6]  = (
            10 * p_m[0]**3 * p_m[3]**2 +
             5 * p_m[1]**4 * p_m[2] +
            20 * p_m[0]    * p_m[1]**3 * p_m[3] +
            30 * p_m[0]    * p_m[1]**2 * p_m[2]**2 +
            60 * p_m[0]**2 * p_m[1]    * p_m[2] * p_m[3] +
            10 * p_m[0]**2 * p_m[2]**3
        )

        p_mys[7]  = (
            30 * p_m[0]**2 * p_m[2]**2 * p_m[3] +
             5 * p_m[1]**4 * p_m[3] +
            60 * p_m[0]    * p_m[1]**2 * p_m[2] * p_m[3] +
            10 * p_m[1]**3 * p_m[2]**2 +
            20 * p_m[0]    * p_m[1]    * p_m[2]**3 +
            30 * p_m[0]**2 * p_m[1]    * p_m[3]**2
        )

        p_mys[8]  = (
            30 * p_m[0]**2 * p_m[2]    * p_m[3]**2 +
            30 * p_m[0]    * p_m[1]**2 * p_m[3]**2 +
            60 * p_m[0]    * p_m[1]    * p_m[2]**2 * p_m[3] +
            20 * p_m[1]**3 * p_m[2]    * p_m[3] +
            10 * p_m[1]**2 * p_m[2]**3 +
             5 * p_m[0]    * p_m[2]**4
        )

        p_mys[9]  = (
            10 * p_m[0]**2 * p_m[3]**3 +
            60 * p_m[0]    * p_m[1]    * p_m[2] * p_m[3]**2 +
            10 * p_m[1]**3 * p_m[3]**2 +
            20 * p_m[0]    * p_m[2]**3 * p_m[3] +
            30 * p_m[1]**2 * p_m[2]**2 * p_m[3] +
             5 * p_m[1]    * p_m[2]**4
        )

        p_mys[10] = (
            20 * p_m[0]    * p_m[1]    * p_m[3]**3 +
            30 * p_m[0]    * p_m[2]**2 * p_m[3]**2 +
            30 * p_m[1]**2 * p_m[2]    * p_m[3]**2 +
            20 * p_m[1]    * p_m[2]**3 * p_m[3] +
                  p_m[2]**5
        )

        p_mys[11] = (
            20 * p_m[0]    * p_m[2]    * p_m[3]**3 +
            10 * p_m[1]**2 * p_m[3]**3 +
            30 * p_m[1]    * p_m[2]**2 * p_m[3]**2 +
             5 * p_m[2]**4 * p_m[3]
        )

        p_mys[12] = (
             5 * p_m[0]    * p_m[3]**4 +
            20 * p_m[1]    * p_m[2]    * p_m[3]**3 +
            10 * p_m[2]**3 * p_m[3]**2
        )

        p_mys[13] = (
             5 * p_m[1]    * p_m[3]**4 +
            10 * p_m[2]**2 * p_m[3]**3
        )

        p_mys[14] = (
            5 * p_m[2]    * p_m[3]**4
        )

        p_mys[15] = (
            p_m[3]**5
        )
        """
        Compute the probability of triggering 0, 1, 2, or 3 bonuses,
        with and without checking whether the bonus size increases.
        """

        # ---------------------------------------------
        # Precompute useful probabilities
        # ---------------------------------------------
        p_trigger = [0.0] * 4                # probabilities for 0,1,2,3 bonuses
        p_trigger_nup = pd / (1 - pup)       # trigger prob given "no increase"

        # Arrays indexed by number of symbol occurrences (0..15)
        pt_nup_0 = [0.0] * 16                # no-trigger, no-increase probs
        pt_nup_1 = [0.0] * 16                # 1-trigger, no-increase  probs
        pt_nup_2 = [0.0] * 16                # 2-trigger, no-increase  probs
                                             # 3-trigger, no-increase is redundant

        p_up = np.zeros((16, 16))            # p_up[i,j] = prob of i symbols w/ j upgrades

        # ---------------------------------------------
        #compute probability of bonus trigger
        # ---------------------------------------------
        for num_mys, p in enumerate(p_mys):

            # --- Number of bonus triggers (0,1,2)
            p_trigger[0] += p * (1 - pd) ** num_mys

            p_trigger[1] += p * num_mys * pd * (1 - pd) ** (num_mys - 1)

            if num_mys > 1:
                p_trigger[2] += (
                    p *
                    pd**2 * (1 - pd)**(num_mys - 2) *
                    math.factorial(num_mys) / (2 * math.factorial(num_mys - 2))
                )

            # --- Triggers given "no increase" (nup)
            pt_nup_0[num_mys] = (1 - p_trigger_nup) ** num_mys
            pt_nup_1[num_mys] = num_mys * p_trigger_nup * (1 - p_trigger_nup) ** (num_mys - 1)

            if num_mys > 1:
                pt_nup_2[num_mys] = (
                    p_trigger_nup**2 *
                    (1 - p_trigger_nup)**(num_mys - 2) *
                    math.factorial(num_mys) / (2 * math.factorial(num_mys - 2))
                )

            # --- probability of y bonus increase for x mystery
            for num_inc in range(1, num_mys + 1):
                p_up[num_mys, num_inc] = (
                    p *
                    pup**num_inc *
                    (1 - pup)**(num_mys - num_inc) *
                    math.factorial(num_mys) /
                    (math.factorial(num_inc) * math.factorial(num_mys - num_inc))
                )

        # probability is constrained to 1
        p_trigger[3] = 1 - sum(p_trigger)

        # ---------------------------------------------
        # Distinguishable event probabilities
        # ---------------------------------------------
        pt0up1 = 0.0    # --- Exactly 1 increase and 0 triggers
        pt1up1 = 0.0    # --- Exactly 1 increase and 1 triggers
        pt2up1 = 0.0    # --- Exactly 1 increase and 2 triggers
        pt0up2 = 0.0    # --- Exactly 2 increase and 0 triggers
        pt1up2 = 0.0    # --- Exactly 2 increase and 1 triggers
        pt0up3 = 0.0    # --- Exactly 3 increase and 0 triggers
                        # --- Exactly 0 increase and x triggers is redundant

        for num_mys in range(16):

            if num_mys >= 1:
                pt0up1 += p_up[num_mys, 1] * pt_nup_0[num_mys - 1]

            if num_mys >= 2:
                pt1up1 += p_up[num_mys, 1] * pt_nup_1[num_mys - 1]
                pt0up2 += p_up[num_mys, 2] * pt_nup_0[num_mys - 2]

            if num_mys >= 3:
                for num_inc in range(num_mys + 1):
                    pt2up1 += p_up[num_mys, num_inc] * pt_nup_2[num_mys - num_inc]

                    if num_inc >= 2:
                        pt1up2 += p_up[num_mys, num_inc] * pt_nup_1[num_mys - num_inc]
                        
                        # 4+ increase is identical to 3 
                        if num_inc >= 3:
                            pt0up3 += p_up[num_mys, num_inc] * pt_nup_0[num_mys - num_inc]


        pup_t0 = (
            pt0up3 / 2 +
            pt0up1 / 6 +
            pt0up2 / 3
        )
        # 2 bonuses increase paths
        pup_lines = (
            pup_t0 +
            pt1up1 * (1/3/5 + 1/3/2) +
            pt2up1 / 3 +
            pt1up2 * (1/3*2/5 + 1/3)
        )
        # 4 bonus increase paths
        pup_jackpot = (
            pup_t0 +
            pt1up1 * (2/3/5) +
            pt2up1 / (3 * 4) +
            pt1up2 * (2/3 * 2/5)
        )
        """returns probabability of 1 bonus increasing per spin for both the line
        and jackpot themed bonuses, also returns the probability of 0, 1, 2 and 3 bonuses
        being triggered each spin"""
        return pup_lines, pup_jackpot, p_trigger
    def transitions(self,x):
        """optimizes the parameters P(mystery), P(trigger) 
        and P(increase) to fulfill the desired increase rate and
        trigger rate for each spin
        """
        p_m = [x[0], x[1], x[2], 1 - x[0] - x[1] - x[2]]
        pup, pd = x[3], x[4]
        pup_lines,pup_jackpot,p_trigger = self.get_p_transition(p_m, pup, pd)
        
        error_trigger_rate = abs(self.desired_trigger_rate - sum(p_trigger[1:4]))
        error_upgrade_rate = abs(self.desired_up_rate - (4 * pup_jackpot + 2 * pup_lines))

        return error_trigger_rate + error_upgrade_rate

"""
===========================================================
Optimization 1 Settings
===========================================================
Sets constraints of the parameters for optimization
"""

optimize = Optimize(desired_trigger_rate, desired_up_rate)

bounds = [
    (0.5, 1.0),         # P(0 mystery)
    (0.0, 0.1),         # P(1 mystery)
    (0.0, 0.1),         # P(2 mystery)
    (0.0, 0.125),       # P(increase)
    (0.0, 0.125),       # P(trigger)
]

# Linear constraint: p0 + p1 + p2 <= 1
# Remaining prob forms p3
prob_constraint = LinearConstraint(
    A=[[1, 1, 1, 0, 0]],
    lb=[-np.inf],
    ub=[1],
)


def stop_if_small(xk, convergence):
    """
    Stop early if the current objective value is sufficiently small.
    """
    objective = optimize.transitions(xk)
    return objective < 1e-4


result = differential_evolution(
    optimize.transitions,
    bounds=bounds,
    constraints=(prob_constraint,),
    callback=stop_if_small,
)

x = result.x
p0, p1, p2 = x[0], x[1], x[2]
p3 = 1 - p0 - p1 - p2

# these variables are used for 2nd Optimization
p_m = [p0, p1, p2, p3]
pup = x[3]
pd  = x[4]

"""
===========================================================
Optimization 1
===========================================================
Finds a combination of avg jackpot size increase, symbol
probabilities and jackpot probabilities that corresponds with
the desired return to player
"""

class Solver:

    def __init__(
        self,
        p_m,
        pup,
        pd,
        num_wilds,
        pay_jackpot,
        symbol_pays,
        desired_rtp
    ):
        # --- Symbol probability configuration ---
        self.p_m = p_m                  # list of symbol probabilities
        self.pup = pup                  # upgrade probability
        self.pd = pd                    # downgrade probability

        # --- Slot machine configuration ---
        self.num_wilds = num_wilds      # number of wild positions / wild stacks
        self.pay_jackpot = pay_jackpot  # jackpot payout
        self.symbol_pays = symbol_pays  # payout table for common symbols

        # --- Optimization target ---
        self.desired_rtp = desired_rtp  # target RTP for solver
    def func(self,x):
        """these are the parameters being optimized"""
        p_symbol = np.array([x[0],x[0],x[0],x[0],x[0],x[0],x[0],x[0],x[0],x[0],0], dtype=float)
        #all symbols except wild are equally likely
        p_jackpot = [x[1], x[2], x[3], x[4], x[5], x[6]]
        #probability of each jackpot per spin in jackpot bonus
        avg_inc = x[7]
        #average increase of a jackpot bonus per increase
        def get_line_pays(num_wilds, p_m):
            """calulates the average return from line pays for each wild/ symbol
            configuration"""
            

            #num of wilds changes in bonus games
            
            p_symbol[10] = num_wilds
            total_weight = p_symbol.sum()

            # ---P(wilds) and P(mystery) for each cell ---
            pw = p_symbol[10] / total_weight
            p_m = (1*p_m[1] + 2*p_m[2] + 3*p_m[3]) / 3

            pw_mw  = (1 - p_m) * pw + p_m           # P(wild) if mys = wild
            pw_mnw = (1 - p_m) * pw                 # P(wild) if mys not wild

            pay = 0.0

            for sym in range(10):
                """calculates line pay by symbol"""
                pays = symbol_pays[sym]

                # Base probability of symbol sym 
                p_s = (p_symbol[sym] + p_symbol[10]) / total_weight

                # Probability paths with and without mystery
                ps_ms  = (1 - p_m) * p_s + p_m
                ps_mns = (1 - p_m) * p_s

                # ------------------------------------------------------------------
                # Contribution when symbol matches mystery
                # ------------------------------------------------------------------
                pay += (
                    25 * p_s * ps_ms**3
                    * (ps_ms * (ps_ms * pays[2] + (1 - ps_ms) * pays[1])
                       + (1 - ps_ms) * pays[0])
                )

                # ------------------------------------------------------------------
                # Contribution when symbol does NOT match mystery
                # ------------------------------------------------------------------
                pay += (
                    25 * (1 - p_s) * ps_mns**3
                    * (ps_mns * (ps_mns * pays[2] + (1 - ps_mns) * pays[1])
                       + (1 - ps_mns) * pays[0])
                )

                # ===============================================================
                #                Correction (WILD interactions)
                # ===============================================================
                if sym > 0:

                    # mystery is wild
                    pay -= (
                        25 * pw * pw_mw**3
                        * (pw_mw * (pw_mw * pays[2] + (1 - ps_ms) * pays[1])
                           + (1 - ps_ms) * pays[0])
                    )

                    # mystery is symbol but not wild
                    pay -= (
                        25 * (p_symbol[sym] / total_weight) * pw_mnw**3
                        * (pw_mnw * (pw_mnw * pays[2] + (1 - ps_ms) * pays[1])
                           + (1 - ps_ms) * pays[0])
                    )

                    # mystery is not symbol or wild
                    pay -= (
                        25 * (1 - p_s) * pw_mnw**3
                        * (pw_mnw * (pw_mnw * pays[2] + (1 - ps_mns) * pays[1])
                           + (1 - ps_mns) * pays[0])
                    )

                else:  # highest paying symbol
                # a line of all wilds only pays highest paying symbol
                # same otherwise

                    pay -= (
                        25 * pw * pw_mw**3
                        * (pw_mw * ((1 - ps_ms) * pays[1])
                           + (1 - ps_ms) * pays[0])
                    )

                    pay -= (
                        25 * (p_symbol[sym] / total_weight) * pw_mnw**3
                        * (pw_mnw * ((1 - ps_ms) * pays[1])
                           + (1 - ps_ms) * pays[0])
                    )

                    pay -= (
                        25 * (1 - p_s) * pw_mnw**3
                        * (pw_mnw * ((1 - ps_mns) * pays[1])
                           + (1 - ps_mns) * pays[0])
                    )

            return pay
        
        def get_p_transition(p_m,pup,pd):   #repeated code
            p_mys = [0.0] * 16

            # -----------------------------
            # Multinomial expansion (5 trials)
            # -----------------------------
            """all combinations of mystery symbols to 
            find probability of total num of mystery"""
            p_mys[0]  = p_m[0]**5

            p_mys[1]  = (
                5  * p_m[0]**4 * p_m[1]
            )

            p_mys[2]  = (
                10 * p_m[0]**3 * p_m[1]**2 +
                 5 * p_m[0]**4 * p_m[2]
            )

            p_mys[3]  = (
                 5 * p_m[0]**4 * p_m[3] +
                20 * p_m[0]**3 * p_m[1] * p_m[2] +
                10 * p_m[0]**2 * p_m[1]**3
            )

            p_mys[4]  = (
                20 * p_m[0]**3 * p_m[1] * p_m[3] +
                10 * p_m[0]**3 * p_m[2]**2 +
                 5 * p_m[0]    * p_m[1]**4 +
                30 * p_m[0]**2 * p_m[1]**2 * p_m[2]
            )

            p_mys[5]  = (
                20 * p_m[0]    * p_m[1]**3 * p_m[2] +
                30 * p_m[0]**2 * p_m[1]**2 * p_m[3] +
                30 * p_m[0]**2 * p_m[1]    * p_m[2]**2 +
                20 * p_m[0]**3 * p_m[2]    * p_m[3]
            )

            p_mys[6]  = (
                10 * p_m[0]**3 * p_m[3]**2 +
                 5 * p_m[1]**4 * p_m[2] +
                20 * p_m[0]    * p_m[1]**3 * p_m[3] +
                30 * p_m[0]    * p_m[1]**2 * p_m[2]**2 +
                60 * p_m[0]**2 * p_m[1]    * p_m[2] * p_m[3] +
                10 * p_m[0]**2 * p_m[2]**3
            )

            p_mys[7]  = (
                30 * p_m[0]**2 * p_m[2]**2 * p_m[3] +
                 5 * p_m[1]**4 * p_m[3] +
                60 * p_m[0]    * p_m[1]**2 * p_m[2] * p_m[3] +
                10 * p_m[1]**3 * p_m[2]**2 +
                20 * p_m[0]    * p_m[1]    * p_m[2]**3 +
                30 * p_m[0]**2 * p_m[1]    * p_m[3]**2
            )

            p_mys[8]  = (
                30 * p_m[0]**2 * p_m[2]    * p_m[3]**2 +
                30 * p_m[0]    * p_m[1]**2 * p_m[3]**2 +
                60 * p_m[0]    * p_m[1]    * p_m[2]**2 * p_m[3] +
                20 * p_m[1]**3 * p_m[2]    * p_m[3] +
                10 * p_m[1]**2 * p_m[2]**3 +
                 5 * p_m[0]    * p_m[2]**4
            )

            p_mys[9]  = (
                10 * p_m[0]**2 * p_m[3]**3 +
                60 * p_m[0]    * p_m[1]    * p_m[2] * p_m[3]**2 +
                10 * p_m[1]**3 * p_m[3]**2 +
                20 * p_m[0]    * p_m[2]**3 * p_m[3] +
                30 * p_m[1]**2 * p_m[2]**2 * p_m[3] +
                 5 * p_m[1]    * p_m[2]**4
            )

            p_mys[10] = (
                20 * p_m[0]    * p_m[1]    * p_m[3]**3 +
                30 * p_m[0]    * p_m[2]**2 * p_m[3]**2 +
                30 * p_m[1]**2 * p_m[2]    * p_m[3]**2 +
                20 * p_m[1]    * p_m[2]**3 * p_m[3] +
                      p_m[2]**5
            )

            p_mys[11] = (
                20 * p_m[0]    * p_m[2]    * p_m[3]**3 +
                10 * p_m[1]**2 * p_m[3]**3 +
                30 * p_m[1]    * p_m[2]**2 * p_m[3]**2 +
                 5 * p_m[2]**4 * p_m[3]
            )

            p_mys[12] = (
                 5 * p_m[0]    * p_m[3]**4 +
                20 * p_m[1]    * p_m[2]    * p_m[3]**3 +
                10 * p_m[2]**3 * p_m[3]**2
            )

            p_mys[13] = (
                 5 * p_m[1]    * p_m[3]**4 +
                10 * p_m[2]**2 * p_m[3]**3
            )

            p_mys[14] = (
                5 * p_m[2]    * p_m[3]**4
            )

            p_mys[15] = (
                p_m[3]**5
            )
            """
            Compute the probability of triggering 0, 1, 2, or 3 bonuses,
            with and without checking whether the bonus size increases.
            """

            # ---------------------------------------------
            # Precompute useful probabilities
            # ---------------------------------------------
            p_trigger = [0.0] * 4                # probabilities for 0,1,2,3 bonuses
            p_trigger_nup = pd / (1 - pup)       # trigger prob given "no increase"

            # Arrays indexed by number of symbol occurrences (0..15)
            pt_nup_0 = [0.0] * 16                # no-trigger, no-increase probs
            pt_nup_1 = [0.0] * 16                # 1-trigger, no-increase  probs
            pt_nup_2 = [0.0] * 16                # 2-trigger, no-increase  probs
                                                 # 3-trigger, no-increase is redundant

            p_up = np.zeros((16, 16))            # p_up[i,j] = prob of i symbols w/ j upgrades

            # ---------------------------------------------
            #compute probability of bonus trigger
            # ---------------------------------------------
            for num_mys, p in enumerate(p_mys):

                # --- Number of bonus triggers (0,1,2)
                p_trigger[0] += p * (1 - pd) ** num_mys

                p_trigger[1] += p * num_mys * pd * (1 - pd) ** (num_mys - 1)

                if num_mys > 1:
                    p_trigger[2] += (
                        p *
                        pd**2 * (1 - pd)**(num_mys - 2) *
                        math.factorial(num_mys) / (2 * math.factorial(num_mys - 2))
                    )

                # --- Triggers given "no increase" (nup)
                pt_nup_0[num_mys] = (1 - p_trigger_nup) ** num_mys
                pt_nup_1[num_mys] = num_mys * p_trigger_nup * (1 - p_trigger_nup) ** (num_mys - 1)

                if num_mys > 1:
                    pt_nup_2[num_mys] = (
                        p_trigger_nup**2 *
                        (1 - p_trigger_nup)**(num_mys - 2) *
                        math.factorial(num_mys) / (2 * math.factorial(num_mys - 2))
                    )

                # --- probability of y bonus increase for x mystery
                for num_inc in range(1, num_mys + 1):
                    p_up[num_mys, num_inc] = (
                        p *
                        pup**num_inc *
                        (1 - pup)**(num_mys - num_inc) *
                        math.factorial(num_mys) /
                        (math.factorial(num_inc) * math.factorial(num_mys - num_inc))
                    )

            # probability is constrained to 1
            p_trigger[3] = 1 - sum(p_trigger)

            # ---------------------------------------------
            # Pass 2: Distinguishable event probabilities
            # ---------------------------------------------
            pt0up1 = 0.0    # --- Exactly 1 increase and 0 triggers
            pt1up1 = 0.0    # --- Exactly 1 increase and 1 triggers
            pt2up1 = 0.0    # --- Exactly 1 increase and 2 triggers
            pt0up2 = 0.0    # --- Exactly 2 increase and 0 triggers
            pt1up2 = 0.0    # --- Exactly 2 increase and 1 triggers
            pt0up3 = 0.0    # --- Exactly 3 increase and 0 triggers
                            # --- Exactly 0 increase and x triggers is redundant

            for num_mys in range(16):

                if num_mys >= 1:
                    pt0up1 += p_up[num_mys, 1] * pt_nup_0[num_mys - 1]

                if num_mys >= 2:
                    pt1up1 += p_up[num_mys, 1] * pt_nup_1[num_mys - 1]
                    pt0up2 += p_up[num_mys, 2] * pt_nup_0[num_mys - 2]

                if num_mys >= 3:
                    for num_inc in range(num_mys + 1):
                        pt2up1 += p_up[num_mys, num_inc] * pt_nup_2[num_mys - num_inc]

                        if num_inc >= 2:
                            pt1up2 += p_up[num_mys, num_inc] * pt_nup_1[num_mys - num_inc]
                            
                            # 4+ increase is identical to 3 
                            if num_inc >= 3:
                                pt0up3 += p_up[num_mys, num_inc] * pt_nup_0[num_mys - num_inc]

            # ---------------------------------------------
            # P increase and trigger per spin
            # ---------------------------------------------
            pup_t0 = (
                pt0up3 / 2 +
                pt0up1 / 6 +
                pt0up2 / 3
            )
            # 2 bonuses increase paths
            pup_lines = (
                pup_t0 +
                pt1up1 * (1/3/5 + 1/3/2) +
                pt2up1 / 3 +
                pt1up2 * (1/3*2/5 + 1/3)
            )
            # 4 bonuses increase paths
            pup_jackpot = (
                pup_t0 +
                pt1up1 * (2/3/5) +
                pt2up1 / (3 * 4) +
                pt1up2 * (2/3 * 2/5)
            )

            return pup_lines, pup_jackpot, p_trigger
              
        def get_steady_state(size,pup,pd):
            """
            Build a (size x size) Markov transition matrix for bonus levels
            and return its steady state distribution.
            """
            # --- Initialize matrix ---
            bonus = np.zeros((size, size), dtype=float)
            pn = 1 - pup - pd   # no-change probability

            # --- Fill transition matrix ---
            for i in range(size):
                for j in range(size):

                    # Start of chain: only trigger or stay
                    if i == 0 and j == 0:
                        bonus[i, j] = pd + pn

                    # End of chain: only increase or stay
                    elif i == size - 1 and j == size - 1:
                        bonus[i, j] = pup + pn

                    # trigger
                    elif j == 0:
                        bonus[i, j] = pd

                    # Stay in same state
                    elif j == i:
                        bonus[i, j] = pn

                    # increase one state
                    elif j == i + 1:
                        bonus[i, j] = pup

            # --- Compute eigenvalues and eigenvectors ---
            vals, vecs = np.linalg.eig(bonus.T)

            # --- Identify the eigenvector corresponding to λ = 1 ---
            idx = np.isclose(vals, 1.0)

            steady_state = vecs[:, idx]

            # If multiple eigenvectors returned (rare), take the first
            steady_state = steady_state[:, 0]

            # --- Normalize to form a probability distribution ---
            steady_state = steady_state / steady_state.sum()

            return steady_state
        
        def get_jackpot_pay(increment, p_jackpot, pay_jackpot):
            def get_inc_pay(pj, increment, i, p_jackpot, pay_jackpot):
                return (1 - (1 - pj) ** (9 + i)) * increment
            avg = sum(p_jackpot * pay_jackpot)
            payss = np.zeros((2, 41))
            for i in range(40):
                payss[1,i] += get_inc_pay(p_jackpot[0], increment, i, p_jackpot, pay_jackpot)
                payss[1,i] += get_inc_pay(p_jackpot[1], increment, i, p_jackpot, pay_jackpot)
                payss[1,i] += get_inc_pay(p_jackpot[2], increment, i, p_jackpot, pay_jackpot)
                payss[1,i] += get_inc_pay(p_jackpot[3], increment, i, p_jackpot, pay_jackpot)
                payss[0,i] += (i + 9) * avg
            payss[1,40] += get_inc_pay(p_jackpot[0], increment, -2, p_jackpot, pay_jackpot)
            payss[1,40] += get_inc_pay(p_jackpot[1], increment, -2, p_jackpot, pay_jackpot)
            payss[1,40] += get_inc_pay(p_jackpot[2], increment, -2, p_jackpot, pay_jackpot)
            payss[1,40] += get_inc_pay(p_jackpot[3], increment, -2, p_jackpot, pay_jackpot)
            payss[0,40] += 7 * avg
            return payss
        
        # --- Get transition probabilities ---
        pup_lines, pup_jackpot, p_trigger = get_p_transition(p_m, pup, pd)

        # --- Expected number of triggers per spin ---
        # P(1 trigger) per spin, P(2 triggers) = P(1 trigger)^2, etc.
        expected_triggers = (p_trigger[1] + 2 * p_trigger[2] + 3 * p_trigger[3]) / 3

        # --- Compute steady-state distributions ---
        jackpot_ss = get_steady_state(40, pup_jackpot, expected_triggers)
        wild_ss = get_steady_state(6, pup_lines, expected_triggers)
        fg_ss = get_steady_state(40, pup_lines, expected_triggers)

        # --- Compute average jackpot increment ---
        increment = sum(i * inc * avg_inc for i, inc in enumerate(jackpot_ss.real.flatten()))

        # --- Compute line pays for each number of wilds ---
        pays = [get_line_pays(wilds, p_m) for wilds in num_wilds]

        # --- Compute jackpot pays ---
        jackpot_pays = get_jackpot_pay(increment, p_jackpot, pay_jackpot)

        # --- Initialize total pay with base line pay ---
        pay = pays[0]

        # --- Contribution from free games and wilds (red and blue bonus) ---
        for fg, p_fg in enumerate(fg_ss):
            for wild, p_wild in enumerate(wild_ss):
                pay += (p_trigger[2]/3 + p_trigger[3]) * p_fg * p_wild * (fg + 9) * pays[wild + 1]
            pay += p_fg * (fg + 9) * (p_trigger[1] + p_trigger[2]) / 3 * pays[0]
            pay += p_fg * (p_trigger[2]/3 + p_trigger[3]) * (jackpot_pays[0, fg] + jackpot_pays[1, fg])

        # --- Contribution from wilds (red bonus) ---
        for wild, p_wild in enumerate(wild_ss):
            pay += (p_trigger[1] + p_trigger[2]) / 3 * p_wild * 7 * pays[wild + 1]

        # --- Add jackpot contribution (yellow) ---
        pay += 7 * p_trigger[1] / 3 * pays[0]
        pay += (p_trigger[1] + p_trigger[2]) / 3 * (jackpot_pays[0, 40] + jackpot_pays[1, 40])

        # --- Final absolute difference from desired RTP ---
        pay = float(np.real(pay).item())
        return abs(desired_rtp - pay)
    
"""
===========================================================
Optimization 2 Settings
===========================================================
Sets constraints of the parameters for optimization
"""

solver = Solver(p_m, pup, pd, num_wilds, pay_jackpot, symbol_pays, desired_rtp)
#amount of symbols,p_mini,p_minor,p_maxi,  p_major, p_grand, p_mega, avg_inc
bounds = [(50,120),(0,1/8),(0,1/8),(0,1/8),(0,1/8),(0,1/8),(0,1/8),(0.25,6)]

integrality = [1, 0, 0, 0, 0, 0, 0, 0] #symbols come in integer amounts

def stop_if_small(xk, convergence):
    """Stop when the best objective value is small enough."""
    value = solver.func(xk)
    return value < 1e-4

result = differential_evolution(
    solver.func,
    bounds,   
    callback=stop_if_small,
    integrality=integrality
)

x=result.x
p_sym = x[0]
p_jackpot = [x[1],x[2],x[3],x[4],x[5],x[6]]
avg_inc = x[7]

print("the probability of 0, 1, 2 or 3 mysteries per column is")
print([float(x) for x in p_m])
print("the probability a mystery will increase the bonus size is", pup)
print("the probability a mystery will trigger the bonus is", pd)
print("There are",x[0], "symbols on each reel")
print("the probality of ____ is")
print("mini", x[1])
print("minor", x[2])
print("maxi", x[3])
print("major", x[4])
print("grand", x[5])
print("mega", x[6])
print("the average jackpot size increase is", x[7])



        