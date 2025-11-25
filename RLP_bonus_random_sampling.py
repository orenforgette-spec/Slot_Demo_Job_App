import random
import numpy as np

"""objective randomly sample all bonus states
to determine avg return to player"""

n=10_000_000
p_m=[134/192,5/192,5/192,48/192]
bon=np.array([0,0,0])
bonus=np.array([0,0,0,0,0,0])
avg_inc=1
p_jackpots=[0.15,0.05,0.009,0.00525,1/25_000,1/300_000]
pup=.05
pd = 0.0249601899556322
num_sym = 70

def get_jackpot(fg,mini,minor,maxi,major,avg_inc,p_jackpots):
    """calculates the jackpot pay"""
    p=0
    """4 / 6 jackpots have variable size"""
    mini_size=2.5+mini*avg_inc
    minor_size=7.5+minor*avg_inc
    maxi_size=10+maxi*avg_inc
    major_size=17.5+major*avg_inc
    grand_size=750
    mega_size=12500
    p_mini=p_jackpots[0]
    p_minor=p_jackpots[1]
    p_maxi=p_jackpots[2]
    p_major=p_jackpots[3]
    p_grand=p_jackpots[4]
    p_mega=p_jackpots[5]
    """randomly selects 0 or 1 jackpot to pay and reset"""
    for _ in range(fg):
        r=random.random()
        if r <p_mini:
            p+=mini_size
            mini_size=2.5
        elif r<p_mini+p_minor:
            p+=minor_size
            minor_size=7.5
        elif r<p_mini+p_minor+p_maxi:
            p+=maxi_size
            maxi_size=10
        elif r<p_mini+p_minor+p_maxi+p_major:
            p+=major_size
            major_size=17.5
        elif r<p_mini+p_minor+p_maxi+p_major+p_grand:
            p+=grand_size
        elif r<p_mini+p_minor+p_maxi+p_major+p_grand+p_mega:
            p+=mega_size
    return p
def get_line_pays(num_wilds, p_m, num_sym):
    """calulates the average return from line pays for each wild/ symbol
    configuration"""
    symbol_pays = np.array([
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

    
    p_symbol = np.array([num_sym,num_sym,num_sym,num_sym,num_sym,num_sym,
                         num_sym,num_sym,num_sym,num_sym,0], dtype=float)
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
        """calculates pay by symbol"""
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
num_wilds=[10,15,30,45,60,75,100]
pays=[0.0]*7

for i, wilds in enumerate(num_wilds):
    pays[i]=get_line_pays(wilds, p_m, num_sym)
#base pay
pay=n*pays[0]


"""bonus tansitions"""
for i in range(n):  #loop calculates random num of mysterys
    num_m=0
    p=1
    for i in range(5):
        r=random.random()
        if r<p_m[0]:
            pass
        elif r<(p_m[0] + p_m[1]):
            num_m+=1
        elif r<(p_m[0] + p_m[1] + p_m[2]):
            num_m+=2
        else:
            num_m+=3
    bonus_up=0
    bonus_t=0
    for i in range(num_m):   # mysterys may increase bonus size or trigger bonus
        r = random.random()
        if r<pup:
            bonus_up += 1
        elif r<(pup + pd):
            bonus_t += 1
    if bonus_t > 2:
        bonus_t = 3
        bonus_up = 0
    elif bonus_t == 2 and bonus_up:
        bonus_up = 1
    elif bonus_t == 1 and bonus_up > 1:
        bonus_up = 2
    elif bonus_up > 2:
        bonus_up = 3
    triggers= random.sample([0,1,2], bonus_t)   # each bonus can trigger only once
    remaining=[]   # a bonus cannot increase if it is triggered the third bonus (jackpots)
    # can increase in 4 different paths
    if 0 not in triggers:
        remaining.append(0)
    if 1 not in triggers:
        remaining.append(1)
    if 2 not in triggers:
        remaining.append(2)
        remaining.append(3)
        remaining.append(4)
        remaining.append(5)
    ups = random.sample(sorted(remaining), bonus_up)  # each bonus can increase only once
    for i in triggers:
        bon[i]=1
    for i in ups:
        if i != 0 or bonus[i] != 5:   #bonuses have maximum size ignores larger size caps
            bonus[i] += 1
    if bon[0] and bon[1] and bon[2]:   #logic ensures if multiple bonuses are triggered only pay once
        pay+=get_jackpot((9+bonus[1]),bonus[2],bonus[3],bonus[4],bonus[5],avg_inc,p_jackpots)
        pay+=(9+bonus[1])*pays[bonus[0]+1]
        bonus[:]=0
    elif bon[0] and bon[1]:
        pay+=(9+bonus[1])*pays[bonus[0]+1]
        bonus[0],bonus[1]=0,0
    elif bon[0] and bon[2]:
        pay+=get_jackpot(7,bonus[2],bonus[3],bonus[4],bonus[5],avg_inc,p_jackpots)
        pay += 7*pays[bonus[0]+1]
        bonus[0],bonus[2],bonus[3],bonus[4],bonus[5]=0,0,0,0,0
    elif bon[0]:
        pay += 7*pays[bonus[0]+1]
        bonus[0]=0
    elif bon[1] and bon[2]:
        pay+=get_jackpot((9+bonus[1]),bonus[2],bonus[3],bonus[4],bonus[5],avg_inc,p_jackpots)
        pay+=(9+bonus[1])*pays[0]
        bonus[1],bonus[2],bonus[3],bonus[4],bonus[5]=0,0,0,0,0
    elif bon[1]:
        pay+=(9+bonus[1])*pays[0]
        bonus[1]=0
    elif bon[2]:
        pay+=get_jackpot(7,bonus[2],bonus[3],bonus[4],bonus[5],avg_inc,p_jackpots)
        pay+=7*pays[0]
        bonus[2],bonus[3],bonus[4],bonus[5]=0,0,0,0
    bon[:]=0
            
print(pay/n)

        