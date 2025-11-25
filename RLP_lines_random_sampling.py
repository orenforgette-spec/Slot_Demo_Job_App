import numpy as np
import random 

"""objective determine the average line pay for any combination of symbols
for the Rich Little Piggies Slot game through random sampling"""

num_sym = 58      #amount of each symbol on reel
num_wilds = 10    #amount of wilds on reel
pm0 = 0.858286496060884    #probability of 0 mysteries
pm1 = 0.0212600888321558   #probability of 1 mysteries
pm2 = 0.0510401577348538   #probability of 2 mysteries

paylines =np.array( [
[1,0,1,1,1,2,1,3,1,4],  [0,0,0,1,0,2,0,3,0,4],  [2,0,2,1,2,2,2,3,2,4],
[0,0,1,1,2,2,1,3,0,4],  [2,0,1,1,0,2,1,3,2,4],  [1,0,0,1,0,2,0,3,1,4],
[1,0,2,1,2,2,2,3,1,4],  [0,0,0,1,1,2,2,3,2,4],  [2,0,2,1,1,2,0,3,0,4],
[1,0,0,1,1,2,0,3,1,4],  [1,0,2,1,1,2,2,3,1,4],  [0,0,1,1,1,2,1,3,2,4],
[2,0,1,1,1,2,1,3,0,4],  [1,0,1,1,0,2,1,3,2,4],  [1,0,1,1,2,2,1,3,0,4],
[0,0,1,1,0,2,1,3,0,4],  [2,0,1,1,2,2,1,3,2,4],  [0,0,0,1,2,2,0,3,0,4],
[2,0,2,1,0,2,2,3,2,4],  [1,0,0,1,2,2,0,3,1,4],  [1,0,2,1,0,2,2,3,1,4],
[0,0,2,1,0,2,2,3,0,4],  [2,0,0,1,2,2,0,3,2,4],  [0,0,2,1,2,2,2,3,0,4],
[2,0,0,1,0,2,0,3,2,4]
])
symbol_pays=np.array([[0.2,1.25,2],[0.1,0.25,0.6],[0.1,0.25,0.6],[0.05,0.2,0.6],
                      [0.05,0.2,0.6],[0.05,0.2,0.6],[0.15,0.4,1],[0.1,0.25,0.6],
                      [0.15,0.6,1.25],[0.15,0.4,1]])

p_symbol = np.array([num_sym] * 11)
p_symbol[10] = num_wilds
pay = 0
num = 100_000 #number of trials

def make_conditions(num_sym, num_wilds, start=1, end=p_symbol.sum() - num_wilds):
    conditions = []
    s = start
    while s <= end:
        e = min(s + num_sym - 1, end)
        conditions.append([s, e])
        s += num_sym
    conditions.append([s, s + num_wilds])
    return conditions

conditions = make_conditions(num_sym, num_wilds)

for _ in range(num):
    table = np.random.randint(1, p_symbol.sum() + 1, size=(3, 5))
    mystery_int = np.random.randint(1, p_symbol.sum() + 1)

    
    choices = list(range(0, 11)) 
    condlist_table = [(table >= low) & (table <= high) for low, high in conditions]
    condlist_mystery = [(mystery_int >= low) & (mystery_int <= high) for low, high in conditions]
    table = np.select(condlist_table, choices)
    mystery_symbol = np.select(condlist_mystery, choices)

    for i in range(5):
        n = random.random()
        if n < pm0:
            pass
        elif n < pm0 + pm1:
            table[random.randint(0, 2), i] = mystery_symbol
        elif n < pm0 + pm1 + pm2:
            a = random.randint(0, 2)
            if a == 0:
                table[1, i] = mystery_symbol
                table[2, i] = mystery_symbol
            elif a == 1:
                table[0, i] = mystery_symbol
                table[2, i] = mystery_symbol
            else:
                table[0, i] = mystery_symbol
                table[1, i] = mystery_symbol
        else:
            table[:, i] = mystery_symbol
            
    for line in paylines:
        sym = 11
        for col in range(5):
            if table[line[2 * col],line[2 * col + 1]] == 10:
                if col == 4:
                    if sym == 11:
                        pay += symbol_pays[0,2]
                    else:
                        pay += symbol_pays[sym,2]
            elif sym == 11:
                sym = table[line[2 * col],line[2 * col + 1]]
                if col == 4:
                    pay += symbol_pays[sym,2]
            elif table[line[2 * col],line[2 * col + 1]] == sym:
                if col == 4:
                    pay += symbol_pays[sym,2]
            else:
                if col == 4:
                    pay += symbol_pays[sym,1]
                elif col == 3:
                    pay += symbol_pays[sym,0]
                break
    
print(pay/num)
