import pandas as pd
from generator import generate_problem
import random 
rng = random.Random(42)

MAX_STEPS = 10
NUM_PROBLEMS_PER_STEP = 200

rows = []

for k in range(1, MAX_STEPS+1):
    for _ in range(NUM_PROBLEMS_PER_STEP): 
        instructions, answer = generate_problem(num_steps=k, rng=rng)
        rows.append({'num_steps': k, 'instructions': instructions, 'answer': answer})

df = pd.DataFrame(rows)
df.insert(0, "id", range(len(df)))
df.to_csv('arithmetic_problems_data.csv', index=False)

