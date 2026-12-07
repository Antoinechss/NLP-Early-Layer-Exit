from sympy import divisors
import random


MAX_VALUE = 99

def divisors(n):
    """Returns list of non trivial divisors of an integer"""
    return [d for d in range(2, n) if n % d == 0]

def valid_operations(current: int) -> list[str]:
    ops = []
    if current < MAX_VALUE:
        ops.append("add")
    if current > 1:
        ops.append("subtract")
    if current * 2 <= MAX_VALUE:
        ops.append("multiply")
    if divisors(current):
        ops.append("divide")
    return ops

def generate_problem(num_steps: int, rng: random.Random):
    current = rng.randint(2, 20)
    instructions = f"Start with {current}."

    for _ in range(num_steps):
        operation = rng.choice(valid_operations(current))

        if operation == "add":
            n = rng.randint(1, min(20, MAX_VALUE - current))
            current += n
            instructions += f" Add {n}."
        elif operation == "subtract":
            n = rng.randint(1, min(20, current - 1))
            current -= n
            instructions += f" Subtract {n}."
        elif operation == "multiply":
            n = rng.randint(2, MAX_VALUE // current)
            current *= n
            instructions += f" Multiply by {n}."
        elif operation == "divide":
            n = rng.choice(divisors(current))
            current //= n
            instructions += f" Divide by {n}."

    return instructions, current
