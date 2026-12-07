import random

"""
Generates multi-step arithmetic problems (str) with their integer answer.
Operations: add, subtract, multiply, divide (exact division only).
All intermediate values stay in [1, MAX_VALUE].
The operation sequence is drawn first (balanced), then operands are chosen;
if a step is impossible, the whole problem is rejected and redrawn.
"""

MAX_VALUE = 99
OPERATIONS = ["add", "subtract", "multiply", "divide"]

TEMPLATES = {
    "add": " Add {}.",
    "subtract": " Subtract {}.",
    "multiply": " Multiply by {}.",
    "divide": " Divide by {}.",
}


def divisors(n: int) -> list[int]:
    """Non-trivial divisors of n (excludes 1 and n)."""
    return [d for d in range(2, n) if n % d == 0]


def candidates(current: int, operation: str) -> list[int] | None:
    """Valid operands for this step, or None if the step is impossible."""
    if operation == "add":
        low, high = 1, MAX_VALUE - current
    elif operation == "subtract":
        low, high = 1, current - 1
    elif operation == "multiply":
        low, high = 2, MAX_VALUE // current
    elif operation == "divide":
        return divisors(current) or None
    return list(range(low, high + 1)) if low <= high else None


def apply(current: int, operation: str, n: int) -> int:
    if operation == "add":
        return current + n
    if operation == "subtract":
        return current - n
    if operation == "multiply":
        return current * n
    return current // n


def try_generate(num_steps: int, rng: random.Random) -> tuple[str, int] | None:
    """One attempt. Returns None if any step is impossible."""
    ops = [rng.choice(OPERATIONS) for _ in range(num_steps)]
    current = rng.randint(2, 20)
    instructions = f"Start with {current}."

    for op in ops:
        options = candidates(current, op)
        if options is None:
            return None
        n = rng.choice(options)
        current = apply(current, op, n)
        instructions += TEMPLATES[op].format(n)

    return instructions, current


def generate_problem(num_steps: int, rng: random.Random, max_tries: int = 10_000) -> tuple[str, int]:
    """Rejection sampling: retry until every step is valid."""
    for _ in range(max_tries):
        result = try_generate(num_steps, rng)
        if result is not None:
            return result
    raise RuntimeError(f"No valid problem found for k={num_steps}")