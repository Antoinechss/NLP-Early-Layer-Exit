import random
import string

# 1. -------- Arithmetic --------

OPERATIONS = ["add", "subtract", "multiply", "divide"]


def generate_arithmetic(
    num_steps: int, rng: random.Random, max_value: int = 99
) -> tuple[str, int]:
    """Generates multi-step arithmetic problem with an exact integer answer.
    Operations +, -, x, / (exact division only)
    Every intermediate value stays in [1, max_value]
    """
    templates = {
        "add": " Add {}.",
        "subtract": " Subtract {}.",
        "multiply": " Multiply by {}.",
        "divide": " Divide by {}.",
    }

    while True:
        ops = [rng.choice(OPERATIONS) for _ in range(num_steps)]
        current = rng.randint(2, 20)
        question = f"Start with {current}."

        for op in ops:
            if op == "add":
                options = list(range(1, max_value - current + 1))
            elif op == "subtract":
                options = list(range(1, current))
            elif op == "multiply":
                options = list(range(2, max_value // current + 1))
            else:
                options = [d for d in range(2, current) if current % d == 0]

            if not options:
                break
            n = rng.choice(options)
            current = {
                "add": current + n,
                "subtract": current - n,
                "multiply": current * n,
                "divide": current // n,
            }[op]
            question += templates[op].format(n)
        else:
            return question, current


# 2. -------- Chaining --------

def generate_chain(num_hops, rng):
    """Generate random transitive chain of equalities"""

    # Generate random sequence of letters (different within two chains)
    letters = rng.sample(string.ascii_lowercase, 2 * (num_hops + 1))
    mid = len(letters) // 2
    main_letters = letters[:mid]
    distractor_letters = letters[mid:]

    # Generate two random values
    main_value, distractor_value = rng.sample(range(1, 100), 2)

    # Build the two chains as lists for alternation
    main_chain, distractor_chain = [main_letters[0] + "=" + str(main_value)], [
        distractor_letters[0] + "=" + str(distractor_value)
    ]
    for i in range(num_hops):
        main_chain.append(main_letters[i + 1] + "=" + main_letters[i])
        distractor_chain.append(distractor_letters[i + 1] + "=" + distractor_letters[i])

    # Build a random merge of the two chains
    main_pt = 0
    distraction_pt = 0
    chain = []
    while (main_pt <= num_hops) and (distraction_pt <= num_hops):
        choice = rng.choice(["m", "d"])
        if choice == "m":
            chain.append(main_chain[main_pt])
            main_pt += 1
        elif choice == "d":
            chain.append(distractor_chain[distraction_pt])
            distraction_pt += 1
    if main_pt == num_hops + 1:
        while distraction_pt != num_hops + 1:
            chain.append(distractor_chain[distraction_pt])
            distraction_pt += 1
    if distraction_pt == num_hops + 1:
        while main_pt != num_hops + 1:
            chain.append(main_chain[main_pt])
            main_pt += 1

    # Build formatted question
    string_chain = ", ".join(chain)
    question = f"""{string_chain}. What is {main_letters[-1]}?"""

    return question, main_value, distractor_value


# 3. ------ Comparaison ------

DISTANCES = {1: [1, 1], 2: [2, 9], 3: [10, 19], 4: [20, 49], 5: [50, 89]}


def generate_comparaison(level, rng):
    """Generates 5 levels of comparaison problems"""
    d = rng.randint(DISTANCES[level][0], DISTANCES[level][-1])
    a = rng.randint(10, 99 - d)
    b = a + d
    first, second = rng.sample([a, b], 2)
    question = f"Which is larger, {first} or {second} ?"
    answer = b
    wrong = a
    return question, answer, wrong


# 4. ------ Equations ------

def generate_equation(level, rng):
    """Generates 5 levels of random linear equations of degree 1
    Level 1: x + a = b
    Level 2: ax = b
    Level 3: ax + b = c
    Level 4: a(x + b) = c
    Level 5: ax + b = cx + d
    """
    x = rng.randint(2, 30)
    if level == 1:
        a = rng.randint(1, 50)
        equation = f"x + {a} = {x + a}"
    elif level == 2:
        a = rng.randint(2, 9)
        equation = f"{a}x = {a * x}"
    elif level == 3:
        a, b = rng.randint(2, 9), rng.randint(1, 50)
        equation = f"{a}x + {b} = {a * x + b}"
    elif level == 4:
        a, b = rng.randint(2, 9), rng.randint(1, 50)
        equation = f"{a}(x + {b}) = {a * (x + b)}"
    else:
        c = rng.randint(2, 8)
        a = rng.randint(c + 1, 9)
        b = rng.randint(1, 50)
        equation = f"{a}x + {b} = {c}x + {(a - c) * x + b}"
    return equation, x


