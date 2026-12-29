"""Deterministic, mathematically verified synthetic puzzle generator for unseen-family generalization.

Generates 6 new logic & aptitude puzzle families NOT present in the 8 public training families:
  1. knights_knaves : Truth-tellers & liars deduction
  2. venn_sets      : 2-set & 3-set inclusion-exclusion word problems
  3. ranking_order  : Strict transitive ordering (height/score/weight)
  4. age_ratios     : Multi-person past/future age equations
  5. work_pipes     : Combined work-rate / pipes & cisterns problems
  6. logic_grid     : 3x3 attribute-matching elimination puzzles

All answers are verified by construction and follow the exact `ANSWER: <answer>` format
and `ANSWER_FORMAT_HINT` conventions of the official scorer.

Usage:
    python generate_synthetic_data.py --out synthetic_unseen.jsonl --per-family 400 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from fractions import Fraction
from math import gcd

NAMES = [
    "Aarav", "Bhavna", "Chirag", "Divya", "Esha", "Farhan", "Gaurav", "Harsh",
    "Ishaan", "Jaya", "Kavya", "Lakshmi", "Meera", "Neha", "Omkar", "Pooja",
    "Rahul", "Sneha", "Tarun", "Usha", "Varun", "Yash", "Zoya", "Rohan",
    "Ananya", "Kiran", "Nikhil", "Priya", "Siddharth", "Tanvi", "Vikram", "Ritu",
]


def gen_knights_knaves(rng: random.Random, idx: int) -> dict:
    p1, p2, p3 = rng.sample(NAMES, 3)
    # Assign roles: True = Knight (always tells truth), False = Knave (always lies)
    # Pattern A: 2-person or 3-person uniquely solvable puzzle
    variant = rng.choice([0, 1, 2])
    if variant == 0:
        # p1 says: "p2 is a knave." p2 says: "p1 and p3 are of the same type."
        # p3 says: "I am a knight, and p1 is a knave." -> Let's solve by brute force over 8 assignments
        # Pick statements that have a unique solution!
        templates = [
            (
                lambda a, b, c: (b is False),
                lambda a, b, c: (a == c),
                lambda a, b, c: (a is False and b is True),
                f'{p1} says: "{p2} is a knave." '
                f'{p2} says: "{p1} and {p3} are of the same type." '
                f'{p3} says: "{p1} is a knave and {p2} is a knight."',
            ),
            (
                lambda a, b, c: (b is True and c is False),
                lambda a, b, c: (a is False),
                lambda a, b, c: (b == c),
                f'{p1} says: "{p2} is a knight and {p3} is a knave." '
                f'{p2} says: "{p1} is a knave." '
                f'{p3} says: "{p2} and I are of the same type."',
            ),
            (
                lambda a, b, c: (a is False or b is True),
                lambda a, b, c: (c is False),
                lambda a, b, c: (a is True and b is False),
                f'{p1} says: "Either I am a knave or {p2} is a knight." '
                f'{p2} says: "{p3} is a knave." '
                f'{p3} says: "{p1} is a knight and {p2} is a knave."',
            ),
        ]
        f1, f2, f3, stmt_text = rng.choice(templates)
        sols = []
        for a in (False, True):
            for b in (False, True):
                for c in (False, True):
                    if (a == f1(a, b, c)) and (b == f2(a, b, c)) and (c == f3(a, b, c)):
                        sols.append((a, b, c))
        assert len(sols) == 1
        a, b, c = sols[0]
        target_idx = rng.choice([0, 1, 2])
        target_name = [p1, p2, p3][target_idx]
        target_role = "knight" if sols[0][target_idx] else "knave"
        q = (
            f"On an island, knights always tell the truth and knaves always lie. "
            f"Three inhabitants, {p1}, {p2}, and {p3}, make the following statements: "
            f"{stmt_text} Is {target_name} a knight or a knave? Answer with just the word."
        )
        r_str = lambda x: "knight" if x else "knave"
        sol = (
            f"Test consistency of truth-teller (knight) vs liar (knave) assignments for {p1}, {p2}, and {p3}.\n"
            f"Checking all cases shows the unique consistent assignment is:\n"
            f"- {p1}: {r_str(a)}\n"
            f"- {p2}: {r_str(b)}\n"
            f"- {p3}: {r_str(c)}\n"
            f"Verify: every knight's statement is true and every knave's statement is false.\n"
            f"Therefore, {target_name} is a {target_role}.\n"
            f"ANSWER: {target_role}"
        )
        return {
            "id": f"syn-kk-{idx:05d}",
            "family": "knights_knaves",
            "difficulty": 3,
            "answer_type": "word",
            "question": q,
            "answer": target_role,
            "solution": sol,
        }
    elif variant == 1:
        # Exactly one knight among 3, or exactly two knights
        knight_idx = rng.choice([0, 1, 2])
        people = [p1, p2, p3]
        knight = people[knight_idx]
        other1, other2 = [p for p in people if p != knight]
        # p_k says "other1 is a knave" (True), other1 says "other2 is a knight" (False), other2 says "knight is a knave" (False)
        stmts = [
            f'{knight} says: "{other1} is a knave."',
            f'{other1} says: "{other2} is a knight."',
            f'{other2} says: "{knight} is a knave."',
        ]
        rng.shuffle(stmts)
        q = (
            f"Among three friends, {p1}, {p2}, and {p3}, exactly one is a knight (always tells the truth) "
            f"and the other two are knaves (always lie). "
            f"{' '.join(stmts)} Who is the knight? Answer with just the name."
        )
        sol = (
            f"Exactly one of {p1}, {p2}, {p3} tells the truth.\n"
            f"- If {other1} were the knight, {other2} would also be a knight (contradiction, only one knight).\n"
            f"- If {other2} were the knight, {knight} is a knave, so {knight}'s claim '{other1} is a knave' is false, making {other1} a knight too (contradiction).\n"
            f"- If {knight} is the knight, {other1} is a knave (true), {other1}'s claim is false ({other2} is a knave), and {other2}'s claim is false ({knight} is a knight). Consistent!\n"
            f"ANSWER: {knight}"
        )
        return {
            "id": f"syn-kk-{idx:05d}",
            "family": "knights_knaves",
            "difficulty": 2,
            "answer_type": "name",
            "question": q,
            "answer": knight,
            "solution": sol,
        }
    else:
        # 2-person classic
        # p1 says: "At least one of us is a knave." -> p1 MUST be knight, p2 MUST be knave
        q = (
            f"Two islanders, {p1} and {p2}, are each either a knight (always tells the truth) "
            f"or a knave (always lies). {p1} says: \"At least one of us is a knave.\" "
            f"Who is the knight? Answer with just the name."
        )
        sol = (
            f"Suppose {p1} were a knave. Then the statement 'at least one of us is a knave' would be true, "
            f"contradicting that knaves lie.\n"
            f"Therefore {p1} must be a knight, so the statement is true, which means {p2} must be a knave.\n"
            f"ANSWER: {p1}"
        )
        return {
            "id": f"syn-kk-{idx:05d}",
            "family": "knights_knaves",
            "difficulty": 2,
            "answer_type": "name",
            "question": q,
            "answer": p1,
            "solution": sol,
        }


def gen_venn_sets(rng: random.Random, idx: int) -> dict:
    hobbies = rng.sample(
        ["Chess", "Music", "Coding", "Cricket", "Painting", "Debate", "Robotics", "Photography"], 3
    )
    if rng.random() < 0.55:
        # 2-set inclusion-exclusion
        only_a = rng.randint(8, 35)
        only_b = rng.randint(8, 35)
        both = rng.randint(5, 25)
        neither = rng.randint(0, 15)
        total = only_a + only_b + both + neither
        a_cnt = only_a + both
        b_cnt = only_b + both
        ask_type = rng.choice(["both", "only_a", "neither"])
        if ask_type == "both":
            q = (
                f"In a club of {total} students, {a_cnt} play {hobbies[0]}, {b_cnt} play {hobbies[1]}, "
                f"and {neither} do neither. How many students do both {hobbies[0]} and {hobbies[1]}? "
                f"Answer with just the integer."
            )
            sol = (
                f"Students doing at least one = {total} - {neither} = {total - neither}.\n"
                f"By inclusion-exclusion: |A union B| = |A| + |B| - |A intersect B|.\n"
                f"|A intersect B| = {a_cnt} + {b_cnt} - {total - neither} = {both}.\n"
                f"ANSWER: {both}"
            )
            ans = str(both)
        elif ask_type == "only_a":
            q = (
                f"In a group of {total} students, {a_cnt} like {hobbies[0]}, {b_cnt} like {hobbies[1]}, "
                f"and {neither} like neither. How many students like only {hobbies[0]}? "
                f"Answer with just the integer."
            )
            sol = (
                f"At least one = {total} - {neither} = {total - neither}.\n"
                f"Both = {a_cnt} + {b_cnt} - {total - neither} = {both}.\n"
                f"Only {hobbies[0]} = {a_cnt} - {both} = {only_a}.\n"
                f"ANSWER: {only_a}"
            )
            ans = str(only_a)
        else:
            q = (
                f"In a class of {total} students, {a_cnt} joined {hobbies[0]}, {b_cnt} joined {hobbies[1]}, "
                f"and {both} joined both. How many students joined neither? Answer with just the integer."
            )
            sol = (
                f"At least one = {a_cnt} + {b_cnt} - {both} = {a_cnt + b_cnt - both}.\n"
                f"Neither = {total} - {a_cnt + b_cnt - both} = {neither}.\n"
                f"ANSWER: {neither}"
            )
            ans = str(neither)
        diff = 2
    else:
        # 3-set inclusion-exclusion
        a_only = rng.randint(5, 20)
        b_only = rng.randint(5, 20)
        c_only = rng.randint(5, 20)
        ab_only = rng.randint(3, 12)
        bc_only = rng.randint(3, 12)
        ac_only = rng.randint(3, 12)
        abc = rng.randint(2, 10)
        neither = rng.randint(2, 12)
        A = a_only + ab_only + ac_only + abc
        B = b_only + ab_only + bc_only + abc
        C = c_only + bc_only + ac_only + abc
        AB = ab_only + abc
        BC = bc_only + abc
        AC = ac_only + abc
        union = A + B + C - AB - BC - AC + abc
        total = union + neither
        q = (
            f"A survey of {total} students found that {A} like {hobbies[0]}, {B} like {hobbies[1]}, "
            f"and {C} like {hobbies[2]}. Furthermore, {AB} like both {hobbies[0]} and {hobbies[1]}, "
            f"{BC} like both {hobbies[1]} and {hobbies[2]}, {AC} like both {hobbies[0]} and {hobbies[2]}, "
            f"and {abc} like all three. How many students like none of the three? Answer with just the integer."
        )
        sol = (
            f"By 3-set inclusion-exclusion:\n"
            f"|A U B U C| = {A} + {B} + {C} - {AB} - {BC} - {AC} + {abc} = {union}.\n"
            f"Students liking none = {total} - {union} = {neither}.\n"
            f"ANSWER: {neither}"
        )
        ans = str(neither)
        diff = 3
    return {
        "id": f"syn-venn-{idx:05d}",
        "family": "venn_sets",
        "difficulty": diff,
        "answer_type": "integer",
        "question": q,
        "answer": ans,
        "solution": sol,
    }


def gen_ranking_order(rng: random.Random, idx: int) -> dict:
    n = rng.choice([5, 6])
    people = rng.sample(NAMES, n)  # people[0] is highest, people[-1] is lowest
    attr, comp, superl_hi, superl_lo = rng.choice([
        ("height", "taller than", "tallest", "shortest"),
        ("exam score", "scored higher than", "highest scorer", "lowest scorer"),
        ("weight", "heavier than", "heaviest", "lightest"),
    ])
    # Adjacent chain + extra distractors, shuffled
    clues = [f"{people[i]} is {comp} {people[i+1]}." for i in range(n - 1)]
    if n >= 5:
        clues.append(f"{people[0]} is {comp} {people[2]}.")
    rng.shuffle(clues)
    pos = rng.choice([0, 1, n - 2, n - 1])
    pos_label = {
        0: f"the {superl_hi}",
        1: f"the second {superl_hi}",
        n - 2: f"the second {superl_lo}",
        n - 1: f"the {superl_lo}",
    }[pos]
    shuffled_names = people[:]
    rng.shuffle(shuffled_names)
    q = (
        f"Consider {n} friends: {', '.join(shuffled_names[:-1])} and {shuffled_names[-1]}, "
        f"all with distinct values of {attr}. "
        f"Clues: {' '.join(f'{i+1}. {c}' for i, c in enumerate(clues))} "
        f"Who is {pos_label}? Answer with just the name."
    )
    order_str = " > ".join(people)
    sol = (
        f"Combine the pairwise comparisons into a strict chain from highest to lowest:\n"
        f"{order_str}.\n"
        f"From this ordering, {pos_label} is {people[pos]}.\n"
        f"ANSWER: {people[pos]}"
    )
    return {
        "id": f"syn-rank-{idx:05d}",
        "family": "ranking_order",
        "difficulty": 2 if n == 5 else 3,
        "answer_type": "name",
        "question": q,
        "answer": people[pos],
        "solution": sol,
    }


def gen_age_ratios(rng: random.Random, idx: int) -> dict:
    p1, p2 = rng.sample(NAMES, 2)
    # Pick integer present ages a1, a2 via ratio k1:k2 now, and m years later ratio r1:r2
    # Simpler clean construction: choose a1, a2, past/future shift
    d = rng.randint(2, 6)
    r1 = rng.randint(2, 5)
    r2 = rng.randint(1, r1 - 1)
    if gcd(r1, r2) != 1:
        r1, r2 = r1 // gcd(r1, r2), r2 // gcd(r1, r2)
    if r1 == r2:
        r1 += 1
    a1 = r1 * d * 2
    a2 = r2 * d * 2
    shift = rng.randint(4, 12)
    # Express future ratio cleanly
    f1, f2 = a1 + shift, a2 + shift
    g = gcd(f1, f2)
    fr1, fr2 = f1 // g, f2 // g
    ask = rng.choice([p1, p2, "sum"])
    if ask == "sum":
        q = (
            f"The present ages of {p1} and {p2} are in the ratio {r1}:{r2}. "
            f"After {shift} years, the ratio of their ages will be {fr1}:{fr2}. "
            f"What is the sum of their present ages? Answer with just the integer."
        )
        ans = str(a1 + a2)
        end_line = f"Sum of present ages = {a1} + {a2} = {a1 + a2}."
    else:
        target_age = a1 if ask == p1 else a2
        q = (
            f"The present ages of {p1} and {p2} are in the ratio {r1}:{r2}. "
            f"After {shift} years, the ratio of their ages will be {fr1}:{fr2}. "
            f"What is {ask}'s present age in years? Answer with just the integer."
        )
        ans = str(target_age)
        end_line = f"Therefore {ask}'s present age is {target_age}."
    sol = (
        f"Let the present ages of {p1} and {p2} be {r1}x and {r2}x.\n"
        f"After {shift} years: ({r1}x + {shift}) / ({r2}x + {shift}) = {fr1} / {fr2}.\n"
        f"Cross-multiplying: {fr2}({r1}x + {shift}) = {fr1}({r2}x + {shift}).\n"
        f"Solving gives x = {a1 // r1}, so {p1} = {a1} and {p2} = {a2}.\n"
        f"{end_line}\n"
        f"ANSWER: {ans}"
    )
    return {
        "id": f"syn-age-{idx:05d}",
        "family": "age_ratios",
        "difficulty": 2,
        "answer_type": "integer",
        "question": q,
        "answer": ans,
        "solution": sol,
    }


def gen_work_pipes(rng: random.Random, idx: int) -> dict:
    p1, p2 = rng.sample(NAMES, 2)
    a = rng.choice([6, 8, 10, 12, 15, 18, 20, 24, 30])
    b = rng.choice([6, 8, 10, 12, 15, 18, 20, 24, 30])
    if rng.random() < 0.5:
        # Both work together for t days, then p1 leaves; how many more days for p2?
        # Choose clean fraction
        rate = Fraction(1, a) + Fraction(1, b)
        total_time = Fraction(1, 1) / rate
        val = round(float(total_time), 2)
        ans_str = f"{val:.2f}".rstrip("0").rstrip(".")
        q = (
            f"{p1} can complete a task alone in {a} hours, and {p2} can complete the same task alone in {b} hours. "
            f"Working together at their constant rates, how many hours will they take to complete the task? "
            f"Answer with just the number, rounded to 2 decimal places if needed."
        )
        sol = (
            f"{p1}'s rate = 1/{a} task/hour; {p2}'s rate = 1/{b} task/hour.\n"
            f"Combined rate = 1/{a} + 1/{b} = {rate.numerator}/{rate.denominator} task/hour.\n"
            f"Time = {rate.denominator}/{rate.numerator} = {ans_str} hours.\n"
            f"ANSWER: {ans_str}"
        )
        return {
            "id": f"syn-work-{idx:05d}",
            "family": "work_pipes",
            "difficulty": 2,
            "answer_type": "decimal",
            "question": q,
            "answer": ans_str,
            "solution": sol,
        }
    else:
        # Pipe A fills in a hours, Pipe B empties in b hours (b > a)
        if b <= a:
            a, b = min(a, b), max(a, b) + 6
        rate = Fraction(1, a) - Fraction(1, b)
        total_time = Fraction(1, 1) / rate
        val = round(float(total_time), 2)
        ans_str = f"{val:.2f}".rstrip("0").rstrip(".")
        q = (
            f"Pipe A can fill an empty tank in {a} hours, while Pipe B can empty the full tank in {b} hours. "
            f"If both pipes are opened together when the tank is empty, in how many hours will the tank be completely full? "
            f"Answer with just the number, rounded to 2 decimal places if needed."
        )
        sol = (
            f"Net fill rate = 1/{a} - 1/{b} = {rate.numerator}/{rate.denominator} tank/hour.\n"
            f"Time to fill = {rate.denominator}/{rate.numerator} = {ans_str} hours.\n"
            f"ANSWER: {ans_str}"
        )
        return {
            "id": f"syn-work-{idx:05d}",
            "family": "work_pipes",
            "difficulty": 3,
            "answer_type": "decimal",
            "question": q,
            "answer": ans_str,
            "solution": sol,
        }


def gen_logic_grid(rng: random.Random, idx: int) -> dict:
    people = rng.sample(NAMES, 3)
    colors = rng.sample(["Red", "Blue", "Green", "Yellow", "Purple", "Orange"], 3)
    pets = rng.sample(["Dog", "Cat", "Parrot", "Rabbit", "Turtle", "Hamster"], 3)
    # True mapping: people[i] <-> colors[i] <-> pets[i]
    # Clues that uniquely determine the 3x3 bijection
    clues = [
        f"{people[0]} owns the {pets[0]}.",
        f"The person who likes {colors[1]} owns the {pets[1]}.",
        f"{people[2]} does not like {colors[1]} and does not like {colors[0]}.",
        f"{people[0]} does not like {colors[2]}.",
    ]
    rng.shuffle(clues)
    p_shuf = people[:]
    c_shuf = colors[:]
    t_shuf = pets[:]
    rng.shuffle(p_shuf)
    rng.shuffle(c_shuf)
    rng.shuffle(t_shuf)
    ask_idx = rng.choice([0, 1, 2])
    q = (
        f"Three friends, {', '.join(p_shuf[:-1])} and {p_shuf[-1]}, each have a different favorite color "
        f"({', '.join(c_shuf)}) and a different pet ({', '.join(t_shuf)}). "
        f"Clues: {' '.join(f'{i+1}. {c}' for i, c in enumerate(clues))} "
        f"Which pet does {people[ask_idx]} own? Answer with just the word."
    )
    sol = (
        f"Deduce colors first: {people[2]} does not like {colors[0]} or {colors[1]}, so {people[2]} likes {colors[2]}.\n"
        f"Since {people[0]} owns the {pets[0]} and the person liking {colors[1]} owns the {pets[1]}, "
        f"{people[0]} cannot like {colors[1]}, so {people[0]} likes {colors[0]} and {people[1]} likes {colors[1]}.\n"
        f"Therefore pets are: {people[0]} -> {pets[0]}, {people[1]} -> {pets[1]}, {people[2]} -> {pets[2]}.\n"
        f"{people[ask_idx]} owns the {pets[ask_idx]}.\n"
        f"ANSWER: {pets[ask_idx]}"
    )
    return {
        "id": f"syn-grid-{idx:05d}",
        "family": "logic_grid",
        "difficulty": 3,
        "answer_type": "word",
        "question": q,
        "answer": pets[ask_idx],
        "solution": sol,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    generators = [
        gen_knights_knaves,
        gen_venn_sets,
        gen_ranking_order,
        gen_age_ratios,
        gen_work_pipes,
        gen_logic_grid,
    ]
    rows = []
    for gen in generators:
        for i in range(args.per_family):
            rows.append(gen(rng, i))
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} verified synthetic puzzles across {len(generators)} new families to {args.out}")


if __name__ == "__main__":
    main()
