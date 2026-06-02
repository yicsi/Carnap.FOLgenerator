from __future__ import annotations

import argparse
import itertools
import re
import sys
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, order=True)
class Formula:
    op: str
    args: tuple["Formula", ...] = ()
    name: str = ""
    terms: tuple[str, ...] = ()
    var: str = ""

    def atoms(self) -> set[str]:
        if self.op == "atom":
            return {self.name}
        if self.op in {"pred", "eq", "forall", "exists"}:
            return set()
        out: set[str] = set()
        for arg in self.args:
            out.update(arg.atoms())
        return out

    def eval(self, env: dict[str, bool]) -> bool:
        if self.op == "atom":
            return env[self.name]
        if self.op in {"pred", "eq", "forall", "exists"}:
            raise ValueError("truth-table evaluation is only available for propositional formulas")
        if self.op == "bottom":
            return False
        if self.op == "not":
            return not self.args[0].eval(env)
        if self.op == "and":
            return self.args[0].eval(env) and self.args[1].eval(env)
        if self.op == "or":
            return self.args[0].eval(env) or self.args[1].eval(env)
        if self.op == "imp":
            return (not self.args[0].eval(env)) or self.args[1].eval(env)
        if self.op == "iff":
            return self.args[0].eval(env) == self.args[1].eval(env)
        raise ValueError(f"unknown operator {self.op}")

    def __str__(self) -> str:
        return format_formula(self)


def Atom(name: str) -> Formula:
    return Formula("atom", name=name)


def Pred(name: str, terms: Iterable[str]) -> Formula:
    return Formula("pred", name=name, terms=tuple(terms))


BOTTOM = Formula("bottom")


TOKEN_RE = re.compile(
    r"\s*(<->|<=>|->|=>|/\\|\\/|_\|_|!\?|[()&,=|~\-∧∨→↔¬]|"
    r"\b(?:and|or|not)\b|[∀∃@]|[A-Za-z][A-Za-z0-9_]*|.)"
)


class Parser:
    def __init__(self, text: str):
        text = re.sub(r"([∀∃])\s*([a-z])", r"\1 \2 ", text)
        previous = None
        while previous != text:
            previous = text
            text = re.sub(r"\bE\s*([wxyz])", r"∃ \1 ", text)
            text = re.sub(r"\bA\s*([wxyz])", r"∀ \1 ", text)
        self.tokens = [m.group(1) for m in TOKEN_RE.finditer(text) if m.group(1).strip()]
        self.i = 0

    def parse(self) -> Formula:
        result = self.parse_iff()
        if self.i != len(self.tokens):
            raise ValueError(f"unexpected token {self.tokens[self.i]!r}")
        return result

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self) -> str:
        token = self.peek()
        if token is None:
            raise ValueError("unexpected end of formula")
        self.i += 1
        return token

    def parse_iff(self) -> Formula:
        left = self.parse_imp()
        while self.peek() in {"<->", "<=>", "↔"}:
            self.take()
            left = Formula("iff", (left, self.parse_imp()))
        return left

    def parse_imp(self) -> Formula:
        left = self.parse_or()
        if self.peek() in {"->", "=>", "→"}:
            self.take()
            return Formula("imp", (left, self.parse_imp()))
        return left

    def parse_or(self) -> Formula:
        left = self.parse_and()
        while self.peek() in {"\\/", "|", "or", "∨"}:
            self.take()
            left = Formula("or", (left, self.parse_and()))
        return left

    def parse_and(self) -> Formula:
        left = self.parse_not()
        while self.peek() in {"/\\", "&", "and", "∧"}:
            self.take()
            left = Formula("and", (left, self.parse_not()))
        return left

    def parse_not(self) -> Formula:
        if self.peek() in {"~", "-", "not", "¬"}:
            self.take()
            return Formula("not", (self.parse_not(),))
        if self.peek() in {"∀", "@"}:
            self.take()
            var = self.take_var()
            return Formula("forall", (self.parse_not(),), var=var)
        if self.peek() in {"∃"}:
            self.take()
            var = self.take_var()
            return Formula("exists", (self.parse_not(),), var=var)
        return self.parse_atom()

    def take_var(self) -> str:
        token = self.take()
        if re.fullmatch(r"[a-z][A-Za-z0-9_]*", token):
            return token
        raise ValueError(f"expected variable after quantifier, got {token!r}")

    def parse_atom(self) -> Formula:
        token = self.take()
        if token == "(":
            inner = self.parse_iff()
            if self.take() != ")":
                raise ValueError("missing closing parenthesis")
            return inner
        if token in {"_|_", "!?", "_"}:
            return BOTTOM
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", token):
            if self.peek() == "=":
                self.take()
                right = self.take()
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", right):
                    raise ValueError(f"expected term after equality, got {right!r}")
                return Formula("eq", name="=", terms=(token, right))
            if self.peek() == "(":
                self.take()
                terms = []
                while True:
                    term = self.take()
                    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", term):
                        raise ValueError(f"expected term, got {term!r}")
                    terms.append(term)
                    if self.peek() == ",":
                        self.take()
                        continue
                    if self.take() != ")":
                        raise ValueError("missing closing parenthesis in predicate")
                    break
                return Pred(token, terms)
            return Atom(token)
        raise ValueError(f"unexpected token {token!r}")


def parse_formula(text: str) -> Formula:
    return Parser(text).parse()


def format_formula(f: Formula, parent_prec: int = 0, ascii_only: bool = False) -> str:
    prec = {
        "iff": 1,
        "imp": 2,
        "or": 3,
        "and": 4,
        "forall": 5,
        "exists": 5,
        "not": 6,
        "atom": 7,
        "pred": 7,
        "eq": 7,
        "bottom": 7,
    }[f.op]
    if f.op == "atom":
        text = f.name
    elif f.op == "pred":
        text = f"{f.name}({','.join(f.terms)})"
    elif f.op == "eq":
        text = f"{f.terms[0]}={f.terms[1]}"
    elif f.op == "bottom":
        text = "_|_"
    elif f.op == "forall":
        quant = "A" if ascii_only else "∀"
        text = f"{quant}{f.var}{format_formula(f.args[0], prec, ascii_only)}"
    elif f.op == "exists":
        quant = "E" if ascii_only else "∃"
        text = f"{quant}{f.var}{format_formula(f.args[0], prec, ascii_only)}"
    elif f.op == "not":
        child_parent_prec = 0 if ascii_only and f.args[0].op in {"forall", "exists"} else prec
        text = "~" + format_formula(f.args[0], child_parent_prec, ascii_only)
    else:
        symbol = {"and": "/\\", "or": "\\/", "imp": "->", "iff": "<->"}[f.op]
        right_parent_prec = prec - 1 if f.op == "imp" else prec
        left = format_formula(f.args[0], prec, ascii_only)
        right = format_formula(f.args[1], right_parent_prec, ascii_only)
        if f.op in {"imp", "iff"}:
            if f.args[0].op in {"and", "or", "imp", "iff"}:
                left = f"({format_formula(f.args[0], 0, ascii_only)})"
            if f.args[1].op in {"and", "or", "imp", "iff"}:
                right = f"({format_formula(f.args[1], 0, ascii_only)})"
        if f.op in {"and", "or"}:
            if f.args[0].op in {"imp", "iff"}:
                left = f"({format_formula(f.args[0], 0, ascii_only)})"
            if f.args[1].op in {"imp", "iff"}:
                right = f"({format_formula(f.args[1], 0, ascii_only)})"
        text = f"{left} {symbol} {right}"
    return f"({text})" if prec < parent_prec else text


def has_fol(f: Formula) -> bool:
    if f.op in {"pred", "eq", "forall", "exists"}:
        return True
    return any(has_fol(arg) for arg in f.args)


def substitute(f: Formula, var: str, term: str) -> Formula:
    if f.op == "pred":
        return Pred(f.name, [term if t == var else t for t in f.terms])
    if f.op == "eq":
        return Formula("eq", name="=", terms=tuple(term if t == var else t for t in f.terms))
    if f.op in {"atom", "bottom"}:
        return f
    if f.op in {"forall", "exists"} and f.var == var:
        return f
    if f.op in {"forall", "exists"}:
        return Formula(f.op, (substitute(f.args[0], var, term),), var=f.var)
    return Formula(f.op, tuple(substitute(arg, var, term) for arg in f.args), name=f.name)


def replace_term(f: Formula, old: str, new: str) -> Formula:
    if f.op == "pred":
        return Pred(f.name, [new if t == old else t for t in f.terms])
    if f.op == "eq":
        return Formula("eq", name="=", terms=tuple(new if t == old else t for t in f.terms))
    if f.op in {"atom", "bottom"}:
        return f
    if f.op in {"forall", "exists"}:
        return Formula(f.op, (replace_term(f.args[0], old, new),), var=f.var)
    return Formula(f.op, tuple(replace_term(arg, old, new) for arg in f.args), name=f.name)


def terms_in(f: Formula) -> set[str]:
    if f.op == "pred":
        return set(f.terms)
    if f.op == "eq":
        return set(f.terms)
    out: set[str] = set()
    for arg in f.args:
        out.update(terms_in(arg))
    return out


def constants_from_formulas(formulas: Iterable[Formula]) -> list[str]:
    variables = {"w", "x", "y", "z"}
    return sorted(t for f in formulas for t in terms_in(f) if t not in variables)


def fresh_constant(formulas: Iterable[Formula]) -> str:
    used = set(constants_from_formulas(formulas))
    for name in "abcdefghijklmnopqrstuv":
        if name not in used:
            return name
    return "a"


@dataclass
class Line:
    number: int
    indent: int
    formula: Formula
    rule: str
    refs: tuple[str, ...] = ()
    separator_before: bool = False

    def render(self, ascii_only: bool = False) -> str:
        suffix = f" {' '.join(self.refs)}" if self.refs else ""
        return f"{'    ' * self.indent}{format_formula(self.formula, ascii_only=ascii_only)}:{self.rule}{suffix}"

    def render_guide(self, ascii_only: bool = False) -> str:
        visible_indent = "·" * (self.indent * 4)
        suffix = f" {' '.join(self.refs)}" if self.refs else ""
        formula = format_formula(self.formula, ascii_only=ascii_only)
        return (
            f"{self.number:>2}. indent={self.indent} "
            f"{visible_indent}{formula}:{self.rule}{suffix}"
        )


class ProofFailure(Exception):
    pass


class Builder:
    def __init__(self) -> None:
        self.lines: list[Line] = []

    def add(
        self,
        formula: Formula,
        rule: str,
        refs: Iterable[str] = (),
        indent: int = 0,
        separator_before: bool = False,
    ) -> int:
        number = len(self.lines) + 1
        self.lines.append(Line(number, indent, formula, rule, tuple(refs), separator_before))
        return number

    def mark(self) -> int:
        return len(self.lines)

    def rewind(self, mark: int) -> None:
        del self.lines[mark:]


class Solver:
    def __init__(self, max_depth: int = 9):
        self.max_depth = max_depth
        self.builder = Builder()

    def solve(self, premises: list[Formula], conclusion: Formula) -> list[Line]:
        context: dict[Formula, int] = {}
        for premise in premises:
            context[premise] = self.builder.add(premise, "PR")
        self.prove(conclusion, context, indent=0, depth=self.max_depth, trail=set())
        return self.builder.lines

    def prove(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
        depth: int,
        trail: set[tuple[Formula, tuple[Formula, ...]]],
    ) -> int:
        if depth <= 0:
            raise ProofFailure(f"depth limit while proving {goal}")

        key = (goal, tuple(sorted(context)))
        if key in trail:
            raise ProofFailure(f"cycle while proving {goal}")
        trail = set(trail)
        trail.add(key)

        if goal in context:
            return self.builder.add(goal, "R", [str(context[goal])], indent)

        if BOTTOM in context and goal != BOTTOM:
            return self.builder.add(goal, "X", [str(context[BOTTOM])], indent)

        if goal.op == "eq" and goal.terms[0] == goal.terms[1]:
            return self.builder.add(goal, "=I", indent=indent)

        excluded_counterexample = self.try_from_not_exists_negation(goal, context, indent)
        if excluded_counterexample is not None:
            return excluded_counterexample

        if goal.op == "not" and goal.args[0].op == "forall":
            strategies = (self.try_intro, self.try_elim)
        elif goal.op in {"atom", "pred", "not", "bottom"}:
            strategies = (self.try_elim, self.try_intro)
        else:
            strategies = (self.try_intro, self.try_elim)
        for strategy in strategies:
            mark = self.builder.mark()
            try:
                return strategy(goal, context, indent, depth, trail)
            except ProofFailure:
                self.builder.rewind(mark)

        raise ProofFailure(f"could not prove {goal}")

    def try_intro(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
        depth: int,
        trail: set[tuple[Formula, tuple[Formula, ...]]],
    ) -> int:
        if goal.op == "and":
            left = self.prove(goal.args[0], context, indent, depth - 1, trail)
            right = self.prove(goal.args[1], context, indent, depth - 1, trail)
            return self.builder.add(goal, "/\\I", [str(left), str(right)], indent)

        if goal.op == "imp":
            special = self.try_forall_neg_imp_to_forall_or(goal, context, indent)
            if special is not None:
                return special
            start = self.builder.add(goal.args[0], "AS", indent=indent + 1)
            sub_context = dict(context)
            sub_context[goal.args[0]] = start
            end = self.prove(goal.args[1], sub_context, indent + 1, depth - 1, trail)
            return self.builder.add(goal, "->I", [f"{start}-{end}"], indent)

        if goal.op == "not":
            special = self.try_quantifier_negation(goal, context, indent, depth, trail)
            if special is not None:
                return special
            start = self.builder.add(goal.args[0], "AS", indent=indent + 1)
            sub_context = dict(context)
            sub_context[goal.args[0]] = start
            end = self.prove(BOTTOM, sub_context, indent + 1, depth - 1, trail)
            return self.builder.add(goal, "~I", [f"{start}-{end}"], indent)

        if goal.op == "iff":
            left_start = self.builder.add(goal.args[0], "AS", indent=indent + 1)
            left_context = dict(context)
            left_context[goal.args[0]] = left_start
            left_end = self.prove(goal.args[1], left_context, indent + 1, depth - 1, trail)

            right_start = self.builder.add(goal.args[1], "AS", indent=indent + 1, separator_before=True)
            right_context = dict(context)
            right_context[goal.args[1]] = right_start
            right_end = self.prove(goal.args[0], right_context, indent + 1, depth - 1, trail)

            return self.builder.add(goal, "<->I", [f"{left_start}-{left_end}", f"{right_start}-{right_end}"], indent)

        if goal.op == "or":
            special = self.try_forall_or_to_or_forall(goal, context, indent)
            if special is not None:
                return special
            for side in (0, 1):
                mark = self.builder.mark()
                try:
                    line = self.prove(goal.args[side], context, indent, depth - 1, trail)
                    return self.builder.add(goal, "\\/I", [str(line)], indent)
                except ProofFailure:
                    self.builder.rewind(mark)

        if goal.op == "exists":
            special = self.try_at_least_one_plus_unique_to_exactly_one(goal, context, indent)
            if special is not None:
                return special
            special = self.try_total_relation_no_outgoing_to_incoming_exists(goal, context, indent)
            if special is not None:
                return special
            special = self.try_unique_biconditional_to_conjunction(goal, context, indent)
            if special is not None:
                return special
            special = self.try_unique_conjunction_to_biconditional(goal, context, indent)
            if special is not None:
                return special
            special = self.try_exists_imp_from_imp_exists(goal, context, indent)
            if special is not None:
                return special
            special = self.try_exists_from_not_forall_or(goal, context, indent)
            if special is not None:
                return special
            special = self.try_exists_disjunction_intro(goal, context, indent, depth, trail)
            if special is not None:
                return special
            for term in constants_from_formulas(list(context) + [goal]) or ["a"]:
                instance = substitute(goal.args[0], goal.var, term)
                mark = self.builder.mark()
                try:
                    line = self.prove(instance, context, indent, depth - 1, trail)
                    return self.builder.add(goal, "∃I", [str(line)], indent)
                except ProofFailure:
                    self.builder.rewind(mark)

        if goal.op == "forall":
            special = self.try_exists_relation_to_forall_imp_exists(goal, context, indent)
            if special is not None:
                return special
            special = self.try_forall_not_from_not_exists(goal, context, indent)
            if special is not None:
                return special
            witness = fresh_constant(list(context) + [goal])
            instance = substitute(goal.args[0], goal.var, witness)
            line = self.prove(instance, context, indent, depth - 1, trail)
            return self.builder.add(goal, "∀I", [str(line)], indent)

        raise ProofFailure()

    def try_at_least_one_plus_unique_to_exactly_one(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        if goal.args[0].op != "and":
            return None

        hero_const = fresh_constant(list(context) + [goal])
        arbitrary_const = fresh_constant(list(context) + [goal, Pred("_", [hero_const])])
        goal_body = substitute(goal.args[0], goal.var, hero_const)
        if goal_body.op != "and":
            return None
        p_hero, universal = goal_body.args
        if universal.op != "forall" or universal.args[0].op != "imp":
            return None
        universal_instance = substitute(universal.args[0], universal.var, arbitrary_const)
        if universal_instance.op != "imp":
            return None
        p_arbitrary, target_eq = universal_instance.args
        if target_eq.op != "eq":
            return None

        existence_line: tuple[Formula, int] | None = None
        unique_line: tuple[Formula, int] | None = None
        for formula, line in list(context.items()):
            if formula.op == "exists":
                if substitute(formula.args[0], formula.var, hero_const) == p_hero:
                    existence_line = (formula, line)
            if formula.op == "forall":
                outer = substitute(formula.args[0], formula.var, hero_const)
                if outer.op == "forall":
                    unique_instance = substitute(outer.args[0], outer.var, arbitrary_const)
                    if unique_instance.op == "imp" and unique_instance.args[1] == target_eq:
                        antecedent = unique_instance.args[0]
                        if antecedent.op == "and" and antecedent.args == (p_hero, p_arbitrary):
                            unique_line = (formula, line)

        if existence_line is None or unique_line is None:
            return None

        existence_formula, existence_ref = existence_line
        unique_formula, unique_ref = unique_line
        witness_start = self.builder.add(p_hero, "AS", indent=indent + 1)
        assume_p = self.builder.add(p_arbitrary, "AS", indent=indent + 2)
        conj_ant = self.builder.add(Formula("and", (p_hero, p_arbitrary)), "/\\I", [str(witness_start), str(assume_p)], indent + 2)
        outer_forall = substitute(unique_formula.args[0], unique_formula.var, hero_const)
        outer_line = self.builder.add(outer_forall, "∀E", [str(unique_ref)], indent + 2)
        unique_imp = substitute(outer_forall.args[0], outer_forall.var, arbitrary_const)
        imp_line = self.builder.add(unique_imp, "∀E", [str(outer_line)], indent + 2)
        eq_line = self.builder.add(target_eq, "->E", [str(imp_line), str(conj_ant)], indent + 2)
        imp_done = self.builder.add(universal_instance, "->I", [f"{assume_p}-{eq_line}"], indent + 1)
        forall_done = self.builder.add(universal, "∀I", [str(imp_done)], indent + 1)
        exact_body = self.builder.add(goal_body, "/\\I", [str(witness_start), str(forall_done)], indent + 1)
        exists_goal = self.builder.add(goal, "∃I", [str(exact_body)], indent + 1)
        return self.builder.add(goal, "∃E", [str(existence_ref), f"{witness_start}-{exists_goal}"], indent)

    def try_total_relation_no_outgoing_to_incoming_exists(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        if goal.args[0].op != "pred" or len(goal.args[0].terms) != 2:
            return None

        relation = goal.args[0].name
        target = goal.args[0].terms[1]
        witness = fresh_constant(list(context) + [goal])
        goal_instance = substitute(goal.args[0], goal.var, witness)
        if goal_instance != Pred(relation, [witness, target]):
            return None

        for total_formula, total_line in list(context.items()):
            if total_formula.op != "forall":
                continue
            total_instance = substitute(total_formula.args[0], total_formula.var, target)
            if total_instance.op != "exists":
                continue
            disjunction = substitute(total_instance.args[0], total_instance.var, witness)
            if disjunction.op != "or":
                continue
            left, right = disjunction.args
            if left != Pred(relation, [target, witness]) or right != goal_instance:
                continue

            for no_out_formula, no_out_line in list(context.items()):
                if no_out_formula.op != "forall":
                    continue
                neg_left = substitute(no_out_formula.args[0], no_out_formula.var, witness)
                if neg_left != Formula("not", (left,)):
                    continue

                exists_line = self.builder.add(total_instance, "∀E", [str(total_line)], indent)
                witness_start = self.builder.add(disjunction, "AS", indent=indent + 1)

                left_start = self.builder.add(left, "AS", indent=indent + 2)
                neg_line = self.builder.add(neg_left, "∀E", [str(no_out_line)], indent + 2)
                bottom = self.builder.add(BOTTOM, "~E", [str(left_start), str(neg_line)], indent + 2)
                left_goal = self.builder.add(goal, "X", [str(bottom)], indent + 2)

                right_start = self.builder.add(right, "AS", indent=indent + 2, separator_before=True)
                right_goal = self.builder.add(goal, "∃I", [str(right_start)], indent + 2)

                disj_done = self.builder.add(
                    goal,
                    "\\/E",
                    [str(witness_start), f"{left_start}-{left_goal}", f"{right_start}-{right_goal}"],
                    indent + 1,
                )
                return self.builder.add(goal, "∃E", [str(exists_line), f"{witness_start}-{disj_done}"], indent)
        return None

    def try_unique_biconditional_to_conjunction(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        if goal.args[0].op != "and":
            return None

        hero_const = fresh_constant(list(context) + [goal])
        arbitrary_const = fresh_constant(list(context) + [goal, Pred("_", [hero_const])])
        goal_body = substitute(goal.args[0], goal.var, hero_const)
        if goal_body.op != "and":
            return None
        h_hero, universal = goal_body.args
        if universal.op != "forall" or universal.args[0].op != "imp":
            return None
        universal_instance = substitute(universal.args[0], universal.var, arbitrary_const)
        if universal_instance.op != "imp":
            return None
        h_arbitrary, target_eq = universal_instance.args
        if target_eq.op != "eq":
            return None

        for formula, line in list(context.items()):
            if formula.op != "exists" or formula.args[0].op != "forall":
                continue
            premise_forall = substitute(formula.args[0], formula.var, hero_const)
            premise_aa = substitute(premise_forall.args[0], premise_forall.var, hero_const)
            premise_ab = substitute(premise_forall.args[0], premise_forall.var, arbitrary_const)
            if premise_aa.op != "iff" or premise_ab.op != "iff":
                continue

            aa_left, aa_eq = premise_aa.args
            ab_left, ab_eq = premise_ab.args
            if aa_left != h_hero or ab_left != h_arbitrary or aa_eq.op != "eq" or ab_eq.op != "eq":
                continue
            if aa_eq.terms != (hero_const, hero_const):
                continue
            if ab_eq.terms != (hero_const, arbitrary_const):
                continue

            witness_start = self.builder.add(premise_forall, "AS", indent=indent + 1)
            aa_bicond = self.builder.add(premise_aa, "∀E", [str(witness_start)], indent + 1)
            refl = self.builder.add(aa_eq, "=I", indent=indent + 1)
            h_line = self.builder.add(h_hero, "<->E", [str(aa_bicond), str(refl)], indent + 1)

            assume_h = self.builder.add(h_arbitrary, "AS", indent=indent + 2)
            ab_bicond = self.builder.add(premise_ab, "∀E", [str(witness_start)], indent + 2)
            eq_line = self.builder.add(ab_eq, "<->E", [str(ab_bicond), str(assume_h)], indent + 2)
            if ab_eq == target_eq:
                target_eq_line = eq_line
            else:
                target_eq_line = self.builder.add(target_eq, "=E", [str(eq_line), str(refl)], indent + 2)
            imp_line = self.builder.add(universal_instance, "->I", [f"{assume_h}-{target_eq_line}"], indent + 1)
            forall_line = self.builder.add(universal, "∀I", [str(imp_line)], indent + 1)
            conj_line = self.builder.add(goal_body, "/\\I", [str(h_line), str(forall_line)], indent + 1)
            exists_line = self.builder.add(goal, "∃I", [str(conj_line)], indent + 1)
            return self.builder.add(goal, "∃E", [str(line), f"{witness_start}-{exists_line}"], indent)
        return None

    def try_unique_conjunction_to_biconditional(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        if goal.args[0].op != "forall" or goal.args[0].args[0].op != "iff":
            return None

        hero_const = fresh_constant(list(context) + [goal])
        arbitrary_const = fresh_constant(list(context) + [goal, Pred("_", [hero_const])])
        goal_forall = substitute(goal.args[0], goal.var, hero_const)
        iff_instance = substitute(goal_forall.args[0], goal_forall.var, arbitrary_const)
        if iff_instance.op != "iff":
            return None
        h_arbitrary, equality = iff_instance.args
        if equality.op != "eq":
            return None
        h_hero = replace_term(h_arbitrary, arbitrary_const, hero_const)

        for formula, line in list(context.items()):
            if formula.op != "exists" or formula.args[0].op != "and":
                continue
            premise_body = substitute(formula.args[0], formula.var, hero_const)
            h_part, unique_part = premise_body.args
            if h_part != h_hero or unique_part.op != "forall":
                continue
            unique_imp = substitute(unique_part.args[0], unique_part.var, arbitrary_const)
            if unique_imp.op != "imp" or unique_imp.args[0] != h_arbitrary or unique_imp.args[1] != equality:
                continue

            witness_start = self.builder.add(premise_body, "AS", indent=indent + 1)
            h_line = self.builder.add(h_hero, "/\\E", [str(witness_start)], indent + 1)
            unique_line = self.builder.add(unique_part, "/\\E", [str(witness_start)], indent + 1)

            left_start = self.builder.add(h_arbitrary, "AS", indent=indent + 2)
            unique_inst = self.builder.add(unique_imp, "∀E", [str(unique_line)], indent + 2)
            left_eq = self.builder.add(equality, "->E", [str(unique_inst), str(left_start)], indent + 2)

            right_start = self.builder.add(equality, "AS", indent=indent + 2, separator_before=True)
            right_h = self.builder.add(h_arbitrary, "=E", [str(right_start), str(h_line)], indent + 2)

            bicond = self.builder.add(iff_instance, "<->I", [f"{left_start}-{left_eq}", f"{right_start}-{right_h}"], indent + 1)
            forall_line = self.builder.add(goal_forall, "∀I", [str(bicond)], indent + 1)
            exists_line = self.builder.add(goal, "∃I", [str(forall_line)], indent + 1)
            return self.builder.add(goal, "∃E", [str(line), f"{witness_start}-{exists_line}"], indent)
        return None

    def try_exists_relation_to_forall_imp_exists(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        if goal.args[0].op != "imp" or goal.args[0].args[1].op != "exists":
            return None
        goal_imp = goal.args[0]
        x_witness = fresh_constant(list(context) + [goal])
        y_witness = fresh_constant(list(context) + [goal, Pred("_", [x_witness])])
        goal_exists = substitute(goal_imp.args[1], goal.var, x_witness)
        if goal_exists.args[0].op != "and":
            return None

        goal_ant = substitute(goal_imp.args[0], goal.var, x_witness)
        instantiated_goal_imp = Formula("imp", (goal_ant, goal_exists))
        goal_exists_body = substitute(goal_exists.args[0], goal_exists.var, y_witness)
        if goal_exists_body.op != "and":
            return None
        target_left, target_right = goal_exists_body.args

        for formula, line in list(context.items()):
            if formula.op != "exists":
                continue
            premise_body = substitute(formula.args[0], formula.var, y_witness)
            if premise_body.op != "and":
                continue

            premise_left, premise_right = premise_body.args
            if premise_left != target_left or premise_right.op != "forall":
                continue
            relation_imp = substitute(premise_right.args[0], premise_right.var, x_witness)
            if relation_imp.op != "imp" or relation_imp.args[0] != goal_ant or relation_imp.args[1] != target_right:
                continue

            assume_ant = self.builder.add(goal_ant, "AS", indent=indent + 1)
            assume_premise = self.builder.add(premise_body, "AS", indent=indent + 2)
            left_line = self.builder.add(target_left, "/\\E", [str(assume_premise)], indent + 2)
            forall_line = self.builder.add(premise_right, "/\\E", [str(assume_premise)], indent + 2)
            imp_line = self.builder.add(relation_imp, "∀E", [str(forall_line)], indent + 2)
            ant_repeat = self.builder.add(goal_ant, "R", [str(assume_ant)], indent + 2)
            relation_line = self.builder.add(target_right, "->E", [str(imp_line), str(ant_repeat)], indent + 2)
            conj_line = self.builder.add(goal_exists_body, "/\\I", [str(left_line), str(relation_line)], indent + 2)
            exists_line = self.builder.add(goal_exists, "∃I", [str(conj_line)], indent + 2)
            exists_elim = self.builder.add(goal_exists, "∃E", [str(line), f"{assume_premise}-{exists_line}"], indent + 1)
            imp_done = self.builder.add(instantiated_goal_imp, "->I", [f"{assume_ant}-{exists_elim}"], indent)
            return self.builder.add(goal, "∀I", [str(imp_done)], indent)
        return None

    def try_forall_not_from_not_exists(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        if goal.args[0].op != "not":
            return None
        witness = fresh_constant(list(context) + [goal])
        positive_instance = substitute(goal.args[0].args[0], goal.var, witness)
        negative_instance = Formula("not", (positive_instance,))

        for formula, line in list(context.items()):
            if formula.op != "not" or formula.args[0].op != "exists":
                continue
            exists_formula = formula.args[0]
            exists_instance = substitute(exists_formula.args[0], exists_formula.var, witness)
            if exists_instance != positive_instance:
                continue
            assume_positive = self.builder.add(positive_instance, "AS", indent=indent + 1)
            exists_line = self.builder.add(exists_formula, "∃I", [str(assume_positive)], indent + 1)
            bottom = self.builder.add(BOTTOM, "~E", [str(exists_line), str(line)], indent + 1)
            neg_line = self.builder.add(negative_instance, "~I", [f"{assume_positive}-{bottom}"], indent)
            return self.builder.add(goal, "∀I", [str(neg_line)], indent)
        return None

    def try_forall_or_to_or_forall(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        left_goal, right_goal = goal.args
        if left_goal.op != "forall":
            return None

        witness = fresh_constant(list(context) + [goal])
        left_instance = substitute(left_goal.args[0], left_goal.var, witness)
        goal_instance = Formula("or", (left_instance, right_goal))

        for formula, line in list(context.items()):
            if formula.op != "forall":
                continue
            premise_instance = substitute(formula.args[0], formula.var, witness)
            if premise_instance != goal_instance:
                continue

            assume_not_goal = self.builder.add(Formula("not", (goal,)), "AS", indent=indent + 1)

            assume_right = self.builder.add(right_goal, "AS", indent=indent + 2)
            right_disj = self.builder.add(goal, "\\/I", [str(assume_right)], indent + 2)
            right_bottom = self.builder.add(BOTTOM, "~E", [str(right_disj), str(assume_not_goal)], indent + 2)
            not_right = self.builder.add(Formula("not", (right_goal,)), "~I", [f"{assume_right}-{right_bottom}"], indent + 1)

            instance_line = self.builder.add(goal_instance, "∀E", [str(line)], indent + 1)

            assume_left = self.builder.add(left_instance, "AS", indent=indent + 2)
            left_repeat = self.builder.add(left_instance, "R", [str(assume_left)], indent + 2)

            assume_right_branch = self.builder.add(right_goal, "AS", indent=indent + 2, separator_before=True)
            right_branch_bottom = self.builder.add(BOTTOM, "~E", [str(assume_right_branch), str(not_right)], indent + 2)
            right_x = self.builder.add(left_instance, "X", [str(right_branch_bottom)], indent + 2)

            arbitrary_instance = self.builder.add(
                left_instance,
                "\\/E",
                [str(instance_line), f"{assume_left}-{left_repeat}", f"{assume_right_branch}-{right_x}"],
                indent + 1,
            )
            universal = self.builder.add(left_goal, "∀I", [str(arbitrary_instance)], indent + 1)
            disjunction = self.builder.add(goal, "\\/I", [str(universal)], indent + 1)
            final_bottom = self.builder.add(BOTTOM, "~E", [str(disjunction), str(assume_not_goal)], indent + 1)
            return self.builder.add(goal, "IP", [f"{assume_not_goal}-{final_bottom}"], indent)
        return None

    def try_forall_neg_imp_to_forall_or(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        if goal.args[0].op != "forall" or goal.args[1].op != "forall":
            return None
        premise_body = goal.args[0].args[0]
        conclusion_body = goal.args[1].args[0]
        if premise_body.op != "imp" or conclusion_body.op != "or":
            return None

        witness = fresh_constant(list(context) + [goal])
        premise_instance = substitute(premise_body, goal.args[0].var, witness)
        conclusion_instance = substitute(conclusion_body, goal.args[1].var, witness)
        if premise_instance.op != "imp" or conclusion_instance.op != "or":
            return None
        neg_left, right = premise_instance.args
        left, conclusion_right = conclusion_instance.args
        if neg_left != Formula("not", (left,)) or right != conclusion_right:
            return None

        assume_premise = self.builder.add(goal.args[0], "AS", indent=indent + 1)
        assume_not_disj = self.builder.add(Formula("not", (conclusion_instance,)), "AS", indent=indent + 2)

        assume_left = self.builder.add(left, "AS", indent=indent + 3)
        left_disj = self.builder.add(conclusion_instance, "\\/I", [str(assume_left)], indent + 3)
        left_bottom = self.builder.add(BOTTOM, "~E", [str(left_disj), str(assume_not_disj)], indent + 3)
        not_left = self.builder.add(neg_left, "~I", [f"{assume_left}-{left_bottom}"], indent + 2)

        premise_line = self.builder.add(premise_instance, "∀E", [str(assume_premise)], indent + 2)
        right_line = self.builder.add(right, "->E", [str(premise_line), str(not_left)], indent + 2)
        right_disj = self.builder.add(conclusion_instance, "\\/I", [str(right_line)], indent + 2)
        final_bottom = self.builder.add(BOTTOM, "~E", [str(right_disj), str(assume_not_disj)], indent + 2)
        instance_line = self.builder.add(conclusion_instance, "IP", [f"{assume_not_disj}-{final_bottom}"], indent + 1)
        forall_line = self.builder.add(goal.args[1], "∀I", [str(instance_line)], indent + 1)
        return self.builder.add(goal, "->I", [f"{assume_premise}-{forall_line}"], indent)

    def try_exists_imp_from_imp_exists(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        if goal.args[0].op != "imp":
            return None

        witness = fresh_constant(list(context) + [goal])
        antecedent = goal.args[0].args[0]
        consequent = substitute(goal.args[0].args[1], goal.var, witness)

        for formula, line in list(context.items()):
            if formula.op != "imp" or formula.args[0] != antecedent or formula.args[1].op != "exists":
                continue
            exists_instance = substitute(formula.args[1].args[0], formula.args[1].var, witness)
            if exists_instance != consequent:
                continue

            assume_not_goal = self.builder.add(Formula("not", (goal,)), "AS", indent=indent + 1)
            assume_antecedent_for_not = self.builder.add(antecedent, "AS", indent=indent + 2)
            exists_line = self.builder.add(formula.args[1], "->E", [str(line), str(assume_antecedent_for_not)], indent + 2)
            assume_consequent = self.builder.add(consequent, "AS", indent=indent + 3)
            inner_antecedent = self.builder.add(antecedent, "AS", indent=indent + 4)
            repeated_consequent = self.builder.add(consequent, "R", [str(assume_consequent)], indent + 4)
            imp_line = self.builder.add(Formula("imp", (antecedent, consequent)), "->I", [f"{inner_antecedent}-{repeated_consequent}"], indent + 3)
            exists_goal = self.builder.add(goal, "∃I", [str(imp_line)], indent + 3)
            first_bottom = self.builder.add(BOTTOM, "~E", [str(exists_goal), str(assume_not_goal)], indent + 3)
            exists_elim = self.builder.add(BOTTOM, "∃E", [str(exists_line), f"{assume_consequent}-{first_bottom}"], indent + 2)
            neg_antecedent = self.builder.add(Formula("not", (antecedent,)), "~I", [f"{assume_antecedent_for_not}-{exists_elim}"], indent + 1)

            assume_antecedent = self.builder.add(antecedent, "AS", indent=indent + 2)
            second_bottom = self.builder.add(BOTTOM, "~E", [str(assume_antecedent), str(neg_antecedent)], indent + 2)
            consequent_from_bottom = self.builder.add(consequent, "X", [str(second_bottom)], indent + 2)
            final_imp = self.builder.add(Formula("imp", (antecedent, consequent)), "->I", [f"{assume_antecedent}-{consequent_from_bottom}"], indent + 1)
            final_exists = self.builder.add(goal, "∃I", [str(final_imp)], indent + 1)
            final_bottom = self.builder.add(BOTTOM, "~E", [str(final_exists), str(assume_not_goal)], indent + 1)
            return self.builder.add(goal, "IP", [f"{assume_not_goal}-{final_bottom}"], indent)
        return None

    def try_exists_from_not_forall_or(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        if goal.args[0].op != "or":
            return None

        witness = fresh_constant(list(context) + [goal])
        goal_left = substitute(goal.args[0].args[0], goal.var, witness)
        goal_right = substitute(goal.args[0].args[1], goal.var, witness)
        if goal_left.op != "not":
            return None

        for formula, line in list(context.items()):
            if formula.op != "or":
                continue
            not_forall, right = formula.args
            if not_forall.op != "not" or not_forall.args[0].op != "forall" or right != goal.args[0].args[1]:
                continue
            forall = not_forall.args[0]
            forall_instance = substitute(forall.args[0], forall.var, witness)
            if goal_left.args[0] != forall_instance or goal_right != right:
                continue

            left_start = self.builder.add(not_forall, "AS", indent=indent + 1)
            assume_not_goal = self.builder.add(Formula("not", (goal,)), "AS", indent=indent + 2)
            assume_not_instance = self.builder.add(goal_left, "AS", indent=indent + 3)
            instantiated_goal_body = Formula("or", (goal_left, goal_right))
            disj = self.builder.add(instantiated_goal_body, "\\/I", [str(assume_not_instance)], indent + 3)
            exists_goal = self.builder.add(goal, "∃I", [str(disj)], indent + 3)
            first_bottom = self.builder.add(BOTTOM, "~E", [str(exists_goal), str(assume_not_goal)], indent + 3)
            positive_instance = self.builder.add(forall_instance, "IP", [f"{assume_not_instance}-{first_bottom}"], indent + 2)
            universal = self.builder.add(forall, "∀I", [str(positive_instance)], indent + 2)
            second_bottom = self.builder.add(BOTTOM, "~E", [str(universal), str(left_start)], indent + 2)
            left_end = self.builder.add(goal, "IP", [f"{assume_not_goal}-{second_bottom}"], indent + 1)

            right_start = self.builder.add(right, "AS", indent=indent + 1, separator_before=True)
            right_disj = self.builder.add(instantiated_goal_body, "\\/I", [str(right_start)], indent + 1)
            right_end = self.builder.add(goal, "∃I", [str(right_disj)], indent + 1)

            return self.builder.add(goal, "\\/E", [str(line), f"{left_start}-{left_end}", f"{right_start}-{right_end}"], indent)
        return None

    def try_exists_disjunction_intro(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
        depth: int,
        trail: set[tuple[Formula, tuple[Formula, ...]]],
    ) -> int | None:
        if goal.args[0].op != "or":
            return None
        witness = fresh_constant(list(context) + [goal])
        goal_left = substitute(goal.args[0].args[0], goal.var, witness)
        goal_right = substitute(goal.args[0].args[1], goal.var, witness)

        for formula, line in list(context.items()):
            if formula.op != "or":
                continue
            left_exists, right_exists = formula.args
            if left_exists.op != "exists" or right_exists.op != "exists":
                continue
            left_instance = substitute(left_exists.args[0], left_exists.var, witness)
            right_instance = substitute(right_exists.args[0], right_exists.var, witness)
            if left_instance != goal_left or right_instance != goal_right:
                continue

            left_start = self.builder.add(left_exists, "AS", indent=indent + 1)
            left_context = dict(context)
            left_context[left_exists] = left_start
            left_witness_start = self.builder.add(left_instance, "AS", indent=indent + 2)
            left_witness_context = dict(left_context)
            left_witness_context[left_instance] = left_witness_start
            left_or = self.builder.add(Formula("or", (goal_left, goal_right)), "\\/I", [str(left_witness_start)], indent + 2)
            left_exists_goal = self.builder.add(goal, "∃I", [str(left_or)], indent + 2)
            left_end = self.builder.add(goal, "∃E", [str(left_start), f"{left_witness_start}-{left_exists_goal}"], indent + 1)

            right_start = self.builder.add(right_exists, "AS", indent=indent + 1, separator_before=True)
            right_context = dict(context)
            right_context[right_exists] = right_start
            right_witness_start = self.builder.add(right_instance, "AS", indent=indent + 2)
            right_witness_context = dict(right_context)
            right_witness_context[right_instance] = right_witness_start
            right_or = self.builder.add(Formula("or", (goal_left, goal_right)), "\\/I", [str(right_witness_start)], indent + 2)
            right_exists_goal = self.builder.add(goal, "∃I", [str(right_or)], indent + 2)
            right_end = self.builder.add(goal, "∃E", [str(right_start), f"{right_witness_start}-{right_exists_goal}"], indent + 1)

            return self.builder.add(goal, "\\/E", [str(line), f"{left_start}-{left_end}", f"{right_start}-{right_end}"], indent)
        return None

    def try_quantifier_negation(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
        depth: int,
        trail: set[tuple[Formula, tuple[Formula, ...]]],
    ) -> int | None:
        inner = goal.args[0]
        if inner.op != "forall":
            return None
        for formula, line in list(context.items()):
            if formula.op != "exists":
                continue
            witness = fresh_constant(list(context) + [goal])
            exists_instance = substitute(formula.args[0], formula.var, witness)
            forall_instance = substitute(inner.args[0], inner.var, witness)
            if exists_instance != Formula("not", (forall_instance,)):
                continue

            assume_forall = self.builder.add(inner, "AS", indent=indent + 1)
            sub_context = dict(context)
            sub_context[inner] = assume_forall
            assume_neg = self.builder.add(exists_instance, "AS", indent=indent + 2)
            sub_context[exists_instance] = assume_neg
            positive = self.builder.add(forall_instance, "∀E", [str(assume_forall)], indent + 2)
            contradiction = self.builder.add(BOTTOM, "~E", [str(positive), str(assume_neg)], indent + 2)
            exists_elim = self.builder.add(BOTTOM, "∃E", [str(line), f"{assume_neg}-{contradiction}"], indent + 1)
            return self.builder.add(goal, "~I", [f"{assume_forall}-{exists_elim}"], indent)
        return None

    def try_from_not_exists_negation(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
    ) -> int | None:
        neg_goal = Formula("not", (goal,))
        terms = constants_from_formulas(list(context) + [goal]) or ["a"]
        for formula, line in list(context.items()):
            if formula.op != "not" or formula.args[0].op != "exists":
                continue
            existential = formula.args[0]
            for term in terms:
                instance = substitute(existential.args[0], existential.var, term)
                if instance != neg_goal:
                    continue
                assume_neg = self.builder.add(neg_goal, "AS", indent=indent + 1)
                exists_line = self.builder.add(existential, "∃I", [str(assume_neg)], indent + 1)
                bottom = self.builder.add(BOTTOM, "~E", [str(exists_line), str(line)], indent + 1)
                return self.builder.add(goal, "IP", [f"{assume_neg}-{bottom}"], indent)
        return None

    def try_elim(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
        depth: int,
        trail: set[tuple[Formula, tuple[Formula, ...]]],
    ) -> int:
        existentials: list[tuple[Formula, int]] = []
        for formula, line in list(context.items()):
            if formula.op == "and" and goal in formula.args:
                return self.builder.add(goal, "/\\E", [str(line)], indent)

            if formula.op == "and":
                for conjunct in formula.args:
                    if conjunct.op != "forall":
                        continue
                    for term in constants_from_formulas(list(context) + [goal]) or ["a"]:
                        instance = substitute(conjunct.args[0], conjunct.var, term)
                        if instance != goal:
                            continue
                        forall_line = self.builder.add(conjunct, "/\\E", [str(line)], indent)
                        return self.builder.add(goal, "∀E", [str(forall_line)], indent)

            if formula.op == "imp" and formula.args[1] == goal:
                antecedent = self.prove(formula.args[0], context, indent, depth - 1, trail)
                return self.builder.add(goal, "->E", [str(line), str(antecedent)], indent)

            if formula.op == "imp" and formula.args[1].op == "forall":
                for term in constants_from_formulas(list(context) + [goal]) or ["a"]:
                    instance = substitute(formula.args[1].args[0], formula.args[1].var, term)
                    if instance != goal:
                        continue
                    mark = self.builder.mark()
                    try:
                        antecedent = self.prove(formula.args[0], context, indent, depth - 1, trail)
                        universal = self.builder.add(formula.args[1], "->E", [str(line), str(antecedent)], indent)
                        return self.builder.add(goal, "∀E", [str(universal)], indent)
                    except ProofFailure:
                        self.builder.rewind(mark)

            if formula.op == "iff" and goal in formula.args:
                other = formula.args[0] if goal == formula.args[1] else formula.args[1]
                other_line = self.prove(other, context, indent, depth - 1, trail)
                return self.builder.add(goal, "<->E", [str(line), str(other_line)], indent)

            if formula.op == "or":
                return self.or_elim(goal, formula, line, context, indent, depth, trail)

            if formula.op == "forall":
                for term in constants_from_formulas(list(context) + [goal]) or ["a"]:
                    instance = substitute(formula.args[0], formula.var, term)
                    if instance == goal:
                        return self.builder.add(goal, "∀E", [str(line)], indent)
                    if instance.op == "and" and goal in instance.args:
                        forall_elim = self.builder.add(instance, "∀E", [str(line)], indent)
                        return self.builder.add(goal, "/\\E", [str(forall_elim)], indent)
                    if instance.op == "imp" and instance.args[1] == goal:
                        mark = self.builder.mark()
                        try:
                            forall_elim = self.builder.add(instance, "∀E", [str(line)], indent)
                            antecedent = self.prove(instance.args[0], context, indent, depth - 1, trail)
                            return self.builder.add(goal, "->E", [str(forall_elim), str(antecedent)], indent)
                        except ProofFailure:
                            self.builder.rewind(mark)
                    if instance.op == "iff" and goal in instance.args:
                        mark = self.builder.mark()
                        try:
                            forall_elim = self.builder.add(instance, "∀E", [str(line)], indent)
                            other = instance.args[0] if goal == instance.args[1] else instance.args[1]
                            other_line = self.prove(other, context, indent, depth - 1, trail)
                            return self.builder.add(goal, "<->E", [str(forall_elim), str(other_line)], indent)
                        except ProofFailure:
                            self.builder.rewind(mark)
                    if instance.op == "exists":
                        mark = self.builder.mark()
                        try:
                            forall_elim = self.builder.add(instance, "∀E", [str(line)], indent)
                            return self.exists_elim(goal, instance, forall_elim, context, indent, depth, trail)
                        except ProofFailure:
                            self.builder.rewind(mark)

            if formula.op == "exists":
                existentials.append((formula, line))

            if formula.op == "eq":
                mark = self.builder.mark()
                try:
                    return self.identity_elim(goal, formula, line, context, indent)
                except ProofFailure:
                    self.builder.rewind(mark)

        if goal.op == "pred":
            mark = self.builder.mark()
            try:
                return self.predicate_substitution(goal, context, indent, depth, trail)
            except ProofFailure:
                self.builder.rewind(mark)

        if goal == BOTTOM:
            formulas = list(context)
            for formula in formulas:
                neg = Formula("not", (formula,))
                if neg in context:
                    return self.builder.add(BOTTOM, "~E", [str(context[formula]), str(context[neg])], indent)
            for formula, line in list(context.items()):
                if formula.op != "imp" or formula.args[1] in context:
                    continue
                mark = self.builder.mark()
                try:
                    antecedent = self.prove(formula.args[0], context, indent, depth - 1, trail)
                    consequent = self.builder.add(formula.args[1], "->E", [str(line), str(antecedent)], indent)
                    extended = dict(context)
                    extended[formula.args[1]] = consequent
                    return self.prove(BOTTOM, extended, indent, depth - 1, trail)
                except ProofFailure:
                    self.builder.rewind(mark)
            for formula in formulas:
                if formula == BOTTOM or formula.op == "not" or formula.op not in {"atom", "pred"}:
                    continue
                mark = self.builder.mark()
                try:
                    positive = self.prove(formula, context, indent, depth - 1, trail)
                    negative = self.prove(Formula("not", (formula,)), context, indent, depth - 1, trail)
                    return self.builder.add(BOTTOM, "~E", [str(positive), str(negative)], indent)
                except ProofFailure:
                    self.builder.rewind(mark)

        for formula, line in existentials:
            mark = self.builder.mark()
            try:
                return self.exists_elim(goal, formula, line, context, indent, depth, trail)
            except ProofFailure:
                self.builder.rewind(mark)

        raise ProofFailure()

    def predicate_substitution(
        self,
        goal: Formula,
        context: dict[Formula, int],
        indent: int,
        depth: int,
        trail: set[tuple[Formula, tuple[Formula, ...]]],
    ) -> int:
        if len(goal.terms) != 1:
            raise ProofFailure()
        goal_term = goal.terms[0]
        bridge_terms = constants_from_formulas(list(context) + [goal])

        for known, known_line in list(context.items()):
            if known.op != "pred" or known.name != goal.name or len(known.terms) != 1:
                continue
            known_term = known.terms[0]
            if known == goal:
                return self.builder.add(goal, "R", [str(known_line)], indent)

            for equality in (
                Formula("eq", name="=", terms=(known_term, goal_term)),
                Formula("eq", name="=", terms=(goal_term, known_term)),
            ):
                mark = self.builder.mark()
                try:
                    eq_line = self.prove(equality, context, indent, depth - 1, trail)
                    return self.builder.add(goal, "=E", [str(eq_line), str(known_line)], indent)
                except ProofFailure:
                    self.builder.rewind(mark)

            for bridge in bridge_terms:
                if bridge in {known_term, goal_term}:
                    continue
                mark = self.builder.mark()
                try:
                    first_eq = self.prove(Formula("eq", name="=", terms=(known_term, bridge)), context, indent, depth - 1, trail)
                    bridge_pred = replace_term(known, known_term, bridge)
                    bridge_line = self.builder.add(bridge_pred, "=E", [str(first_eq), str(known_line)], indent)
                    second_eq = self.prove(Formula("eq", name="=", terms=(goal_term, bridge)), context, indent, depth - 1, trail)
                    return self.builder.add(goal, "=E", [str(second_eq), str(bridge_line)], indent)
                except ProofFailure:
                    self.builder.rewind(mark)
        raise ProofFailure()

    def identity_elim(
        self,
        goal: Formula,
        equality: Formula,
        eq_line: int,
        context: dict[Formula, int],
        indent: int,
    ) -> int:
        left, right = equality.terms
        for known, known_line in list(context.items()):
            if known == equality:
                continue
            replaced_left = replace_term(known, left, right)
            if replaced_left == goal:
                return self.builder.add(goal, "=E", [str(eq_line), str(known_line)], indent)
            replaced_right = replace_term(known, right, left)
            if replaced_right == goal:
                return self.builder.add(goal, "=E", [str(eq_line), str(known_line)], indent)
        raise ProofFailure()

    def or_elim(
        self,
        goal: Formula,
        disjunction: Formula,
        disj_line: int,
        context: dict[Formula, int],
        indent: int,
        depth: int,
        trail: set[tuple[Formula, tuple[Formula, ...]]],
    ) -> int:
        left, right = disjunction.args
        start_left = self.builder.add(left, "AS", indent=indent + 1)
        left_context = dict(context)
        left_context[left] = start_left
        try:
            end_left = self.prove(goal, left_context, indent + 1, depth - 1, trail)
        except ProofFailure:
            bottom = self.prove(BOTTOM, left_context, indent + 1, depth - 1, trail)
            end_left = self.builder.add(goal, "X", [str(bottom)], indent + 1)
        start_right = self.builder.add(right, "AS", indent=indent + 1, separator_before=True)
        right_context = dict(context)
        right_context[right] = start_right
        try:
            end_right = self.prove(goal, right_context, indent + 1, depth - 1, trail)
        except ProofFailure:
            bottom = self.prove(BOTTOM, right_context, indent + 1, depth - 1, trail)
            end_right = self.builder.add(goal, "X", [str(bottom)], indent + 1)
        return self.builder.add(goal, "\\/E", [str(disj_line), f"{start_left}-{end_left}", f"{start_right}-{end_right}"], indent)

    def exists_elim(
        self,
        goal: Formula,
        existential: Formula,
        exists_line: int,
        context: dict[Formula, int],
        indent: int,
        depth: int,
        trail: set[tuple[Formula, tuple[Formula, ...]]],
    ) -> int:
        witness = fresh_constant(list(context) + [goal])
        instance = substitute(existential.args[0], existential.var, witness)
        start = self.builder.add(instance, "AS", indent=indent + 1)
        sub_context = dict(context)
        sub_context[instance] = start
        end = self.prove(goal, sub_context, indent + 1, depth - 1, trail)
        return self.builder.add(goal, "∃E", [str(exists_line), f"{start}-{end}"], indent)


def split_problem(text: str) -> tuple[list[Formula], Formula]:
    if "|-" in text:
        left, right = text.split("|-", 1)
    elif "⊢" in text:
        left, right = text.split("⊢", 1)
    else:
        raise ValueError("problem must contain '|-' or '⊢'")
    left = left.strip()
    if left in {"", "T", "⊤"}:
        premises = []
    else:
        premises = [parse_formula(part.strip()) for part in split_top_level_commas(left) if part.strip()]
    return premises, parse_formula(right.strip())


def split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    for i, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


def counterexample(premises: list[Formula], conclusion: Formula) -> dict[str, bool] | None:
    if any(has_fol(f) for f in premises + [conclusion]):
        return None
    atoms = sorted(set().union(*(f.atoms() for f in premises), conclusion.atoms()))
    for values in itertools.product([False, True], repeat=len(atoms)):
        env = dict(zip(atoms, values))
        if all(p.eval(env) for p in premises) and not conclusion.eval(env):
            return env
    return None


def rendered_proof(lines: list[Line], ascii_only: bool = False, guide: bool = False) -> list[str]:
    output_items: list[Line | tuple[str, int]] = []
    for line in lines:
        if line.separator_before:
            separator_indent = max(0, line.indent - 1)
            output_items.append(("--", separator_indent))
        output_items.append(line)

    display_number_by_original: dict[int, int] = {}
    display_number = 0
    for item in output_items:
        display_number += 1
        if isinstance(item, Line):
            display_number_by_original[item.number] = display_number

    rendered: list[str] = []
    display_number = 0
    for item in output_items:
        display_number += 1
        if isinstance(item, tuple):
            _, separator_indent = item
            if guide:
                rendered.append(
                    f"{display_number:>2}. indent={separator_indent} "
                    f"{'·' * (separator_indent * 4)}--  [subproof separator]"
                )
            else:
                rendered.append(f"{'    ' * separator_indent}--")
            continue

        refs = tuple(remap_ref(ref, display_number_by_original) for ref in item.refs)
        rendered.append(render_line(item, refs, display_number, ascii_only, guide))
    return rendered


def remap_ref(ref: str, display_number_by_original: dict[int, int]) -> str:
    if "-" in ref:
        start, end = ref.split("-", 1)
        return f"{display_number_by_original[int(start)]}-{display_number_by_original[int(end)]}"
    return str(display_number_by_original[int(ref)])


def render_line(
    line: Line,
    refs: tuple[str, ...],
    display_number: int,
    ascii_only: bool,
    guide: bool,
) -> str:
    suffix = f" {' '.join(refs)}" if refs else ""
    formula = format_formula(line.formula, ascii_only=ascii_only)
    if not guide:
        return f"{'    ' * line.indent}{formula}:{line.rule}{suffix}"
    visible_indent = "·" * (line.indent * 4)
    return f"{display_number:>2}. indent={line.indent} {visible_indent}{formula}:{line.rule}{suffix}"


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Small Carnap-style natural deduction solver for propositional and simple FOL proofs."
    )
    parser.add_argument("problem", nargs="?", help='example: "A -> B, B -> C |- A -> C"')
    parser.add_argument("--max-depth", type=int, default=9)
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="print Carnap keyboard symbols such as Ex, Ax, /\\, \\/, ->",
    )
    parser.add_argument(
        "--guide",
        action="store_true",
        help="show line numbers, indentation levels, and separator notes instead of a raw copy block",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="open the desktop GUI",
    )
    args = parser.parse_args(argv)
    if args.gui:
        from carnap_gui import main as gui_main

        gui_main()
        return 0

    problem = args.problem
    if not problem:
        print("Paste a Carnap sequent, then press Enter:")
        problem = input("> ").strip()

    try:
        premises, conclusion = split_problem(problem)
        bad_env = counterexample(premises, conclusion)
        if bad_env is not None:
            print("Not valid. Counterexample:")
            print(", ".join(f"{name}={value}" for name, value in bad_env.items()))
            return 2
        lines = Solver(max_depth=args.max_depth).solve(premises, conclusion)
    except (ValueError, ProofFailure) as exc:
        print(f"Could not build proof: {exc}", file=sys.stderr)
        return 1

    for line in rendered_proof(lines, ascii_only=args.ascii, guide=args.guide):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
