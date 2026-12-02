"""What the documents say of the person's sample is what its files hold, and no more.

While a batch has no ``labels.json``, every document that speaks of the sample says that it
waits for the owner's labels, and none says that a person has labelled anything. Once a
batch's labels are in place, the test that waits for them fails until every document stops
saying that batch waits and gives the figures of a kept report, as the project's tests have
waited for runs before.

The figures the card and the decision record give before any label exists, the disputes the
sets hold and the make-up of batch 1, are worked out here from the sets, the saved checks
and the key drawn again, which is never committed before the labels.
"""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from handbook_rag.evals.human_sample import (
    BATCHES_DIR,
    LABELS_FILE,
    DrawnBatch,
    candidates,
    read_batches,
    read_described,
    read_set_aside,
    set_aside_questions,
)
from handbook_rag.evals.label_page import READ_NOTHING_FIRST, RECOGNISED
from handbook_rag.evals.metrics import share_with_interval
from tests.evals.test_committed_human_batch import committed_sets, drawn_again

ROOT = Path(__file__).parents[2]
CARD = ROOT / BATCHES_DIR / "README.md"
ADR = ROOT / "docs" / "adr" / "0026-one-person-labels-a-sample-of-the-labelled-answers.md"
DOCUMENTS = (
    ROOT / "README.md",
    ROOT / "docs" / "evaluation.md",
    ROOT / "docs" / "roadmap.md",
    ROOT / "CHANGELOG.md",
    ROOT / "evals" / "judge" / "README.md",
    CARD,
    ADR,
)
RUNS = ROOT / "evals" / "runs" / "judge" / "human"
FIRST_LINE = "> **If you are the one who labels, read this after you have labelled.**"
# Words that would say a person has labelled something. Each document is searched for them
# while no labels are in place.
CLAIMS = (
    "the owner labelled",
    "the owner has labelled",
    "labelled by the owner",
    "the owner's labels show",
    "the owner's labels agree",
    "a person labelled",
    "a person has labelled",
    "labelled by a person",
    "verified by the owner",
    "human-labelled",
)
# Sentences that are true only while no batch is labelled.
ONLY_WHILE_WAITING = (
    "No person has labelled any item yet",
    "no figure of agreement with a person exists",
)


def pending(number: int) -> str:
    return f"batch {number} waits for the owner's labels"


def labelled() -> list[int]:
    return [
        b.number for b in read_batches(ROOT / BATCHES_DIR) if (b.directory / LABELS_FILE).exists()
    ]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_every_document_says_which_batches_wait_for_the_owner_s_labels() -> None:
    done = set(labelled())
    for batch in read_batches(ROOT / BATCHES_DIR):
        if batch.number in done:
            continue
        for path in DOCUMENTS:
            assert pending(batch.number) in read(path).lower(), (path.name, batch.number)


def test_while_no_labels_are_in_place_no_document_says_a_person_has_labelled_anything() -> None:
    if labelled():
        pytest.skip("labels are in place: the test below holds the documents to the report")
    steps = [b.directory / "HOW-TO-LABEL.md" for b in read_batches(ROOT / BATCHES_DIR)]
    for path in (*DOCUMENTS, *steps):
        text = read(path).lower()
        for claim in CLAIMS:
            assert claim not in text, (path.name, claim)


def without_comments(text: str) -> str:
    """A document as a reader sees it: an HTML comment is no part of it."""
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


def kept_figures(run: dict[str, Any]) -> list[str]:
    """The figures every document must give once labels are in place, from a kept report.

    For each part: the same decision against the set's labels, and against its first
    judge, as "n of m"; and, where its first judge differs from the set, with whom the
    owner sided, as "the set n, the judge n".
    """
    figures: list[str] = []
    for part in run["parts"].values():
        for share in (
            part["against_the_set"]["same_decision"],
            part["against_the_judges"][0]["same_decision"],
        ):
            if share is not None:
                figures.append("{successes} of {count}".format(**share))
        sides = part["disputed"]["judges"][0]["the_owner_sides_with"]
        figures.append(f"the set {sides['the set']}, the judge {sides['the judge']}")
    return figures


def test_once_labels_are_in_place_the_documents_give_the_figures_of_a_kept_report() -> None:
    present = labelled()
    if not present:
        pytest.skip(
            "the owner's labels are not in place yet: no batch under evals/judge/human holds "
            "labels.json. The documents say batch 1 waits, and give no figure."
        )
    kept = [
        json.loads(read(summary))
        for summary in RUNS.glob("*/summary.json")
        if summary.parent.name != "current"
        and {entry["batch"] for entry in json.loads(read(summary))["batches"]} == set(present)
    ]
    assert kept, "save the report of every labelled batch with `eval-human --variant <name>`"
    for path in DOCUMENTS:
        text = without_comments(read(path))
        for number in present:
            assert pending(number) not in text.lower(), (path.name, number)
        for sentence in ONLY_WHILE_WAITING:
            assert sentence not in text, (path.name, sentence)
        for figure in kept_figures(kept[0]):
            assert figure in text, (
                f"{path.name} does not give the figure {figure!r} of the kept report, outside a "
                "comment: give the figures, and hold them here"
            )


def test_the_waiting_test_reads_no_figure_hidden_in_a_comment() -> None:
    assert without_comments("Same decision <!-- 10 of 12 --> given.") == "Same decision  given."


def test_the_card_and_the_decision_record_open_by_asking_the_labeller_to_read_them_later() -> None:
    for path in (CARD, ADR):
        lines = [line for line in read(path).splitlines() if line.strip()]
        assert lines[1].startswith(FIRST_LINE), path.name


def batch_1() -> tuple[DrawnBatch, dict[str, Any]]:
    (first, *_) = drawn_again()
    return first, first.key["items"]


def test_the_card_counts_the_disputes_the_sets_and_the_saved_checks_hold() -> None:
    sets = committed_sets()
    support = {k: v for k, v in sets.disputes.items() if k[0] == "support"}
    answers = {k: v for k, v in sets.disputes.items() if k[0] == "correct"}
    sorts = Counter(sort for value in support.values() for sort in value)
    questions = {sets.case("support", case).case.question for _, case, _ in support}
    both = sum(1 for value in support.values() if {"support_v1", "support_v2"} <= set(value))
    readers_and_v1 = sum(1 for value in support.values() if {"support_v1", "readers"} <= set(value))
    shared = questions & {sets.case("correct", case).case.question for _, case, _ in answers}
    card = read(CARD)

    assert (
        f"{len(support)} statements are disputed, on {len(questions)} questions: "
        f"{sorts['support_v1']} on which version 1 of the judge of support differs from the set, "
        f"{sorts['support_v2']} on which version 2 does"
    ) in card
    assert both == 1
    assert readers_and_v1 == 1
    assert f"{sorts['readers']} on which the readers differed" in card
    assert f"and {sorts['unclear']} the set calls `unclear`" in card
    assert f"{len(answers)} answers are disputed" in card
    assert len(shared) == 1
    adr = read(ADR)
    assert (
        f"{len(support)} statements on {len(questions)} questions, and {len(answers)} answers"
        in adr
    )


def sort_words(sorts: Counter[str]) -> str:
    """How the card's table gives the disputed statements by the first of their sorts."""
    words = [
        f"{sorts['support_v1']} on which version 1 of the judge of support differs from the set"
        if sorts["support_v1"]
        else "",
        f"{sorts['support_v2']} on which version 2 differs" if sorts["support_v2"] else "",
        f"{sorts['readers']} on which the readers differed" if sorts["readers"] else "",
        f"{sorts['unclear']} the set calls `unclear`" if sorts["unclear"] else "",
    ]
    listed = [word for word in words if word]
    return ", ".join(listed[:-1]) + f", and {listed[-1]}"


def test_the_card_gives_batch_1_as_its_key_drawn_again_holds_it() -> None:
    drawn, entries = batch_1()
    groups = Counter((e["part"], e["stratum"]) for e in entries.values())
    disputed = [e for e in entries.values() if e["stratum"] == "disputed"]
    sorts = Counter(e["kind"] for e in disputed if e["part"] == "support")
    card, adr = read(CARD), read(ADR)
    faulted = groups[("support", "unsupported")]
    kinds = [e["kind"] for e in entries.values() if e["stratum"] == "unsupported"]
    not_correct = Counter(e["expected"] for e in entries.values() if e["stratum"] == "not_correct")
    a = Counter(e["expected"] for e in disputed if e["part"] == "support")
    b = Counter(e["expected"] for e in disputed if e["part"] == "correct")
    rows = {
        "Disputed statements": f"A | {groups[('support', 'disputed')]}: "
        + sort_words(sorts)
        + " |",
        "Statements labelled `unsupported`": (
            f"A | {faulted}: one of each of {len(set(kinds))} kinds of planted fault |"
        ),
        "Statements of real answers labelled `supported`": (
            f"A | {groups[('support', 'supported')]} |"
        ),
        "Disputed answers": f"B | {groups[('correct', 'disputed')]}, on each of which",
        "Answers labelled `partial` or `incorrect`": (
            f"B | {sum(not_correct.values())}: {not_correct['partial']} `partial` and "
            f"{not_correct['incorrect']} `incorrect` |"
        ),
        "Real answers labelled `correct`": f"B | {groups[('correct', 'correct')]} |",
    }

    assert f"with the seed {drawn.seed}" in card
    assert len(set(kinds)) == faulted
    for group, row in rows.items():
        assert f"| {group} | {row}" in card, group
    assert (
        f"Of the {sum(a.values())} disputed statements the set labels {a['supported']} "
        f"`supported`, {a['unsupported']} `unsupported`, {a['no_claim']} `no_claim` and "
        f"{a['unclear']} `unclear`"
    ) in card
    assert b == Counter({"correct": 2})
    assert "it labels both disputed answers `correct`" in card
    adr_sorts = [
        f"version 1 differs from the set on {sorts['support_v1']}",
        f"version 2 on {sorts['support_v2']}",
        f"the readers on {sorts['readers']}" if sorts["readers"] else "",
        f"{sorts['unclear']} the set calls `unclear`" if sorts["unclear"] else "",
    ]
    listed = [part for part in adr_sorts if part]
    assert (
        f"| A, 16 statements | {groups[('support', 'disputed')]}, each by the first of its sorts: "
        + ", ".join(listed[:-1])
        + f", and {listed[-1]} | {faulted} `unsupported`"
    ) in adr
    assert (
        f"| B, 8 answers | {groups[('correct', 'disputed')]}: the judge of correctness differs "
        f"from the set on each | {sum(not_correct.values())}: {not_correct['partial']} "
        f"`partial`, {not_correct['incorrect']} `incorrect` | {groups[('correct', 'correct')]} "
        "`correct` |"
    ) in adr


def test_the_card_gives_the_shapes_and_the_judges_differences_in_batch_1() -> None:
    _, entries = batch_1()
    shapes = {(c.part, c.case_id, c.statement): c.shape for c in candidates(committed_sets())}
    shape = {item: shapes[(e["part"], e["case"], e["statement"])] for item, e in entries.items()}

    def of(group: str) -> Counter[str]:
        return Counter(
            shape[item]
            for item, e in entries.items()
            if e["stratum"] == group and e["part"] == "support"
        )

    long_items = [i for i, e in entries.items() if e["part"] == "support" and shape[i] == "several"]
    long_disputed = [i for i in long_items if entries[i]["stratum"] == "disputed"]
    undisputed = [e for e in entries.values() if e["stratum"] != "disputed"]
    differs = Counter(
        sort
        for e in entries.values()
        for sort in e["disputes"]
        if sort not in {"readers", "unclear"}
    )
    card = read(CARD)
    faulted = of("unsupported")

    assert faulted == of("supported")
    assert (
        f"The 5 statements labelled `unsupported` come from {faulted['one']} answers of one "
        f"statement and {faulted['several']} of several"
    ) in card
    assert (
        f"{of('disputed')['several']} of the 6 disputed statements of part A come from answers of "
        f"several statements, and {len(long_disputed)} of the {len(long_items)} answers of several "
        "statements in part A are disputed"
    ) in card
    assert f"On the {len(undisputed)} items that are not disputed" in card
    assert f"On the {len(undisputed)} items that are not disputed" in read(ADR)
    assert (
        f"on {differs['support_v1']} for version 1, on {differs['support_v2']} for version 2, "
        f"and on {differs['correct']} for the judge of correctness"
    ) in card


def test_the_card_names_the_items_of_batch_1_that_the_documents_describe() -> None:
    _, entries = batch_1()
    described = read_described(ROOT / BATCHES_DIR)
    disputed = [i for i, e in entries.items() if e["stratum"] == "disputed"]
    named = [
        i
        for i in disputed
        if described[(entries[i]["part"], entries[i]["case"], entries[i]["statement"])]
    ]
    rest = [i for i in disputed if i not in named]
    card = read(CARD)
    table = [line for line in card.splitlines() if re.match(r"\| [AB]\d\d \|", line)]

    assert [line.split("|")[1].strip() for line in table] == named
    for line, item in zip(table, named, strict=True):
        entry = entries[item]
        files = {w["file"] for w in described[(entry["part"], entry["case"], entry["statement"])]}
        assert any(f"`{name}`" in line for name in files), item
    assert (
        f"So {len(named)} of the {len(disputed)} disputed items of batch 1 are described; " in card
    )
    assert f"{', '.join(rest)} is not" in card
    assert sum(1 for where in described.values() if where) == 15
    assert (
        f"Of the {len(described)} disputed statements and answers of the two sets, 15 are described"
        in card
    )
    assert f"On {len(named)} of the {len(disputed)} disputed items" in card
    assert f"{len(named)} of the {len(disputed)} are described in documents" in read(ADR)


def test_no_question_of_batch_1_is_one_set_aside() -> None:
    sets = committed_sets()
    aside = set_aside_questions(sets)
    _, entries = batch_1()

    assert len(read_set_aside(ROOT / BATCHES_DIR)) == 24
    assert len(aside) == 24
    assert not aside & {e["question"] for e in entries.values()}


def test_the_widths_the_card_gives_are_wilson_intervals() -> None:
    card = read(CARD)
    five, sixteen = share_with_interval(5, 5).low, share_with_interval(16, 16).low

    assert f"one label would still leave an interval that reaches down to {five:.3f}" in card
    assert "agreement on all 5 statements of one label" in card
    assert f"on all 16 statements of part A, down to {sixteen:.3f}" in card


def test_no_document_says_the_owner_labels_blind() -> None:
    for path in DOCUMENTS:
        text = read(path).lower()
        for phrase in ("to label blind", "labels blind", "labelled blind", "label it blind"):
            assert phrase not in text, (path.name, phrase)


def test_the_steps_beside_each_page_are_five_with_the_one_thing_not_to_do() -> None:
    for batch in read_batches(ROOT / BATCHES_DIR):
        steps = read(batch.directory / "HOW-TO-LABEL.md")
        assert re.findall(r"^(\d)\. \*\*", steps, re.M) == ["1", "2", "3", "4", "5"]
        assert "**The one thing not to do: do not look for how this batch was made" in steps
        assert READ_NOTHING_FIRST in steps
        assert RECOGNISED in steps
        assert "Do not search the project's files for an item's words" in steps
        assert "labels the sets give" not in steps, "the steps do not say where a label is"
        assert f"human-labels ~/Downloads/labels-batch-{batch.number}-<date>-<time>.json" in steps
        assert "the newest file holds your labels" in steps
        assert f"eval-human --variant batch-{batch.number}" in steps
