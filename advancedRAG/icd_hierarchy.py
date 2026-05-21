from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


CODE_RE = re.compile(r"^[A-Z][0-9][0-9][A-Z0-9]*(?:\.[A-Z0-9]+)?$")


ICD10_CHAPTERS: tuple[tuple[str, str, str, str], ...] = (
    ("A00", "B99", "I", "Certain infectious and parasitic diseases"),
    ("C00", "D49", "II", "Neoplasms"),
    ("D50", "D89", "III", "Diseases of the blood and immune mechanism"),
    ("E00", "E89", "IV", "Endocrine, nutritional and metabolic diseases"),
    ("F01", "F99", "V", "Mental and behavioural disorders"),
    ("G00", "G99", "VI", "Diseases of the nervous system"),
    ("H00", "H59", "VII", "Diseases of the eye and adnexa"),
    ("H60", "H95", "VIII", "Diseases of the ear and mastoid process"),
    ("I00", "I99", "IX", "Diseases of the circulatory system"),
    ("J00", "J99", "X", "Diseases of the respiratory system"),
    ("K00", "K95", "XI", "Diseases of the digestive system"),
    ("L00", "L99", "XII", "Diseases of the skin and subcutaneous tissue"),
    ("M00", "M99", "XIII", "Diseases of the musculoskeletal system"),
    ("N00", "N99", "XIV", "Diseases of the genitourinary system"),
    ("O00", "O9A", "XV", "Pregnancy, childbirth and puerperium"),
    ("P00", "P96", "XVI", "Certain conditions originating in the perinatal period"),
    ("Q00", "Q99", "XVII", "Congenital malformations and chromosomal abnormalities"),
    ("R00", "R99", "XVIII", "Symptoms, signs and abnormal clinical findings"),
    ("S00", "T88", "XIX", "Injury, poisoning and external causes"),
    ("U00", "U85", "XXII", "Codes for special purposes"),
    ("V00", "Y99", "XX", "External causes of morbidity"),
    ("Z00", "Z99", "XXI", "Factors influencing health status"),
)


@dataclass(frozen=True)
class ICDNode:
    code: str
    description: str = ""
    category: str = ""
    parent: str = ""
    chapter: str = ""
    chapter_name: str = ""
    ancestors: tuple[str, ...] = ()


def normalize_icd_code(code: object) -> str:
    """Normalize ICD-10-CM code punctuation for comparisons.

    MIMIC stores ICD-10 codes without decimals, while protocol text often
    includes decimals.  ICD-10-CM decimal placement is after the first 3 chars.
    """
    if code is None:
        return ""
    text = str(code).strip().upper().replace(" ", "")
    if not text:
        return ""
    text = text.replace(".", "")
    if len(text) > 3:
        text = f"{text[:3]}.{text[3:]}"
    return text


def compact_icd_code(code: object) -> str:
    return normalize_icd_code(code).replace(".", "")


def _chapter_key(code: str) -> str:
    compact = compact_icd_code(code)
    return compact[:3]


def _in_range(key: str, start: str, end: str) -> bool:
    return start <= key <= end


def chapter_for_code(code: str) -> tuple[str, str]:
    key = _chapter_key(code)
    if len(key) < 3:
        return "", ""
    for start, end, chapter, name in ICD10_CHAPTERS:
        if _in_range(key, start, end):
            return chapter, name
    return "", ""


def category_for_code(code: str) -> str:
    norm = normalize_icd_code(code)
    return norm[:3] if len(norm) >= 3 else norm


def parent_for_code(code: str) -> str:
    norm = normalize_icd_code(code)
    if "." not in norm:
        return category_for_code(norm)
    suffix = norm.split(".", 1)[1]
    if len(suffix) <= 1:
        return category_for_code(norm)
    return f"{norm[:3]}.{suffix[:-1]}"


def ancestors_for_code(code: str) -> tuple[str, ...]:
    norm = normalize_icd_code(code)
    if not norm:
        return ()
    category = category_for_code(norm)
    ancestors = [category]
    if "." in norm:
        suffix = norm.split(".", 1)[1]
        for i in range(1, len(suffix)):
            ancestors.append(f"{category}.{suffix[:i]}")
    return tuple(dict.fromkeys(ancestors))


class ICDHierarchy:
    def __init__(self, nodes: dict[str, ICDNode] | None = None):
        self.nodes = nodes or {}

    @classmethod
    def from_codes_file(cls, path: str | Path) -> "ICDHierarchy":
        """Load CDC/CMS ICD-10-CM code-description text files.

        Expected rows start with a code followed by whitespace and a description,
        for example: ``E780 Pure hypercholesterolemia``.
        """
        nodes: dict[str, ICDNode] = {}
        with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                raw_code = parts[0]
                code = normalize_icd_code(raw_code)
                if not CODE_RE.match(code):
                    continue
                desc = parts[1].strip() if len(parts) > 1 else ""
                nodes[code] = build_node(code, desc)
        return cls(nodes)

    @classmethod
    def from_codes(cls, codes: list[str] | set[str] | tuple[str, ...]) -> "ICDHierarchy":
        return cls({normalize_icd_code(code): build_node(str(code)) for code in codes})

    def node(self, code: str) -> ICDNode:
        norm = normalize_icd_code(code)
        return self.nodes.get(norm) or build_node(norm)

    def relation(self, left: str, right: str) -> str:
        left_node = self.node(left)
        right_node = self.node(right)
        if not left_node.code or not right_node.code:
            return "unknown"
        if left_node.code == right_node.code:
            return "exact"
        if left_node.category and left_node.category == right_node.category:
            return "parent"
        if left_node.chapter and left_node.chapter == right_node.chapter:
            return "chapter"
        return "unrelated"

    def relevance(self, prediction: str, target: str, parent_weight: float, chapter_weight: float) -> float:
        relation = self.relation(prediction, target)
        if relation == "exact":
            return 1.0
        if relation == "parent":
            return parent_weight
        if relation == "chapter":
            return chapter_weight
        return 0.0

    def distance(self, prediction: str, target: str) -> int | None:
        relation = self.relation(prediction, target)
        if relation == "unknown":
            return None
        return {"exact": 0, "parent": 1, "chapter": 2, "unrelated": 3}[relation]


def build_node(code: str, description: str = "") -> ICDNode:
    norm = normalize_icd_code(code)
    chapter, chapter_name = chapter_for_code(norm)
    return ICDNode(
        code=norm,
        description=description,
        category=category_for_code(norm),
        parent=parent_for_code(norm),
        chapter=chapter,
        chapter_name=chapter_name,
        ancestors=ancestors_for_code(norm),
    )


def best_hierarchical_relevance(
    prediction: str,
    targets: list[str] | set[str] | tuple[str, ...],
    hierarchy: ICDHierarchy,
    parent_weight: float,
    chapter_weight: float,
) -> tuple[float, str, int | None]:
    best_score = 0.0
    best_relation = "unrelated"
    best_distance: int | None = None

    for target in targets:
        score = hierarchy.relevance(prediction, target, parent_weight, chapter_weight)
        distance = hierarchy.distance(prediction, target)
        relation = hierarchy.relation(prediction, target)
        if score > best_score or best_distance is None or (
            score == best_score and distance is not None and distance < best_distance
        ):
            best_score = score
            best_relation = relation
            best_distance = distance

    return best_score, best_relation, best_distance


def apply_hierarchy_boost(
    code_scores: dict[str, float],
    hierarchy: ICDHierarchy,
    parent_weight: float,
    chapter_weight: float,
) -> dict[str, float]:
    """Smooth code scores across nearby ICD nodes without using labels."""
    normalized = {normalize_icd_code(code): float(score) for code, score in code_scores.items()}
    boosted: dict[str, float] = {}

    for code, base_score in normalized.items():
        node = hierarchy.node(code)
        total = base_score
        for other_code, other_score in normalized.items():
            if other_code == code:
                continue
            other_node = hierarchy.node(other_code)
            if node.category and node.category == other_node.category:
                total += other_score * parent_weight
            elif node.chapter and node.chapter == other_node.chapter:
                total += other_score * chapter_weight
        boosted[code] = total

    return boosted
