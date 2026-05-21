import json
import re
import argparse
from tqdm import tqdm


# ─────────────────────────────────────────────
# 1. TEXT CLEANING
# ─────────────────────────────────────────────

def clean_text(text: str) -> str:
    # Remove page numbers like "- 3 -" or "Страница 3 из 10"
    text = re.sub(r"-\s*\d+\s*-", " ", text)
    text = re.sub(r"Страниц[а]?\s*\d+\s*(из\s*\d+)?", " ", text, flags=re.IGNORECASE)

    # Remove lines that are just dots/dashes (table of contents artifacts)
    text = re.sub(r"^[\.\-\_\s]{3,}$", "", text, flags=re.MULTILINE)

    # Remove repeated punctuation (e.g. ",,,,," or ".......")
    text = re.sub(r"([,\.;\:\!\?])\1{2,}", r"\1", text)

    # Remove lines that are just numbers (page artifacts)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)

    # Fix duplicate words in a row (e.g. "Поверхностное Поверхностное Поверхностное")
    text = re.sub(r"\b(\w{4,})\s+\1(\s+\1)+", r"\1", text)

    # Normalize whitespace and newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)

    # Remove very short lines (likely noise: headers, footers, single chars)
    lines = text.split("\n")
    lines = [l for l in lines if len(l.strip()) > 10 or l.strip() == ""]
    text = "\n".join(lines)

    return text.strip()


# ─────────────────────────────────────────────
# 2. SENTENCE-AWARE CHUNKING
# ─────────────────────────────────────────────

# Section header pattern used in Kazakhstan clinical protocols.
# Protocols use either Roman (I., II., III.) or Arabic (1., 2., 6.) numerals.
# Headers may appear mid-line (no preceding newline) in some extracted PDFs.
SECTION_HEADER_RE = re.compile(
    r'(?:(?:I{1,3}V?|VI{0,3}|VII|VIII|IX|X)|\d{1,2})'
    r'[\.\)]\s*'
    r'(ВВОДНАЯ\s+ЧАСТЬ|МЕТОДЫ[,\s]|ОРГАНИЗАЦИОННЫЕ|ПОКАЗАНИЯ|ДИАГНОСТИК|ЛЕЧЕНИ|КЛИНИЧЕСК)',
    re.IGNORECASE,
)

SECTION_LABELS = {
    "ВВОДНАЯ": "introduction",
    "МЕТОДЫ": "methods_diagnosis_treatment",
    "ДИАГНОСТИК": "methods_diagnosis_treatment",
    "ЛЕЧЕНИ": "methods_diagnosis_treatment",
    "ОРГАНИЗАЦИОННЫЕ": "organizational",
    "ПОКАЗАНИЯ": "indications",
    "КЛИНИЧЕСК": "clinical",
}


def detect_section(header: str) -> str:
    """Map a section header to a normalized label."""
    upper = header.upper()
    for keyword, label in SECTION_LABELS.items():
        if keyword in upper:
            return label
    return "other"


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split protocol text into (section_label, section_text) pairs."""
    matches = list(SECTION_HEADER_RE.finditer(text))
    if not matches:
        return [("unknown", text)]

    sections = []
    # Text before first section header
    if matches[0].start() > 0:
        sections.append(("preamble", text[:matches[0].start()].strip()))

    for i, match in enumerate(matches):
        label = detect_section(match.group(0))
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        if section_text:
            sections.append((label, section_text))

    return sections


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on Russian punctuation."""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


def chunk_sentences(sentences: list[str], max_words: int = 300, overlap_sents: int = 2) -> list[str]:
    """
    Build chunks from sentences with word-count limit and sentence-level overlap.
    This avoids cutting sentences in the middle.
    """
    chunks = []
    current = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())

        # If adding this sentence exceeds the limit, save current chunk
        if current_words + sent_words > max_words and current:
            chunks.append(" ".join(current))
            # Keep last `overlap_sents` sentences for context overlap
            current = current[-overlap_sents:]
            current_words = sum(len(s.split()) for s in current)

        current.append(sent)
        current_words += sent_words

    # Don't forget the last chunk
    if current:
        chunks.append(" ".join(current))

    return [c for c in chunks if len(c.strip()) > 50]


# ─────────────────────────────────────────────
# 2b. ICD CODE ANCHOR CHUNKS
# ─────────────────────────────────────────────

# Matches ICD codes like "E78.0", "S22.1", "O14.2", "G11" followed by description text.
ICD_LINE_RE = re.compile(
    r"(?<!\w)([A-Z]\d{2}(?:\.\d{1,2})?)\s+"  # ICD code
    r"([А-ЯЁа-яёA-Za-z][^\n]{5,120})",       # description (5–120 chars)
)


def extract_code_descriptions(intro_text: str, icd_codes: list[str]) -> dict[str, str]:
    """Extract ICD code → description mappings from the introduction section."""
    code_set = set(icd_codes)
    descriptions: dict[str, str] = {}
    for match in ICD_LINE_RE.finditer(intro_text):
        code, desc = match.group(1), match.group(2).strip()
        if code in code_set and code not in descriptions:
            descriptions[code] = desc
    return descriptions


def build_anchor_chunks(
    protocol_id: str,
    source_file: str,
    icd_codes: list[str],
    title: str,
    sections: list[tuple[str, str]],
) -> list[dict]:
    """Build one synthetic anchor chunk per ICD code.

    Combines the code, its description (from introduction), and the protocol title
    into a short, focused passage that serves as a strong retrieval target.
    """
    # Find the introduction section text to extract code descriptions
    intro_text = ""
    for sec_label, sec_text in sections:
        if sec_label == "introduction":
            intro_text += " " + sec_text
    descriptions = extract_code_descriptions(intro_text, icd_codes)

    anchors = []
    for code in icd_codes:
        desc = descriptions.get(code, "")
        text = f"{code}: {desc}. {title}." if desc else f"{code}. {title}."
        anchors.append({
            "chunk_id": f"{protocol_id}_anchor_{code}",
            "protocol_id": protocol_id,
            "source_file": source_file,
            "icd_codes": [code],  # single code — this is the key difference
            "chunk_index": -1,
            "total_chunks": -1,
            "section": "anchor",
            "text": text,
        })
    return anchors


# ─────────────────────────────────────────────
# 2c. BOILERPLATE FILTER
# ─────────────────────────────────────────────

BOILERPLATE_MARKERS = [
    "Одобрен Объединенной комиссией по качеству",
    "Объединенной комиссией по качеству медицинских услуг",
    "Министерства здравоохранения Республики Казахстан",
]


def is_boilerplate(text: str) -> bool:
    """Detect administrative boilerplate that appears at the start of every protocol."""
    prefix = text[:300]
    return any(marker in prefix for marker in BOILERPLATE_MARKERS)


# ─────────────────────────────────────────────
# 3. MAIN PIPELINE
# ─────────────────────────────────────────────

def process_dataset(input_path: str, output_path: str, max_words: int, overlap_sents: int,
                    filter_boilerplate: bool = True, section_aware: bool = False,
                    anchor_chunks: bool = False):
    total_records = 0
    total_chunks = 0
    total_anchors = 0
    skipped = 0
    filtered_boilerplate = 0

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        lines = fin.readlines()

        for line in tqdm(lines, desc="Processing protocols"):
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            protocol_id = record.get("protocol_id", "unknown")
            source_file = record.get("source_file", "")
            icd_codes   = record.get("icd_codes", [])
            raw_text    = record.get("text", "")
            # source_file has the real protocol name; title is usually just "Одобрен"
            title       = re.sub(r"\.pdf$", "", source_file, flags=re.IGNORECASE).strip() or record.get("title", "")

            if not raw_text:
                skipped += 1
                continue

            clean = clean_text(raw_text)
            sections = split_into_sections(clean) if section_aware else []

            if section_aware:
                all_chunks = []
                for sec_label, sec_text in sections:
                    for c in chunk_sentences(split_sentences(sec_text), max_words=max_words, overlap_sents=overlap_sents):
                        all_chunks.append((sec_label, c))
            else:
                flat_chunks = chunk_sentences(split_sentences(clean), max_words=max_words, overlap_sents=overlap_sents)
                all_chunks = [("unknown", c) for c in flat_chunks]

            # Filter boilerplate, then write with correct total_chunks count
            valid_chunks = [(s, c) for s, c in all_chunks if not (filter_boilerplate and is_boilerplate(c))]
            filtered_boilerplate += len(all_chunks) - len(valid_chunks)

            for i, (sec_label, chunk) in enumerate(valid_chunks):
                out_record = {
                    "chunk_id":     f"{protocol_id}_chunk_{i}",
                    "protocol_id":  protocol_id,
                    "source_file":  source_file,
                    "icd_codes":    icd_codes,
                    "chunk_index":  i,
                    "total_chunks": len(valid_chunks),
                    "section":      sec_label,
                    "text":         chunk,
                }
                fout.write(json.dumps(out_record, ensure_ascii=False) + "\n")
                total_chunks += 1

            # Generate code-specific anchor chunks
            if anchor_chunks and icd_codes:
                src_sections = sections if section_aware else split_into_sections(clean)
                for anchor in build_anchor_chunks(protocol_id, source_file, icd_codes, title, src_sections):
                    fout.write(json.dumps(anchor, ensure_ascii=False) + "\n")
                    total_anchors += 1

            total_records += 1

    print("\nPreprocessing complete!")
    print(f"   Protocols processed : {total_records}")
    print(f"   Records skipped     : {skipped}")
    print(f"   Boilerplate filtered: {filtered_boilerplate}")
    print(f"   Content chunks      : {total_chunks}")
    print(f"   Anchor chunks       : {total_anchors}")
    print(f"   Total output        : {total_chunks + total_anchors}")
    print(f"   Output saved to     : {output_path}")


# ─────────────────────────────────────────────
# 4. PREVIEW
# ─────────────────────────────────────────────

def preview(output_path: str, n: int = 3):
    print(f"\n── Preview: first {n} chunks ──")
    with open(output_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            rec = json.loads(line)
            print(f"\n[{rec['chunk_id']}]")
            print(f"  ICD codes : {rec['icd_codes']}")
            print(f"  Text      : {rec['text'][:300]}")


# ─────────────────────────────────────────────
# 5. ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",         default="data/corpus/protocols_corpus.jsonl")
    parser.add_argument("--output",        default="data/chunks.jsonl")
    parser.add_argument("--max_words",     type=int, default=300)
    parser.add_argument("--overlap_sents", type=int, default=2)
    parser.add_argument("--preview",       action="store_true")
    parser.add_argument("--no_filter_boilerplate", action="store_true",
                        help="Disable boilerplate chunk filtering")
    parser.add_argument("--section_aware", action="store_true",
                        help="Enable section-aware chunking (split by protocol sections first)")
    parser.add_argument("--anchor_chunks", action="store_true",
                        help="Generate one synthetic anchor chunk per ICD code per protocol")
    args = parser.parse_args()

    process_dataset(args.input, args.output, args.max_words, args.overlap_sents,
                    filter_boilerplate=not args.no_filter_boilerplate,
                    section_aware=args.section_aware,
                    anchor_chunks=args.anchor_chunks)

    if args.preview:
        preview(args.output)
