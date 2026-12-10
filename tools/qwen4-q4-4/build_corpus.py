#!/usr/bin/env python3
"""Build the Q4-4 calibration and held-out text corpora from public text.

Sources (all public, open-source documentation and code):
  * the README.md of every crate in a Cargo registry source directory, one
    version per crate (the latest);
  * the standard-library modules of a Python installation (code and
    docstrings);
  * the licence texts in /usr/share/common-licenses.

A fixed share of the documents is wrapped as a chat, the form Gail's chats
take: a user turn asking about the document, then the document as the
assistant's answer, in Qwen4's template (its system line, and an empty
`<think></think>` block opening the answer, as with reasoning off).
`--plain-chatml` wraps them in bare ChatML turns instead (no system line,
no think block); that is the corpus the Q4-4 capture of 10 Dec 2026 used.

Documents are shuffled with a fixed seed and every eighth one is held out.
Each output file holds documents separated by the ASCII record separator
(0x1E), the input format of `qwen4-oracle-dump --tokenize`.

usage: build_corpus.py [--plain-chatml] CARGO_REGISTRY_SRC PYTHON_LIB OUT_DIR [MAX_CHARS]
"""
import os
import random
import re
import sys
from pathlib import Path

SEED = 20261210
MAX_DOC_CHARS = 12000  # long documents are cut so no single one dominates
CHAT_SHARE = 0.3
QUESTIONS = [
    "What does this project do?",
    "Explain the following documentation in your own words.",
    "Summarise the key points of this text.",
    "How would I use this?",
    "Walk me through this code.",
]


def crate_readmes(src: Path):
    latest = {}
    for d in sorted(src.iterdir()):
        m = re.match(r"(.+?)-(\d+\.\d+\.\d+.*)$", d.name)
        readme = d / "README.md"
        if not m or not readme.is_file():
            continue
        latest[m.group(1)] = readme  # sorted names: later versions win
    for name in sorted(latest):
        yield f"crate {name}", latest[name].read_text(errors="replace")


def python_modules(lib: Path):
    for f in sorted(lib.glob("*.py")):
        yield f"python {f.name}", f.read_text(errors="replace")


def licences(dir_: Path):
    if dir_.is_dir():
        for f in sorted(dir_.iterdir()):
            if f.is_file() and not f.is_symlink():
                yield f"licence {f.name}", f.read_text(errors="replace")


def chat(question: str, label: str, text: str, plain: bool) -> str:
    if plain:
        return (f"<|im_start|>user\n{question}\n\n{label}<|im_end|>\n"
                f"<|im_start|>assistant\n{text}<|im_end|>\n")
    return ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{question}\n\n{label}<|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>{text}<|im_end|>\n")


def main():
    args = sys.argv[1:]
    plain = "--plain-chatml" in args
    args = [a for a in args if a != "--plain-chatml"]
    if len(args) < 3:
        sys.exit(__doc__)
    src, lib, out = Path(args[0]), Path(args[1]), Path(args[2])
    max_chars = int(args[3]) if len(args) > 3 else 0
    docs = []
    for label, text in [*crate_readmes(src), *python_modules(lib), *licences(Path("/usr/share/common-licenses"))]:
        text = text.replace("\x1e", " ").strip()
        if len(text) < 800:
            continue
        docs.append((label, text[:MAX_DOC_CHARS]))
    rng = random.Random(SEED)
    rng.shuffle(docs)
    calib, held = [], []
    for i, (label, text) in enumerate(docs):
        if rng.random() < CHAT_SHARE:
            text = chat(rng.choice(QUESTIONS), label, text, plain)
        (held if i % 8 == 7 else calib).append((label, text))
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("calibration", calib), ("held-out", held)):
        if max_chars:
            kept, n = [], 0
            for d in part:
                if n >= max_chars:
                    break
                kept.append(d)
                n += len(d[1])
            part = kept
        (out / f"{name}.txt").write_text("\x1e".join(t for _, t in part))
        (out / f"{name}.index").write_text("".join(f"{l}\n" for l, _ in part))
        print(f"{name}: {len(part)} documents, {sum(len(t) for _, t in part)} characters")


if __name__ == "__main__":
    main()
