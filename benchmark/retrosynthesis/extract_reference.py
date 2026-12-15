"""Recover Appendix D of the dated Edison report and verify the recovered bytes."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from pdfminer.high_level import extract_pages
from pdfminer.layout import LTChar

# Upstream pinned the December 11, 2026 report. The live URL now serves a December 12
# revision (PDF CreationDate D:20261212190647Z), so the original hash no longer matches.
# Appendix D is unchanged between the two: the December 12 file still extracts to the
# same 1,070 lines and the same PROGRAM digest, which is the checksum that actually
# guards the recovered program. Both papers are accepted; PROGRAM remains the real gate.
PAPERS = {
    "7e27d3abbb4781b8c6495b8ba2a9eb45ff056bcff025741339b8ef8fcd2ab8bc": "2026-12-11",
    "04c82353b417c5b7277d958de9a076f20c1747079528ca3669804c6027cbf908": "2026-12-12",
}
PROGRAM = "b53071e70e15afd5d695ed0d640360864134d56e40a3a8d43157a9e7a3558130"


def characters(node):
    if isinstance(node, LTChar):
        yield node
    elif hasattr(node, "__iter__"):
        for child in node:
            yield from characters(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    edition = PAPERS.get(hashlib.sha256(args.paper.read_bytes()).hexdigest())
    if edition is None:
        parser.error("Expected the December 11 or December 12, 2026 technical report")
    lines = []
    for page in extract_pages(args.paper, page_numbers=range(15, 28)):
        numbers = defaultdict(list)
        code = []
        for char in characters(page):
            font = char.fontname.split("+")[-1]
            if "Mono" in font:
                code.append(char)
            if font == "LMSans8-Regular" and char.x0 < 73 and char.get_text().isdigit():
                numbers[round(char.y0, 2)].append(char)
        for y, number in sorted(numbers.items(), reverse=True):
            line_no = "".join(c.get_text() for c in sorted(number, key=lambda c: c.x0))
            if int(line_no) != len(lines) + 1:
                raise ValueError("Nonconsecutive listing line numbers")
            line = ""
            for c in sorted((c for c in code if abs(c.y0-y) < 1), key=lambda c: c.x0):
                column = round((c.x0 - 78.75) / 3.597)
                line = line.ljust(column) + c.get_text()
            lines.append(line.rstrip())
    data = ("\n".join(lines) + "\n").encode()
    if hashlib.sha256(data).hexdigest() != PROGRAM:
        raise ValueError("Extracted program checksum mismatch")
    args.output.write_bytes(data)


if __name__ == "__main__":
    main()
