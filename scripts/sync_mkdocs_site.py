#!/usr/bin/env python3
"""Synchronize MyST manuscript chapters and zero-CDN standalone labs into MkDocs docs/.

Keeps ``manuscript/*.md`` and ``widgets/standalone/*.html`` as single sources of truth while
generating MkDocs Material compatible chapters (converting MyST dropdown admonitions to
pymdownx.details collapsible blocks and embedding interactive lab iframes).
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANUSCRIPT_DIR = ROOT / "manuscript"
WIDGETS_DIR = ROOT / "widgets" / "standalone"
DOCS_CHAPTERS_DIR = ROOT / "docs" / "chapters"
DOCS_LABS_DIR = ROOT / "docs" / "labs"

CHAPTER_EMBED_LAB = {
    "00_two_cultures.md": ("index.html", "The Post-Rate Optimization Atlas — 6-Lab Interactive Portal"),
    "01_local_smoothness_and_clipping.md": ("lab_01_cliff.html", "Lab 01: The 2/L Cliff, (L0, L1) Smoothness & Clipping"),
    "02_batch_size_and_wsd.md": ("lab_02_phase_wsd.html", "Lab 02: Critical Batch Size & WSD Phase Transitions"),
    "03_geometry_adam_muon.md": ("lab_03_rotated_geometry.html", "Lab 03: Rotated Geometry, 2/L Cliff & Preconditioning"),
    "04_architecture_as_preconditioning.md": ("lab_04_arch.html", "Lab 04: Architecture as Preconditioning"),
    "05_finite_sum_vs_streaming.md": ("lab_05_stream.html", "Lab 05: Finite-Sum vs. Infinite-Stream Data"),
    "06_post_rate_manifesto.md": ("lab_06_autopsy.html", "Lab 06: Empirical Telemetry Autopsy Viewer (JAX / Flax NNX)"),
}


def convert_myst_dropdowns(md_text: str) -> str:
    """Convert MyST ```` ```{admonition} Title\\n:class: dropdown\\n...\\n``` ```` blocks to pymdownx.details."""
    pattern = re.compile(
        r"```\{admonition\}\s*([^\n]+)\n:class:\s*dropdown\n(.*?)\n```",
        flags=re.DOTALL,
    )

    def _repl(match: re.Match[str]) -> str:
        title = match.group(1).strip()
        body = match.group(2).strip("\n")
        # Ensure standalone $$...$$ display math lines have blank lines before/after for pymdownx.arithmatex
        raw_lines = body.splitlines()
        spaced: list[str] = []
        for idx, line in enumerate(raw_lines):
            stripped = line.strip()
            is_display = stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4
            if is_display and spaced and spaced[-1].strip() != "":
                spaced.append("")
            spaced.append(line)
            if is_display and idx + 1 < len(raw_lines) and raw_lines[idx + 1].strip() != "":
                spaced.append("")
        indented = "\n".join(("    " + line if line.strip() else "") for line in spaced)
        kind = "abstract" if "Epistemic" in title else "note"
        return f'??? {kind} "{title}"\n{indented}'

    return pattern.sub(_repl, md_text)


def clean_heading_math(md_text: str) -> str:
    """Replace inline LaTeX in Markdown headings with crisp Unicode so MkDocs TOC links never show raw delimiters."""
    replacements = [
        ("$(L_0, L_1)$", "(L\u2080, L\u2081)"),
        ("$B_{\\text{crit}}$", "B_crit"),
        ("$2/L$", "2/L"),
        ("$L$", "L"),
        ("$\\mu$", "\u03bc"),
    ]
    out_lines = []
    for line in md_text.splitlines():
        if re.match(r"^#{1,3}\s+", line):
            for src, dst in replacements:
                line = line.replace(src, dst)
        out_lines.append(line)
    return "\n".join(out_lines)


def convert_chapter(filename: str, text: str) -> str:
    """Adapt a MyST chapter for MkDocs Material while preserving all LaTeX math and tables."""
    out = convert_myst_dropdowns(text)
    out = clean_heading_math(out)
    out = out.replace("../widgets/standalone/", "../labs/")

    if filename in CHAPTER_EMBED_LAB:
        lab_file, lab_title = CHAPTER_EMBED_LAB[filename]
        # Directory URLs in MkDocs place chapters at chapters/<slug>/index.html -> ../../labs/<file>
        embed_block = (
            '\n<div class="gcl-lab-embed">\n'
            '  <div class="gcl-lab-embed__bar">\n'
            f"    <span>Interactive Instrument &middot; {lab_title}</span>\n"
            f'    <a class="gcl-lab-embed__cta" href="../../labs/{lab_file}" target="_blank" rel="noopener">Open Full-Screen Instrument &nearr;</a>\n'
            "  </div>\n"
            f'  <iframe src="../../labs/{lab_file}" title="{lab_title}" loading="lazy"></iframe>\n'
            "</div>\n"
        )
        # Insert the embedded iframe right before the first collapsible drawer (or at end)
        drawer_pos = out.find("\n??? ")
        if drawer_pos != -1:
            out = out[:drawer_pos] + "\n" + embed_block + out[drawer_pos:]
        else:
            out = out.rstrip() + "\n" + embed_block

    return out.rstrip() + "\n"


def sync_all() -> None:
    DOCS_CHAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_LABS_DIR.mkdir(parents=True, exist_ok=True)

    for ch_path in sorted(MANUSCRIPT_DIR.glob("*.md")):
        raw = ch_path.read_text(encoding="utf-8")
        converted = convert_chapter(ch_path.name, raw)
        dest = DOCS_CHAPTERS_DIR / ch_path.name
        dest.write_text(converted, encoding="utf-8", newline="\n")
        print(f"Synced chapter: {dest.relative_to(ROOT)}")

    for html_path in sorted(WIDGETS_DIR.glob("*.html")):
        dest = DOCS_LABS_DIR / html_path.name
        shutil.copyfile(html_path, dest)
        print(f"Synced standalone lab: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    sync_all()
