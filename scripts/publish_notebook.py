"""Turn a notebook from _notebooks/ into a Jekyll post (or draft) for this website.

Usage:
    uv run scripts/publish_notebook.py _notebooks/<post>/<post>.ipynb [--draft]

The first cell of the notebook must be a raw cell holding the post's Jekyll front matter, between two `---` lines.
To publish (i.e. without --draft), that front matter needs a `date: YYYY-MM-DD` line: it determines the file name and
hence the URL of the post. The notebook's file name is used as the post's slug.

The notebook is not executed: its saved outputs are what ends up in the post. Figures are extracted to
assets/img/<post>/. Cells can be hidden with the tags `remove_cell`, `remove_input` (show only the output) and
`remove_output` (show only the code), and `collapse_input` folds a cell's code behind a "Show code" toggle.
"""

# This is a standalone script, not a module of a package.
# ruff: noqa: INP001

import argparse
import re
from pathlib import Path

import nbformat
from nbconvert import MarkdownExporter
from nbformat.v4 import new_markdown_cell
from traitlets.config import Config

REPO_ROOT = Path(__file__).resolve().parent.parent
POSTS_DIR = REPO_ROOT / "_posts"
DRAFTS_DIR = REPO_ROOT / "_drafts"
IMAGES_URL = "/assets/img"
GENERATED_IMAGE_GLOB = "output_*"  # file names nbconvert gives to extracted figures

FRONT_MATTER_PATTERN = re.compile(r"\A---\n.*\n---\Z", re.DOTALL)
DATE_PATTERN = re.compile(r"^date:\s*(\d{4}-\d{2}-\d{2})\s*$", re.MULTILINE)
CODE_BLOCK_PATTERN = re.compile(r"^```.*?^```$", re.DOTALL | re.MULTILINE)
LIQUID_PATTERN = re.compile(r"\{\{|\{%")
HTML_OUTPUT_PATTERN = re.compile(r"^<div>\n.*?^</div>$", re.DOTALL | re.MULTILINE)
TOGGLE_TEMPLATE = '<details markdown="1">\n<summary>Show code</summary>\n\n```{language}\n{code}\n```\n\n</details>'


def pop_front_matter(notebook: nbformat.NotebookNode, notebook_path: Path) -> str:
    """Remove the front matter cell from the notebook and return its contents.

    Args:
        notebook: The notebook, of which the first cell should hold the front matter.
        notebook_path: Path of the notebook, used in the error message.

    Returns:
        The front matter, including the enclosing `---` lines.

    Raises:
        SystemExit: If the first cell is not a raw cell with front matter.
    """
    first_cell = notebook.cells[0] if notebook.cells else None
    if first_cell is None or first_cell.cell_type != "raw" or not FRONT_MATTER_PATTERN.match(first_cell.source.strip()):
        msg = f"{notebook_path}: the first cell must be a raw cell with the post's front matter between '---' lines."
        raise SystemExit(msg)
    notebook.cells.pop(0)
    return first_cell.source.strip()


def collapse_tagged_inputs(notebook: nbformat.NotebookNode) -> None:
    """Fold the code of cells tagged `collapse_input` behind a "Show code" toggle, in place.

    The code moves into a collapsible <details> block, in a markdown cell placed right before its cell, and the cell's
    input is removed: its output stays visible. The `markdown="1"` attribute makes kramdown, Jekyll's markdown parser,
    render the code block inside that HTML element.

    Args:
        notebook: The notebook, which is modified in place (the file on disk is not touched).
    """
    language = notebook.metadata.get("language_info", {}).get("name", "")
    cells = []
    for cell in notebook.cells:
        tags = cell.metadata.get("tags", [])
        if cell.cell_type == "code" and "collapse_input" in tags and "remove_cell" not in tags:
            cells.append(new_markdown_cell(TOGGLE_TEMPLATE.format(language=language, code=cell.source)))
            cell.metadata["tags"] = [*tags, "remove_input"]
        cells.append(cell)
    notebook.cells = cells


def to_markdown(notebook: nbformat.NotebookNode, images_url: str) -> tuple[str, dict[str, bytes]]:
    """Convert the notebook to markdown, extracting its figures.

    Args:
        notebook: The notebook to convert (without front matter cell).
        images_url: URL folder under which the figures will be served, e.g. /assets/img/<post>.

    Returns:
        The markdown body, and a mapping from each figure's URL to its contents.
    """
    config = Config()
    config.TagRemovePreprocessor.enabled = True
    config.TagRemovePreprocessor.remove_cell_tags = {"remove_cell"}
    config.TagRemovePreprocessor.remove_input_tags = {"remove_input"}
    config.TagRemovePreprocessor.remove_all_outputs_tags = {"remove_output"}
    body, resources = MarkdownExporter(config=config).from_notebook_node(
        notebook, resources={"output_files_dir": images_url}
    )
    return body, resources.get("outputs", {})


def remove_blank_lines_in_html(body: str) -> str:
    """Remove blank lines inside HTML outputs, such as pandas tables, as markdown may end an HTML block at a blank line.

    Args:
        body: The markdown body.

    Returns:
        The body with compacted HTML outputs.
    """
    return HTML_OUTPUT_PATTERN.sub(lambda match: re.sub(r"\n\s*\n", "\n", match.group(0)), body)


def protect_liquid(body: str) -> tuple[str, list[str]]:
    """Keep Jekyll's Liquid templating away from code that contains `{{` or `{%`.

    Code blocks containing such sequences are wrapped in raw tags. Occurrences outside code blocks are returned so
    they can be reported, as wrapping prose or math could break the post's excerpt.

    Args:
        body: The markdown body.

    Returns:
        The protected body, and the lines outside code blocks that still contain Liquid syntax.
    """
    outside_code = CODE_BLOCK_PATTERN.sub("", body)
    unprotected = [line for line in outside_code.splitlines() if LIQUID_PATTERN.search(line)]

    def wrap(match: re.Match[str]) -> str:
        block = match.group(0)
        return f"{{% raw %}}\n{block}\n{{% endraw %}}" if LIQUID_PATTERN.search(block) else block

    return CODE_BLOCK_PATTERN.sub(wrap, body), unprotected


def target_path(front_matter: str, slug: str, notebook_path: Path, *, draft: bool) -> Path:
    """Return the path of the post or draft to write.

    Args:
        front_matter: The post's front matter.
        slug: The post's slug.
        notebook_path: Path of the notebook, used in the error message.
        draft: Whether to write a draft instead of a post.

    Returns:
        _drafts/<slug>.md for a draft, _posts/<date>-<slug>.md for a post.

    Raises:
        SystemExit: If a post is requested, but the front matter has no date.
    """
    if draft:
        return DRAFTS_DIR / f"{slug}.md"
    date = DATE_PATTERN.search(front_matter)
    if date is None:
        msg = f"{notebook_path}: add a 'date: YYYY-MM-DD' line to the front matter to publish (or use --draft)."
        raise SystemExit(msg)
    return POSTS_DIR / f"{date.group(1)}-{slug}.md"


def write_images(images: dict[str, bytes], slug: str) -> None:
    """Write the extracted figures, replacing those of an earlier run (hand-made images in the folder are kept).

    Args:
        images: Mapping from each figure's URL to its contents.
        slug: The post's slug, which is also the name of its image folder.
    """
    for old_image in (REPO_ROOT / IMAGES_URL.lstrip("/") / slug).glob(GENERATED_IMAGE_GLOB):
        old_image.unlink()
    for url, data in images.items():
        image_path = REPO_ROOT / url.lstrip("/")
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(data)


def main() -> None:
    """Convert the notebook given on the command line into a post or draft."""
    parser = argparse.ArgumentParser(description="Turn a notebook from _notebooks/ into a Jekyll post or draft.")
    parser.add_argument("notebook", type=Path, help="path to the notebook, e.g. _notebooks/<post>/<post>.ipynb")
    parser.add_argument("--draft", action="store_true", help="write to _drafts/ (not published) instead of _posts/")
    args = parser.parse_args()

    notebook_path: Path = args.notebook.resolve()
    slug = notebook_path.stem
    notebook = nbformat.read(notebook_path, as_version=4)
    front_matter = pop_front_matter(notebook, notebook_path)
    post_path = target_path(front_matter, slug, notebook_path, draft=args.draft)
    collapse_tagged_inputs(notebook)

    body, images = to_markdown(notebook, images_url=f"{IMAGES_URL}/{slug}")
    body, unprotected = protect_liquid(remove_blank_lines_in_html(body))
    write_images(images, slug)
    post_path.parent.mkdir(exist_ok=True)
    post_path.write_text(f"{front_matter}\n\n{body.strip()}\n", encoding="utf-8")

    report = [f"Wrote {post_path.relative_to(REPO_ROOT)} and {len(images)} figure(s) in {IMAGES_URL}/{slug}/"]
    if not args.draft:
        draft_path = DRAFTS_DIR / f"{slug}.md"
        if draft_path.exists():
            draft_path.unlink()
            report.append(f"Removed the draft {draft_path.relative_to(REPO_ROOT)}, which this post replaces.")
        report.extend(
            f"Warning: {other.relative_to(REPO_ROOT)} has the same slug, probably from an earlier date: remove it."
            for other in POSTS_DIR.glob(f"*-{slug}.md")
            if other != post_path
        )
    if "$" in body and not re.search(r"^mathjax:\s*true\s*$", front_matter, re.MULTILINE):
        report.append("Warning: the post seems to contain math, but its front matter lacks 'mathjax: true'.")
    report.extend(f"Warning: Liquid syntax outside code, wrap it in {{% raw %}} tags: {line}" for line in unprotected)
    print("\n".join(report))  # noqa: T201


if __name__ == "__main__":
    main()
