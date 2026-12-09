# Personal website

Source of [vincentwtrs.github.io](https://vincentwtrs.github.io), built with [Beautiful Jekyll](BEAUTIFUL_JEKYLL_README.md)
and GitHub Pages. Posts are written as Jupyter notebooks, in this same repository.

## Layout

| Path | Contents |
|---|---|
| `_notebooks/<post>/<post>.ipynb` | Source notebook of each post. Jekyll skips folders starting with `_` that it does not know. |
| `_drafts/`, `_posts/` | Markdown generated from the notebooks. Drafts are not published. |
| `assets/img/<post>/` | Images of each post, including the figures extracted from its notebook. |
| `pyproject.toml`, `uv.lock`, `scripts/` | Python environment and tooling, excluded from the site in `_config.yml`. |

## Writing a post

1. Set up the Python environment once with `uv sync`.
2. Create `_notebooks/<post>/<post>.ipynb`. The file name becomes the slug in the post's URL.
3. Make the first cell a **raw** cell with the post's front matter:

   ```yaml
   ---
   layout: post
   title: My Post
   subtitle: Something catchy
   tags: [machine learning]
   comments: false
   author: Vincent Wauters
   mathjax: true
   ---
   ```

4. Write and run the notebook as usual. Its saved outputs are what gets published: the notebook is not re-run.
5. Generate a draft:

   ```bash
   uv run scripts/publish_notebook.py _notebooks/<post>/<post>.ipynb --draft
   ```

6. When it is ready, add `date: YYYY-MM-DD` to the front matter and run the same command without `--draft`. This
   writes `_posts/<date>-<post>.md`, puts the figures in `assets/img/<post>/` and removes the draft.
7. Commit and push to `master`: GitHub Pages rebuilds the site.

Good to know:

* Make changes in the notebook, not in the generated markdown: re-running the script overwrites the post and its
  generated figures (`output_*` files). Hand-made images in `assets/img/<post>/` are kept.
* Tag a cell with `remove_cell` to leave it out, `remove_input` to show only its output, `remove_output` to show only
  its code, or `collapse_input` to fold its code behind a "Show code" toggle (its output stays visible).
* Hidden is not private: the repository is public, so anyone can read the notebooks on GitHub, tagged cells and saved
  outputs included. Keep secrets out of notebooks (read them from environment variables) and keep private data in
  git-ignored files.
* The conformalized quantile regression post predates this workflow: its markdown was edited by hand, so its notebook
  has no front matter cell and should not be run through the script as is.

## Previewing locally

With Ruby and Bundler set up, `bundle install` once, then `bundle exec jekyll serve --drafts` serves the site,
drafts included, at <http://localhost:4000>.
