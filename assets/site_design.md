# Site Design Blueprint

How this repository is structured so that **one set of Markdown files works two ways at once**:

1. **Browsable on GitHub**: every folder has a branded `README.md`, links resolve, badges render.
2. **Published as a polished site**: the same files build into a [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/) site, auto-deployed to GitHub Pages at a custom domain.

Follow this document to reproduce the "repo **and** live site from the same files" setup. It mirrors the layout used by the companion course repos (`information-security`, `statistics-probability`, `network-systems`, `data-analytics-python`), re-skinned in a **berry (#9B1B5F) + indigo (#3B4BA8)** palette so this course is instantly distinguishable from its siblings.

> [!NOTE]
> This file lives in `assets/` and is excluded from the built site (it's internal documentation, not a course page).

---

## 1. The core idea

A normal MkDocs project keeps docs in a `docs/` subfolder, which makes GitHub browsing awkward (everything nested under `docs/`). Instead, this repo builds **from the repository root** (`docs_dir: .`), so:

- The folders you see on GitHub (`01-notes/`, `02-exercises/`, …) **are** the site's content.
- Each folder's `README.md` is both the GitHub folder landing page **and** the site section index.

Two settings make links behave identically in both places:

| Setting | Value | Why |
| --- | --- | --- |
| `docs_dir` | `.` | Build from repo root, not `docs/` |
| `use_directory_urls` | `false` | URLs mirror file paths, so relative `.md` links map 1:1 to `.html` |

---

## 2. Repository structure

```
machine-learning/
├── .github/workflows/deploy.yml   # CI: validate + build + deploy to GitHub Pages
├── 01-notes/            # 36 topic notes (one .md per concept) + README index
├── 02-exercises/        # 10 practice sets, one per module + README index
├── 03-quiz/             # Static quiz app (own index.html, owns this URL path)
├── 04-projects/         # 12 lab folders: README + standard-library Python + seeded data
├── 05-resources/        # Only README.md is published; course material stays local
│   ├── .gitignore       # Ignores everything except itself and README.md
│   └── README.md
├── assets/
│   ├── banner.svg       # Hero banner embedded on every section README
│   ├── images/          # favicon.svg, ml-logo.svg
│   ├── stylesheets/extra.css   # Brand theme (berry + indigo)
│   ├── javascripts/extra.js    # Cross-site hub buttons in the right rail
│   └── site_design.md   # ← this file (excluded from build)
├── overrides/           # MkDocs theme custom_dir (theme tweaks)
├── tools/
│   ├── finalize.py      # Idempotent pre-build fixer (see §8)
│   └── validate_quiz.py # Quiz-bank checker, run in CI (see §10)
├── index.md             # Site home page (REQUIRED at root, docs_dir=.)
├── README.md            # GitHub landing page (excluded from build)
├── 01-notes.md … 04-projects.md   # Root "shortcut" pages → deep-link to live site
├── mkdocs.yml           # Site config (REQUIRED at root)
└── requirements.txt     # Build deps for the site (used by CI)
```

**Load-bearing files that cannot be hidden or moved:** `.github/`, `mkdocs.yml`, `index.md`, `requirements.txt`, `assets/`, `overrides/`, `tools/`, and the content folders. Hiding any of them via `.gitignore` breaks the deploy.

> Note: the projects use **only the Python standard library**, so `requirements.txt` holds just the site-build packages (mkdocs-material + plugins). Learners need nothing installed to run the labs.

---

## 3. MkDocs configuration (`mkdocs.yml` essentials)

```yaml
site_name: Machine Learning
site_url: https://ijk37.com/machine-learning/
repo_url: https://github.com/ijk37/machine-learning

docs_dir: .                       # build from repo root
site_dir: ../machine-learning-site   # local builds go OUTSIDE the repo
use_directory_urls: false         # links map 1:1 to file paths

exclude_docs: |                   # keep these OUT of the built site
  /README.md                      # the GitHub landing page; index.md is the site home
  mkdocs.yml
  requirements.txt
  .gitignore
  tools/**
  assets/site_design.md
  05-resources/**                 # exclude the folder …
  !05-resources/README.md         # … but re-include just its README (negation)
  01-notes.md                     # root shortcut pages are GitHub-only
  02-exercises.md
  03-quiz.md
  04-projects.md
  03-quiz/README.md               # the quiz app's index.html owns that URL
  **/__pycache__/**               # bytecode from running the project scripts

theme:
  name: material
  custom_dir: overrides
  logo: assets/images/ml-logo.svg
  favicon: assets/images/favicon.svg
  palette:                        # light + dark, both using custom brand colors
    - media: "(prefers-color-scheme: light)"
      scheme: default
      primary: custom
      accent: custom
    - media: "(prefers-color-scheme: dark)"
      scheme: slate
      primary: custom
      accent: custom
  features:
    - navigation.indexes          # a folder's README.md becomes that section's index
    - navigation.instant
    - navigation.top
    - toc.follow

plugins:
  - same-dir                      # REQUIRED when docs_dir: .
  - search
  - callouts                      # renders GitHub-style > [!NOTE] as admonitions

markdown_extensions:
  - admonition
  - attr_list                     # enables { .class } on links → the home-page cards
  - md_in_html                    # lets Markdown links inside <div markdown> get rewritten
  - sane_lists                    # a list that starts at 2. keeps its number
  - tables
  - pymdownx.superfences
  - pymdownx.tasklist: { custom_checkbox: true }   # project checkpoints
  - toc: { permalink: true }
```

Key plugin/extension roles:

- **`same-dir`**: required for `docs_dir: .`, otherwise the build errors.
- **`callouts`**: so `> [!NOTE]`, `> [!TIP]`, `> [!WARNING]` (quotes on GitHub) become styled admonitions on the site. One syntax, both platforms.
- **`md_in_html` + `<div markdown>`**: MkDocs rewrites Markdown links to `.html`, but **not** raw `<a href="x.md">`. So all navigation must be **Markdown links inside a `markdown`-enabled div**, never raw HTML anchors (see §8).
- **`attr_list`**: lets `[Text](url){ .ml-card }` become styled cards on the home page.
- **`sane_lists`**: Python-Markdown otherwise renumbers an ordered list from 1 whatever its first number, which breaks exercise answers and tasks that continue a list after a code block. Indent a sub-list **4 spaces** under its item: Python-Markdown does not nest a 3-space sub-list, and with `sane_lists` it runs into the item's text.
- **`navigation.indexes`**: turns each `README.md` into its folder's index, so section URLs are clean directories.

> [!IMPORTANT]
> Worked numbers (impurity values, Naive Bayes products, distances, a backpropagation step) are written inside fenced `text` code blocks, **not** LaTeX. That keeps them identical on GitHub and on the site with no MathJax dependency. Diagrams are ASCII art in `text` blocks for the same reason.

---

## 4. Branding & theme

**Palette** (defined once as CSS variables in `assets/stylesheets/extra.css`, wired into Material's own variables). Every pairing below was contrast-checked against WCAG AA for the text sizes it's used at.

```css
:root {
  --ml-berry:         #9B1B5F;   /* primary: header, h1, table headers */
  --ml-berry-dark:    #5E0F3A;   /* badge labels, deep accents */
  --ml-berry-bright:  #C2307E;   /* hover states */
  --ml-berry-light:   #E472AE;   /* dark-mode h1 */
  --ml-indigo:        #3B4BA8;   /* accent: links, h2 underline */
  --ml-indigo-deep:   #2A3680;
  --ml-indigo-bright: #8E9CF0;   /* dark-mode links */
  --ml-indigo-soft:   #C3CAF7;
  --ml-ink:           #1C1219;

  --md-primary-fg-color: #9B1B5F;   /* Material header/nav/footer */
  --md-accent-fg-color:  #3B4BA8;   /* links/hover */
}
[data-md-color-scheme="slate"] { /* dark-mode overrides: links and accent #8E9CF0 */ }
```

Why this palette: the other courses on the Data Science & AI hub own greens, blues, a violet (Statistics & Probability, #5B2A86) and a teal (Reinforcement Learning, #0c93a8), and Information Security owns ember red + steel blue. A **deep berry magenta** is unused across the portfolio and stays readable on white, and **indigo** gives a cool link color that pairs with it without drifting into the hub's blues.

Reusable brand elements:

- **Hero banner**: `assets/banner.svg` (berry gradient, indigo bottom bar, a faint pattern of numbers, and a small neural-network motif with 3 inputs, 4 hidden units and 2 outputs), embedded as a Markdown image at the top of every section README.
- **Home-page cards**: `attr_list` links with `.ml-card .ml-card-<name>` classes inside `.ml-hero-grid`; each card gets a colored left border. Add a card by adding one line in `index.md` and one `.ml-card-<name>` rule in `extra.css`.
- **Part chips**: `.ml-part-data` / `.ml-part-class` / `.ml-part-models` inline spans that tag each module as Data, Classification, or Models in the home-page module table.
- **Badges**: [shields.io](https://shields.io) `for-the-badge` style. The prominent **"View the Live Site"** badge uses indigo `#3B4BA8` for the label and berry `#9B1B5F` for the message, with a 🧠 mark. It sits under the banner on every README. Section badges use berry or indigo on `#5E0F3A`.
- **Indigo H2 underlines, berry table headers**: small `extra.css` touches that make plain Markdown pages look designed.

---

## 5. Home page (`index.md`)

- Front matter `hide: [navigation]` for a clean landing (no left tree on the home page).
- An `.ml-hero-grid` of cards (Notes, Exercises, Quiz Hub, Projects, Resources): the primary in-body navigation, so it works even when the sidebar is hidden.
- A **module table** tagged with the three part chips, and a **projects table**, which together state the course's arc from raw data to neural networks.
- Because `README.md` and `index.md` would collide, **`README.md` is excluded from the build** and `index.md` is the site home. Keep the two in rough sync by hand.

---

## 6. Two-way navigation pattern

Every section `README.md` starts with the same block:

```markdown
# 📘 Section Title

<div align="center" markdown>

![Machine Learning](../assets/banner.svg)

[![View the live site — ijk37.com](…theme badge…)](https://ijk37.com/machine-learning/)

<img src="…section badge…" alt="Section">

[Home](../index.md) | [Notes](../01-notes/README.md) | [Exercises](../02-exercises/README.md) | [Quiz Hub](../03-quiz/) | [Projects](../04-projects/README.md)

</div>
```

Rules that keep it working in **both** GitHub and the site:

- `<div align="center" markdown>`: the `markdown` attribute is what lets MkDocs process (and rewrite) the links inside.
- **Banner and nav are Markdown**, not raw HTML `<a>`/`<img>`. Raw HTML links are **not** rewritten and would 404 on the site.
- Links use relative paths; with `use_directory_urls: false` they map straight to the built `.html`.

Each **note** ends with a link to its module's exercise set (and project, where one exists) plus ⬅️ Previous / ➡️ Next links. Each **exercise set** opens with links back to the module's notes.

---

## 7. Special folders

**`03-quiz/` (static app owns its URL).** It has its own `index.html`, so the site nav points at `03-quiz/index.html` and other pages link to `../03-quiz/`. Its `README.md` is excluded from the build (it would conflict with `index.html`). See §10 for the engine.

**`04-projects/` (one lab per folder).** Every project folder holds a `README.md` (the brief, background, tasks, checkpoints, and expected output), a **standard-library Python** reference implementation, a `make_data.py` that regenerates the project's invented datasets from a fixed seed, and the data files themselves. The capstone adds a `report-template.md`, linked from its README:

```
NN-project-name/
├── README.md          # brief + tasks + checkpoints + expected output (a site page)
├── make_data.py       # regenerates the data files, identically, from seed 37
├── *.csv / *.txt      # the generated data the script reads
└── <lab>.py           # reference script: subcommands, demo, selftest
```

The Markdown files are the site's pages. Scripts and data are copied into the built site as plain static files (outside the navigation, so they can be downloaded directly) and stay browsable on GitHub. Every script has been run, and the output quoted in its README is real: rerun the demo and compare line by line. Files the scripts write go to `output/` folders, which `.gitignore` keeps out of the repo.

**`05-resources/` (publish one page, hide the rest).** The folder holds the original lecture slides, study guides, and assignment briefs. An inner `05-resources/.gitignore` ignores **everything** except itself and `README.md`, so no course file can be committed by accident. The build publishes **only** `README.md` via the `exclude_docs` negation.

**Root shortcut pages (`01-notes.md` … `04-projects.md`).** GitHub-only mini landing pages (excluded from the build) that show the "View the Live Site" badge plus a button deep-linking to that section on the live site.

---

## 8. `tools/finalize.py`: the idempotent fixer

Runs **before each build** (locally and in CI) and self-corrects. It's idempotent, so it's safe to run repeatedly. It:

1. **Ensures the branded header** (banner + live-site badge + "Project NN · Hands-on Lab" badge + nav) exists on every project README, inserting it after the H1 if a README is missing it.
2. Converts raw-HTML nav (`<a href="x.md"><img></a>`, banner `<img>`) into **Markdown** links and images.
3. Adds the `markdown` attribute to centered `<div align="center">` nav blocks.
4. Retargets root-home links to `index.md` (depth-aware), since `README.md` is excluded.
5. Points quiz-README links at the quiz app (`03-quiz/README.md` → `03-quiz/`).

Run it with `python tools/finalize.py`, then `python -m mkdocs build`.

---

## 9. Deployment (GitHub Actions → Pages → custom domain)

**Workflow** `.github/workflows/deploy.yml`: on push to `main`, it checks out, runs `pip install -r requirements.txt`, `python tools/finalize.py`, `python tools/validate_quiz.py`, and `mkdocs build --site-dir _site`, then `upload-pages-artifact` + `deploy-pages`. It needs `permissions: { pages: write, id-token: write }`. A broken quiz bank fails the build before anything deploys.

**One-time setup:**

1. GitHub → **Settings → Pages → Build and deployment → Source = "GitHub Actions"** (⚠️ *not* "Deploy from a branch").
2. Add `_site/` and `/site/` to `.gitignore` (never commit the build output).

**Custom domain.** The domain `ijk37.com` is set on the **user site** repo (`<user>.github.io`), and GitHub Pages **cascades the user domain to every project site** on the account, so this project is served at `https://ijk37.com/machine-learning/`. **No `CNAME` file is needed here.** Set `site_url` to the real URL so sitemaps and canonical links use it, and set the repo's **About → Website** field to that URL.

---

## 10. Reusable quiz engine (`03-quiz/`)

A self-contained, dependency-free quiz engine (plain HTML + CSS + JS) that runs from static files. A topic **hub** (`index.html`, card grid) plus a **quiz engine** (`quiz.html`, run via `?topic=<id>`). Each attempt draws a **random subset** from a larger **pool**; answer options are **reshuffled every render** (kills position bias); a sidebar gives a question navigator, elapsed timer, and Finish button; results show score, percentage, grade, and time plus a full per-question review.

**File structure:**

```
03-quiz/
├── index.html                 # hub → links to quiz.html?topic=<id>
├── quiz.html                  # engine: all logic + inline styling
├── data.js                    # TOPICS, QUIZ_CONFIG, QUESTIONS = {}, module 01
├── data-02.js … data-10.js    # one file per module (modules 02–10)
├── data-mixed-1.js … -3.js    # cumulative mixed quizzes built from the pools
└── README.md
```

**Data format:**

```js
const TOPICS = [ { id: "01", title: "Foundations of Data Mining" }, { id: "mixed-1", title: "Mixed 1 · Data (Modules 01–04)" } ];
const QUIZ_CONFIG = { defaultAttempt: 15, attempt: { "mixed-1": 30, "mixed-2": 30, "mixed-3": 40 } };
const QUESTIONS = {};
QUESTIONS["01"] = [
  { q: "Question?", options: ["A","B","C","D"], answer: 1, explain: "Why B is correct." },
];
```

The banks hold 318 questions (30–35 per module). The stored position of each correct answer is spread across all four options, and the engine reshuffles the options anyway.

**Script load order** (in both `index.html` and `quiz.html`): `data.js` → `data-02.js` … `data-10.js` → `data-mixed-*.js` **last** (so mixed quizzes sample the full pools) → the inline engine `<script>`.

**Theme:** dark, inline in each HTML `<style>`: near-black plum backgrounds (`#120A10`, `#1C1219`) with berry and indigo accents matching the site brand.

**Validation:** `python tools/validate_quiz.py` checks that every question has `q/options/answer/explain`, that `0 ≤ answer < options.length`, that every TOPICS id has a bank, and that script order is correct. CI runs it on every push.

---

## 11. Replicate this in a new repo: checklist

1. **Content first.** Put `README.md` in each top-level content folder; write `index.md` as the home page.
2. **Add MkDocs config.** `mkdocs.yml` with `docs_dir: .`, `use_directory_urls: false`, `same-dir` + `callouts` plugins, `md_in_html` + `attr_list` + `sane_lists`, custom palette. `requirements.txt` with `mkdocs-material`, `mkdocs-callouts`, `mkdocs-same-dir`.
3. **Brand it.** Copy `assets/` (banner, `extra.css` variables, favicon and logo); adjust colors and the live-site badge URL.
4. **Standardize navigation.** Every README uses the `<div align="center" markdown>` block with Markdown (not raw-HTML) links, the banner, and the live-site badge.
5. **Add `tools/finalize.py`** (and `tools/validate_quiz.py` if there's a quiz) and run them before building.
6. **Add the CI workflow** and set **Pages Source = GitHub Actions**.
7. **Wire the domain** (user-site cascade) and set `site_url` plus the repo's About → Website field.
8. **Verify:** `python tools/finalize.py && python tools/validate_quiz.py && python -m mkdocs build` with **zero warnings**, then check the deployed nav, links, and the quiz app.

### Cross-site hub navigation

Each course site injects a vertical `.resource-sidebar-hub` button group into the MkDocs Material right sidebar, below the page table of contents. This keeps the course homepage card grid focused on course sections while still giving every page quick access to the portfolio home and the two learning-resource hubs.

The buttons are created by `assets/javascripts/extra.js` on page load and on Material instant-navigation updates:

- Home → `https://ijk37.com/`
- Data Science & AI → `https://ijk37.com/data-science-ai/`
- Cyber Security → `https://ijk37.com/cyber-security/`

The styling lives in `assets/stylesheets/extra.css`. The Home button uses the local course theme color (berry `#9B1B5F`); the two hub buttons use the portfolio hub colors: Data Science & AI `#34526b`, Cyber Security `#b4122e`.

**Where this course sits on the portfolio site:** under **Data Science & AI → Machine Learning**.
