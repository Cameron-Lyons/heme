---
title: Website
description: How Heme's VitePress documentation site and compiler-generated API reference are built, checked, and published.
---

# Website

Heme's documentation lives in `docs/` and is built as a [VitePress](https://vitepress.dev/)
static site configured in `docs/.vitepress/config.mts`, with local full-text search,
Mermaid diagram rendering (`vitepress-plugin-mermaid`), and Blood syntax highlighting.

## Compiler-generated API reference

Nothing under `docs/api/` is checked into git (`docs/.gitignore` ignores `api/`).
Before every `npm run dev` and `npm run build`, `docs/scripts/build-api.mjs` runs:

```sh
blood map <all non-test .blood files under heme/, cuda/, apps/heme/> --docs
```

and splits the live compiler output into browsable subsystem pages under `docs/api/`:

- `index.md` — overview, doc-comment coverage stats, subsystem table, and `blood map` / `blood show` commands;
- `tensor.md` — `heme/error.blood` and `heme/tensor/**`;
- `graph.md` — `heme/graph/**` (IR, autodiff, runtime, and eager `Tape`);
- `nn.md` — `heme/nn/**`;
- `train.md` — `heme/train/**`;
- `io.md` — `heme/io/**`;
- `cuda.md` — `cuda/**`;
- `cli.md` — `apps/heme/**` (generated automatically when `apps/heme/` is present).

Because every signature and doc comment comes straight from `blood map --docs`,
updating a `///` comment in a `.blood` source file is all it takes to update the
published API reference.

## Local development

Install Blood `0.0.26` and Node.js 20+, then run from the repository root:

```sh
cd docs
npm ci
npm run dev
```

To run a production build (regenerating `docs/api/` and outputting static HTML to
`docs/.vitepress/dist/`):

```sh
cd docs
npm run build
```

By default, `config.mts` sets `base: '/heme/'` for GitHub Pages at
`https://cameron-lyons.github.io/heme/`. Override the base path for custom domains or
local root previews with `DOCS_BASE`:

```sh
DOCS_BASE=/ npm run build
```

## CI & deployment

The `docs.yml` workflow sets up the pinned Blood toolchain, runs
`cd docs && npm ci && npm run build`, verifies that `git status` remains clean (so no
generated file escapes `.gitignore`), and deploys `docs/.vitepress/dist/` to GitHub
Pages on pushes to `main`.

## Syntax highlighting attribution

Blood code fence highlighting (` ```blood `) uses Anomaly's MIT-licensed TextMate
grammar (`docs/.vitepress/languages/blood.tmLanguage.json`), copied with attribution
from [`com-vitthalmirji/blood-spark`](https://github.com/com-vitthalmirji/blood-spark)
alongside `docs/.vitepress/languages/LICENSE`.
