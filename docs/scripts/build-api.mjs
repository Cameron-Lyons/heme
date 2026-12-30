#!/usr/bin/env node
// Generates subsystem API reference pages under docs/api/ directly from the live
// `blood map --docs` output so published docs never drift from the Blood compiler.
// Everything under docs/api/ is gitignored and regenerated on every `npm run dev` / `build`.
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../..', import.meta.url))
const apiDir = join(root, 'docs/api')

const SCAN_ROOTS = ['heme', 'cuda', 'apps/heme']

const SUBSYSTEMS = [
  {
    slug: 'tensor',
    title: 'Core, Errors & Tensors',
    shortTitle: 'Tensors & Core',
    description:
      'Error taxonomy, dense f32 and strided TensorView compute, 11-dtype TypedTensor, linear algebra, FFT, sparse matrices, and quantization (NF4, GPTQ, AWQ, W8A8, W4A16).',
    match: (file) => file === 'heme/error.blood' || file.startsWith('heme/tensor/'),
  },
  {
    slug: 'graph',
    title: 'Graph IR, Autodiff, Runtime & Tape',
    shortTitle: 'Graph & Tape',
    description:
      'Static multi-dtype Graph IR, reverse-mode VJP, forward-mode JVP, subgraph control flow, symbolic/ragged shapes, activation checkpointing, CPU runtime/fusion/pooling/parallelism, and define-by-run Tape autograd.',
    match: (file) => file.startsWith('heme/graph/'),
  },
  {
    slug: 'nn',
    title: 'Neural Networks, Vision, Transformers & Models',
    shortTitle: 'Neural Networks',
    description:
      'Layers, normalization, dropout, 1D–3D convolutions and pooling, attention, KV/PagedAttention serving, LoRA/QLoRA/MoE, RNN/GRU/LSTM, tokenizers, constrained decoding, 21 losses, distributions, and reference models.',
    match: (file) => file.startsWith('heme/nn/'),
  },
  {
    slug: 'train',
    title: 'Optimizers, Training, Data & Metrics',
    shortTitle: 'Training & Data',
    description:
      'Optimizers (SGD, Adam/AdamW, RMSprop, Adagrad, Lion, Muon, L-BFGS), EMA/SWA/AMP/RLHF, LR schedules, Trainer loop, telemetry exporters, out-of-core streaming, Parquet/Arrow/TAR/media decoders, and metrics.',
    match: (file) => file.startsWith('heme/train/'),
  },
  {
    slug: 'io',
    title: 'Model Interchange (SafeTensors, GGUF, ONNX)',
    shortTitle: 'Model I/O',
    description:
      'SafeTensors v1 codecs and sharded/out-of-core indexes, GGUF v3 container and 22 GGML quant codecs, and pure-Blood ONNX opset 18 export and import.',
    match: (file) => file.startsWith('heme/io/'),
  },
  {
    slug: 'cuda',
    title: 'GPU & HAL Runtime (heme.cuda)',
    shortTitle: 'GPU & HAL',
    description:
      'Pluggable ABI v4 HAL discovery, graph lowering, linear GPU Session, typed I/O, GpuTrainer, eager GpuTape, and multi-device distributed sessions (DP, ZeRO-1/2, FSDP, TP/SP, Ring CP, EP, 1F1B Pipeline).',
    match: (file) => file.startsWith('cuda/'),
  },
  {
    slug: 'cli',
    title: 'Command-Line Interface (apps/heme)',
    shortTitle: 'CLI',
    description:
      'Subcommands for inspecting and verifying model files, converting checkpoints, probing HAL backends, and running the built-in training demo.',
    match: (file) => file.startsWith('apps/heme/'),
    optional: true,
  },
]

function collectBloodFiles(dir, acc) {
  if (!existsSync(dir)) return
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    const st = statSync(full)
    if (st.isDirectory()) {
      collectBloodFiles(full, acc)
      continue
    }
    if (!entry.endsWith('.blood')) continue
    if (entry.endsWith('_tests.blood') || entry === 'property_tests.blood' || entry === 'package.blood') {
      continue
    }
    acc.push(relative(root, full).split('\\').join('/'))
  }
}

function runBloodMap(files) {
  try {
    return execFileSync('blood', ['map', ...files, '--docs'], {
      cwd: root,
      encoding: 'utf8',
      maxBuffer: 64 * 1024 * 1024,
    })
  } catch (err) {
    if (err && err.code === 'ENOENT') {
      console.error('Error: `blood` compiler not found on PATH. Install Blood 0.0.26 before building API docs.')
      process.exit(1)
    }
    console.error('Error: `blood map --docs` failed:', err?.stderr || err?.message || err)
    process.exit(1)
  }
}

function parseSections(text) {
  const sections = []
  let current = null
  for (const line of text.split('\n')) {
    const heading = /^([\w./-]+\.blood):$/.exec(line)
    if (heading) {
      current = { file: heading[1], symbols: [], impls: [] }
      sections.push(current)
      continue
    }
    const item = current && /^ {2}(.+)$/.exec(line)
    if (!item) continue
    const body = item[1]
    const commentAt = body.indexOf('  // ')
    const signature = (commentAt === -1 ? body : body.slice(0, commentAt)).trim()
    const doc = commentAt === -1 ? null : body.slice(commentAt + 5).trim()
    if (signature.startsWith('impl ')) {
      current.impls.push({ signature, doc })
    } else {
      current.symbols.push({ signature, doc })
    }
  }
  return sections
}

/** Escape Vue/HTML template hazards (<Tag>, {{expr}}) outside inline code spans. */
function escapeDocMarkdown(text) {
  const parts = text.split(/(`+[^`]*`+)/g)
  return parts
    .map((part, idx) => {
      if (idx % 2 === 1) return part
      return part
        .replace(/\{\{/g, '&#123;&#123;')
        .replace(/\}\}/g, '&#125;&#125;')
        .replace(/<(?=[A-Za-z/!])/g, '&lt;')
    })
    .join('')
}

function fileAnchor(file) {
  return 'file-' + file.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
}

function classifySubsystem(file) {
  for (const sub of SUBSYSTEMS) {
    if (sub.match(file)) return sub.slug
  }
  return 'tensor'
}

function renderSubsystemPage(sub, sections) {
  const totalSymbols = sections.reduce((sum, s) => sum + s.symbols.length, 0)
  const documented = sections.reduce(
    (sum, s) => sum + s.symbols.filter((sym) => sym.doc && sym.doc.length > 0).length,
    0,
  )
  const totalImpls = sections.reduce((sum, s) => sum + s.impls.length, 0)

  const lines = [
    '---',
    `title: ${sub.title}`,
    `description: ${JSON.stringify(sub.description)}`,
    'outline: [2, 3]',
    '---',
    '',
    `# ${sub.title}`,
    '',
    '[← All API subsystems](./index.md)',
    '',
    sub.description,
    '',
    `**${totalSymbols.toLocaleString('en-US')}** public symbols across **${sections.length}** source files` +
      (totalImpls > 0 ? ` (${totalImpls} trait implementations)` : '') +
      ` · **${documented.toLocaleString('en-US')} / ${totalSymbols.toLocaleString('en-US')}** documented via \`///\`.`,
    '',
    '## Modules',
    '',
    '| File | Public symbols |',
    '| --- | ---: |',
  ]

  for (const sec of sections) {
    lines.push(`| [\`${sec.file}\`](#${fileAnchor(sec.file)}) | ${sec.symbols.length} |`)
  }

  for (const sec of sections) {
    lines.push('', `## \`${sec.file}\` {#${fileAnchor(sec.file)}}`)
    for (const { signature, doc } of sec.symbols) {
      lines.push('', '```blood', signature, '```')
      if (doc) lines.push('', escapeDocMarkdown(doc))
    }
    if (sec.impls.length > 0) {
      const list = sec.impls.map((i) => `\`${i.signature}\``).join(', ')
      lines.push('', `**Trait implementations (${sec.impls.length}):** ${list}`)
    }
  }

  return lines.join('\n') + '\n'
}

function renderIndexPage(groups, totalFilesScanned) {
  const active = SUBSYSTEMS.filter((sub) => (groups.get(sub.slug)?.length ?? 0) > 0)
  const totalSections = active.reduce((sum, sub) => sum + groups.get(sub.slug).length, 0)
  const totalSymbols = active.reduce(
    (sum, sub) => sum + groups.get(sub.slug).reduce((s, sec) => s + sec.symbols.length, 0),
    0,
  )
  const totalDocumented = active.reduce(
    (sum, sub) =>
      sum +
      groups
        .get(sub.slug)
        .reduce((s, sec) => s + sec.symbols.filter((sym) => sym.doc && sym.doc.length > 0).length, 0),
    0,
  )

  const lines = [
    '---',
    'title: API reference',
    'description: Compiler-generated public API reference for Heme from `blood map --docs`, grouped by subsystem.',
    '---',
    '',
    '# API reference',
    '',
    'Generated directly from live `blood map --docs` compiler output across all non-test Blood modules in this checkout. Nothing under `docs/api/` is hand-edited or checked into git—if a signature ever disagrees with what Blood reports locally, trust the compiler and open an issue.',
    '',
    `- **${totalSymbols.toLocaleString('en-US')}** public symbols across **${totalSections}** modules (${totalFilesScanned} source files scanned)`,
    `- **${totalDocumented.toLocaleString('en-US')} / ${totalSymbols.toLocaleString('en-US')}** symbols carry \`///\` compiler doc comments`,
    '',
    '## Subsystems',
    '',
    '| Subsystem | Modules | Public symbols | Scope |',
    '| --- | ---: | ---: | --- |',
  ]

  for (const sub of active) {
    const secs = groups.get(sub.slug)
    const count = secs.reduce((s, sec) => s + sec.symbols.length, 0)
    lines.push(
      `| [${sub.title}](./${sub.slug}.md) | ${secs.length} | ${count.toLocaleString('en-US')} | ${sub.description} |`,
    )
  }

  lines.push(
    '',
    '## Querying the API from your terminal',
    '',
    'In a local Heme checkout, Blood exposes the exact same live documentation without opening a browser:',
    '',
    '```sh',
    '# List every public symbol and doc comment in a module',
    'blood map heme/tensor/tensor.blood --docs',
    'blood map cuda/session.blood --docs',
    '',
    '# Inspect a single symbol in full detail',
    'blood show --docs heme.Graph.minimize',
    'blood show --docs heme.cuda.Session.open_with',
    '```',
  )

  return lines.join('\n') + '\n'
}

const files = []
for (const dir of SCAN_ROOTS) {
  collectBloodFiles(join(root, dir), files)
}
files.sort()

if (files.length === 0) {
  console.error('Error: no Blood source files found under heme/, cuda/, or apps/heme/.')
  process.exit(1)
}

const raw = runBloodMap(files)
if (!raw || raw.trim().length === 0) {
  console.error('Error: `blood map --docs` produced empty output.')
  process.exit(1)
}

const sections = parseSections(raw)
const totalSymbols = sections.reduce((sum, s) => sum + s.symbols.length, 0)
if (sections.length === 0 || totalSymbols === 0) {
  console.error('Error: failed to parse any public symbols from `blood map --docs` output.')
  process.exit(1)
}

const groups = new Map()
for (const sub of SUBSYSTEMS) {
  groups.set(sub.slug, [])
}
for (const sec of sections) {
  if (sec.symbols.length === 0 && sec.impls.length === 0) continue
  const slug = classifySubsystem(sec.file)
  groups.get(slug).push(sec)
}

rmSync(apiDir, { recursive: true, force: true })
mkdirSync(apiDir, { recursive: true })

writeFileSync(join(apiDir, 'index.md'), renderIndexPage(groups, files.length))

const summary = []
for (const sub of SUBSYSTEMS) {
  const secs = groups.get(sub.slug)
  if (!secs || secs.length === 0) continue
  const count = secs.reduce((s, sec) => s + sec.symbols.length, 0)
  const outPath = join(apiDir, `${sub.slug}.md`)
  writeFileSync(outPath, renderSubsystemPage(sub, secs))
  summary.push(`${sub.slug}.md (${secs.length} files, ${count} symbols)`)
}

console.log(
  `Generated docs/api/ from ${files.length} files (${sections.length} public modules, ${totalSymbols} public symbols):`,
)
for (const line of summary) {
  console.log(`  - ${line}`)
}
