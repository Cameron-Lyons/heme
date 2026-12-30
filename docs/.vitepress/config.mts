import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'

const rawBase = process.env.DOCS_BASE ?? '/heme/'
const base = rawBase.endsWith('/') ? rawBase : `${rawBase}/`
const site = `https://cameron-lyons.github.io${base}`
const preview = `${site}social-preview.svg`
const previewAlt = 'Heme — Tensors, autodiff, neural networks & pluggable ABI v4 GPU HAL in Blood.'
const repo = 'https://github.com/Cameron-Lyons/heme'

// Shiki matches fenced code block languages against the grammar's lowercase `name`.
// Grammar: Blood TextMate grammar (MIT, Anomaly), copied with attribution from blood-spark.
const bloodGrammar = {
  ...JSON.parse(readFileSync(fileURLToPath(new URL('./languages/blood.tmLanguage.json', import.meta.url)), 'utf8')),
  name: 'blood',
}

const hasCliApi = existsSync(fileURLToPath(new URL('../api/cli.md', import.meta.url)))
const hasScriptsDoc = existsSync(fileURLToPath(new URL('../reference/scripts.md', import.meta.url)))
const perfDocPath = fileURLToPath(new URL('../performance.md', import.meta.url))
const hasLegacyPerfBenchLink =
  existsSync(perfDocPath) && readFileSync(perfDocPath, 'utf8').includes('](../examples/bench.blood)')

// Only tolerate links whose target files are owned by sibling branches before merge.
// Once docs/reference/scripts.md exists and docs/performance.md uses a GitHub URL, this list is empty.
const preMergeDeadLinks: RegExp[] = [
  ...(hasScriptsDoc ? [] : [/^\/reference\/scripts$/]),
  ...(hasLegacyPerfBenchLink ? [/^\.\/\.\.\/examples\/bench\.blood$/] : []),
]

const apiSidebarItems = [
  { text: 'Overview', link: '/api/' },
  { text: 'Core, Errors & Tensors', link: '/api/tensor' },
  { text: 'Graph IR, Runtime & Tape', link: '/api/graph' },
  { text: 'Neural Networks & Models', link: '/api/nn' },
  { text: 'Training, Data & Metrics', link: '/api/train' },
  { text: 'Model Interchange (I/O)', link: '/api/io' },
  { text: 'GPU & HAL (heme.cuda)', link: '/api/cuda' },
  ...(hasCliApi ? [{ text: 'CLI (apps/heme)', link: '/api/cli' }] : []),
]

const guideSidebar = [
  {
    text: 'Documentation',
    items: [
      { text: 'API Guide', link: '/guide' },
      { text: 'GPU & HAL Execution', link: '/cuda' },
      { text: 'CPU Performance', link: '/performance' },
      { text: 'Architecture', link: '/architecture' },
    ],
  },
  {
    text: 'Reference',
    items: [
      { text: 'API Reference', link: '/api/' },
      { text: 'Scripts', link: '/reference/scripts' },
    ],
  },
  {
    text: 'Project',
    items: [
      { text: 'Limits', link: '/project/limits' },
      { text: 'Roadmap', link: '/project/roadmap' },
      { text: 'Testing', link: '/project/testing' },
      { text: 'Website', link: '/project/website' },
    ],
  },
]

export default withMermaid(defineConfig({
  base,
  title: 'Heme',
  description: 'Tensors, autodiff, neural networks, and pluggable ABI v4 GPU compute in Blood.',
  cleanUrls: true,
  lastUpdated: true,
  ignoreDeadLinks: preMergeDeadLinks,
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', media: '(prefers-color-scheme: light)', href: `${base}favicon.svg` }],
    ['link', { rel: 'icon', type: 'image/svg+xml', media: '(prefers-color-scheme: dark)', href: `${base}favicon-dark.svg` }],
  ],
  transformHead({ pageData, title, description }) {
    if (pageData.isNotFound) return
    const path = pageData.relativePath.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '')
    return [
      ['link', { rel: 'canonical', href: site + path }],
      ['meta', { property: 'og:type', content: 'website' }],
      ['meta', { property: 'og:site_name', content: 'Heme' }],
      ['meta', { property: 'og:url', content: site + path }],
      ['meta', { property: 'og:title', content: title }],
      ['meta', { property: 'og:description', content: description }],
      ['meta', { property: 'og:image', content: preview }],
      ['meta', { property: 'og:image:width', content: '1280' }],
      ['meta', { property: 'og:image:height', content: '640' }],
      ['meta', { property: 'og:image:alt', content: previewAlt }],
      ['meta', { name: 'twitter:card', content: 'summary_large_image' }],
      ['meta', { name: 'twitter:title', content: title }],
      ['meta', { name: 'twitter:description', content: description }],
      ['meta', { name: 'twitter:image', content: preview }],
      ['meta', { name: 'twitter:image:alt', content: previewAlt }],
    ]
  },
  markdown: {
    languages: [bloodGrammar],
  },
  themeConfig: {
    logo: { light: '/favicon.svg', dark: '/favicon-dark.svg' },
    nav: [
      { text: 'Guide', link: '/guide' },
      { text: 'GPU & HAL', link: '/cuda' },
      { text: 'Performance', link: '/performance' },
      { text: 'API Reference', link: '/api/' },
      {
        text: 'Project',
        items: [
          { text: 'Architecture', link: '/architecture' },
          { text: 'Limits', link: '/project/limits' },
          { text: 'Roadmap', link: '/project/roadmap' },
          { text: 'Testing', link: '/project/testing' },
          { text: 'Website', link: '/project/website' },
          { text: 'Scripts', link: '/reference/scripts' },
        ],
      },
      { text: 'Source', link: repo },
    ],
    sidebar: {
      '/api/': [
        {
          text: 'API Reference',
          items: apiSidebarItems,
        },
        {
          text: 'Guides',
          items: [
            { text: 'API Guide', link: '/guide' },
            { text: 'GPU & HAL Execution', link: '/cuda' },
            { text: 'Architecture', link: '/architecture' },
          ],
        },
      ],
      '/': guideSidebar,
    },
    socialLinks: [{ icon: 'github', link: repo }],
    search: { provider: 'local' },
    editLink: {
      pattern: `${repo}/edit/main/docs/:path`,
      text: 'Edit this page on GitHub',
    },
    footer: {
      message: 'Released under the MIT License. Built for Blood 0.0.26.',
      copyright: 'Heme — pure-Blood tensor & neural network library.',
    },
  },
}))
