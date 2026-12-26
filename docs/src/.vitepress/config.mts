import { defineConfig, type HeadConfig } from 'vitepress'
import { tabsMarkdownPlugin } from 'vitepress-plugin-tabs'
import { mathjaxPlugin } from './mathjax-plugin.ts'
import { juliaReplTransformer } from './julia-repl-transformer.ts'
import vegaHead from './vega-head.mts' // written by docs/make.jl
import path from 'path'

const mathjax = mathjaxPlugin()
await mathjax.init

const baseTemp = {
  base: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
}

// Standalone builds have no shared version catalogue; deployment supplies it.
const versionsJs = 'REPLACE_ME_DOCUMENTER_VITEPRESS_VERSIONS_JS'
const versionsHead: HeadConfig[] = versionsJs ? [['script', { src: versionsJs }]] : []

const navTemp = {
  nav: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
}

// ReactiveKernelsPPL, split out of this repository, documents `@rkppl` models.
const nav = [
  ...navTemp.nav,
  { text: 'ReactiveKernelsPPL', link: 'https://nsiccha.github.io/ReactiveKernelsPPL.jl/' },
]

// https://vitepress.dev/reference/site-config
export default defineConfig({
  base: 'REPLACE_ME_DOCUMENTER_VITEPRESS',// TODO: replace this in makedocs!
  title: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  description: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
  lastUpdated: true,
  cleanUrls: true,
  outDir: 'REPLACE_ME_DOCUMENTER_VITEPRESS', // This is required for MarkdownVitepress to work correctly...
  head: [
    ...versionsHead,
    ['script', { src: `${baseTemp.base}siteinfo.js` }],
    ...vegaHead(baseTemp.base),
    // REPLACE_ME_DOCUMENTER_VITEPRESS_NOINDEX
  ],
  
  markdown: {
    // Documenter's explicit heading, API and citation anchors are case-sensitive.
    anchor: { slugify: (anchor) => anchor },
    codeTransformers: [juliaReplTransformer()],
    config(md) {
      md.use(tabsMarkdownPlugin);
      mathjax.markdownConfig(md);
    },
    theme: {
      light: "github-light",
      dark: "github-dark"
    },
  },
  vite: {
    plugins: [
      mathjax.vitePlugin,
    ],
    define: {
      __DEPLOY_ABSPATH__: JSON.stringify('REPLACE_ME_DOCUMENTER_VITEPRESS_DEPLOY_ABSPATH'),
    },
    resolve: {
      alias: {
        '@': path.resolve(import.meta.dirname, '../components')
      }
    },

  },
  themeConfig: {
    outline: 'deep',
    logo: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    search: {
      provider: 'local',
      options: {
        detailedView: true
      }
    },
    nav,
    sidebar: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    editLink: 'REPLACE_ME_DOCUMENTER_VITEPRESS',
    socialLinks: [
      { icon: 'github', link: 'REPLACE_ME_DOCUMENTER_VITEPRESS' }
    ],
    footer: {
      message: 'Made with <a href="https://luxdl.github.io/DocumenterVitepress.jl/dev/" target="_blank"><strong>DocumenterVitepress.jl</strong></a><br>',
      copyright: `© Copyright ${new Date().getUTCFullYear()}.`
    }
  }
})
