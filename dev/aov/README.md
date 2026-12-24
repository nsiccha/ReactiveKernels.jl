# Vendored Vega / Vega-Lite / Vega-Embed builds

Exact-pinned browser builds served by `vega_head(; source=:vendor|:inline)`
and `to_html(...; source=:inline)` so AoV plots render with no CDN access.
`:cdn` (the default) serves these same builds from jsDelivr with
subresource-integrity hashes; the three modes render identical output.

| File              | Package    | Version | sha256                                                           |
|-------------------|------------|---------|------------------------------------------------------------------|
| vega.min.js       | vega       | 6.4.0   | 8f6a3587cf8d4f42c7e08120e3eb05d067e746d554e39d2dcf52acc0bd5ba28f |
| vega-lite.min.js  | vega-lite  | 6.5.0   | 2a4c743a5556291f9f00e0c91c2003ad1c73e80a0994d58f55c97e1fc6c805cf |
| vega-embed.min.js | vega-embed | 7.4.0   | ce2af3455101e8c854181c62547064904b4c1f2ad5350c1dee9d7aff8119c4de |

Vega and Vega-Embed provenance: `https://cdn.jsdelivr.net/npm/<pkg>@<version>/build/<file>`,
byte-identical to their bare npm URLs at these versions (verified 2026-12-02).

Vega-Lite is built from the maintained continuous-legend and literal-field repairs in
`nsiccha/vega-lite`, source commit `d5e46a1859151ae87189902cd5e3e4bf4f640d2e`
(upstream main `2e892a15c227f72022c2d7c04135e375a1bdae04`, version 6.5.0).
The distribution commit is `a9564ffcbf5b8f6a187217018f9435c84b5b0821`;
its `build/vega-lite.min.js` is served by the commit-pinned jsDelivr GitHub URL
in `src/js_runtime.jl`. Reproduce with Node 24.21.0 / npm 11.19.0:
`npm ci --no-audit --no-fund`, then `npm run build`. The source repair retains
continuous fill/stroke legends, keeps a disabled channel from hiding another
channel's guide, and merges identical explicit continuous paint scales. It also
preserves escaped literal field names, default regression/loess output keys,
and quoted tooltip/ARIA labels. The exact source and distribution commits
above identify the matching compiler used by the static converter below.

Bytes are stored pristine, including trailing `sourceMappingURL` comments
(a missing `.map` fails silently in devtools; no runtime effect).

Update recipe (bump the trio):

1. Download the three `build/*.min.js` files at the new versions and confirm
   each is byte-identical to its bare-URL form.
2. Replace the files here; update the table above.
3. Update `VEGA_VERSION` / `VEGALITE_VERSION` / `VEGA_EMBED_VERSION`, the
   Vega-Lite source/distribution pins and CDN URL, and the
   `*_SRI` (sha384) constants in `src/js_runtime.jl`.
4. Update the sha256 lock in `test/items.jl` ("vendored vega trio" testitem).
5. Re-check the closing tags `source=:inline` rewrites ("inline script bodies
   never spell a closing tag" testitem): every `</script`, `</style`,
   `</head`, `</body` and `</html` in the new builds must sit in a string,
   template literal, regex or comment (never `String.raw`), where `<\/` reads
   the same. 7.4.0's vega-embed has three, in its source-view page template.

## Static export compiler

`vsave` selects Vega-Lite 6.5.0 in the maintained
[vl-convert release `aov-legend-84f001ffebf1`](https://github.com/nsiccha/vl-convert/releases/tag/aov-legend-84f001ffebf1).
Its source commit is `84f001ffebf1d268bb7f13ddadcd76a75221c574`, based on
upstream `aceea6d5d46b9aeacf3ee824ae2d53a6fd9f9e56` (2.0.0-rc7).
The embedded compiler is built from the same Vega-Lite source commit
`d5e46a1859151ae87189902cd5e3e4bf4f640d2e` as the browser bundle above.
The fork's `vl-convert-vendor/LEGEND-PATCH.md` records the build procedure.

The [native build run](https://github.com/nsiccha/vl-convert/actions/runs/47052992175)
tested each platform before publishing these archives. Each archive contains
`bin/aov-build.json` with source/compiler commits, platform, Rust version and
the executable's SHA-256. Downloaded archives, metadata and executable hashes
were verified on 2026-12-03 against the release's `SHA256SUMS`:

| Archive | SHA-256 |
| --- | --- |
| `vl-convert_linux-64.zip` | `0208ebeb30e4ec83c26b2b4fc67fde96d0b00be6e1c9b43bfd2a3b2c5484493e` |
| `vl-convert_osx-arm64.zip` | `4aabdf8fbc10e5c44efc958821b3fe8d6d967cb342532d716ab27540985d4b91` |
| `vl-convert_win-64.zip` | `7bc9cc5980b215ffaec818ad0452c99ba6a155b2dfc4380b0180b0c35d605afa` |

`.github/workflows/test.yml` pins these URLs and checksums for AoV's test matrix.
When replacing this release, verify its compiler matches the browser repair,
check rendered static exports, and update the CI pins and this provenance together.

## Number and time locales

`locales/d3-format/{de-DE,en-US}.json` and
`locales/d3-time-format/{de-DE,en-US}.json` are the unmodified locale files from
[d3-format v3.1.3](https://github.com/d3/d3-format/tree/v3.1.3/locale) and
[d3-time-format v4.1.1](https://github.com/d3/d3-time-format/tree/v4.1.1/locale).
Each directory includes that release's ISC license. `locale_config` reads
these bundled files; it does not fetch data at runtime. The byte hashes in
`test/locales.jl` pin their provenance. To update, fetch the locale files and
licenses from the new tags, then update the hashes and check rendered formats.

## Inline elements and closing tags

Inlined bytes are written through `_inline_text` (`src/AlgebraOfVega.jl`):
`</` before `script`, `style`, `head`, `body` or `html` becomes `<\/`. The
first two would end the element early; the document-level three are what
text-substituting proxies key on (nginx `sub_filter '</head>' …` with
`sub_filter_once off`, injected analytics/livereload snippets), and such a
filter rewrites every occurrence, including one inside a script. The vendored
builds stay pristine; only their inline copy differs, at those sites.

## AoV's own runtime and stylesheet

`aov-runtime.js` (the `window.AoV.*` browser runtime) and `aov.css` (the head
stylesheet) are AoV's own sources, not vendored third-party builds: edit them
here directly. They are the single source of both forms `vega_head` emits —
inlined by default (`vega_runtime()` returns the runtime inline), and loaded
by URL under `vega_head(source=:vendor, runtime=:linked)`, so a page carries a
few hundred bytes of tags instead of ~96 KB the browser can cache.

Every `source=:vendor` URL — the trio and, when linked, these two — is
`<base>/<file>?v=<first 16 hex of the file's sha256>`, so the bytes behind one
URL never change and an app may serve this directory with
`Cache-Control: public, max-age=31536000, immutable`. Both files are inlined
by default, byte for byte, so neither may spell a closing `script` / `style` /
`head` / `body` / `html` tag — write `<\/` in string literals (asserted in
`test/items.jl`, "vega script source modes"); they are not hash-locked.
