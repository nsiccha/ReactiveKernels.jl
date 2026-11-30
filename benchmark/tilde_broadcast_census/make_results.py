#!/usr/bin/env python3
"""Join the RKPPL lowering log(s) with the Julia reference TSV into results.tsv / results.md.

    make_results.py LOWERING_LOG JULIA_TSV OUT_DIR
"""
import sys, re, csv, collections

blocks = open(sys.argv[1]).read().split('\n### ')[1:]
jul = {}
for row in csv.reader(open(sys.argv[2]), delimiter='\t', quoting=csv.QUOTE_NONE):
    if row and row[0] != 'id':
        jul[row[0]] = (row[4], row[5])
# J03/J04 repeat J01/J02 over a declared factor; their last statement, the one in
# question, is the same, and the reference evaluator does not build an LKJ factor.
jul['J03'] = jul['J01']
jul['J04'] = jul['J02']


def clean(s):
    s = s.replace('ReactiveKernelsPPL.', '')
    s = re.sub(r'##_rkppl_selected#\d+', '##selected', s)
    return re.sub(r'^(\w+): \1: ', r'\1: ', s)


rows = {}
for b in blocks:
    lines = b.split('\n')
    cid, prog = lines[0].split(' | ', 1)
    prog = re.sub(r' ; end$', '', re.sub(r'^begin ; ', '', prog))
    st, det = '?', ''
    recs = [clean(l.strip()) for l in lines[1:] if l.startswith('      ')]
    for l in lines[1:]:
        l = l.strip()
        if l.startswith('REFUSED (lowering)'):
            st, det = 'refused', clean(l[len('REFUSED (lowering) '):])
        elif l.startswith('LOWERED, REFUSED (validation)'):
            st, det = 'refused', clean(l[len('LOWERED, REFUSED (validation) '):])
        elif l.startswith('LOWERED'):
            st, det = 'lowers', ' ; '.join(recs)
    js, jd = jul.get(cid, ('?', ''))
    jd = re.sub(r'^(\w+): \1: ', r'\1: ', jd)
    if js == 'n/a':
        v, jl = 'no Julia counterpart', 'n/a'
    else:
        jl = 'valid' if js == 'VALID' else 'error'
        v = {('lowers', 'valid'): 'same: both accept',
             ('lowers', 'error'): 'RKPPL accepts, Julia rejects',
             ('refused', 'valid'): 'RKPPL refuses, Julia accepts',
             ('refused', 'error'): 'same: both refuse'}[(st, jl)]
    rows[cid] = (cid, prog, st, det, jl, jd, v)

order = sorted(rows.values(), key=lambda r: (r[0][0], int(re.sub(r'\D', '', r[0]) or 0), r[0]))
with open(sys.argv[3] + '/results.tsv', 'w') as f:
    f.write('\t'.join(['id', 'program', 'rkppl_0.1.287', 'rkppl_detail',
                       'julia_distributions_0.25.136', 'julia_detail', 'comparison']) + '\n')
    for r in order:
        f.write('\t'.join(x.replace('\t', ' ') for x in r) + '\n')


def esc(s):
    return s.replace('|', '\\|').replace('`', "'")


with open(sys.argv[3] + '/results.md', 'w') as f:
    f.write('# `@rkppl` sampling statements against Julia broadcasting: every case\n\n')
    f.write('RKPPL 0.1.287 / ReactiveKernels 0.1.441 at `40ec212f8`: lowering and structural '
            'validation only; no kernel was built and no density evaluated (heavy compute was '
            'paused on 2026-11-30). Julia 1.10.12 with Distributions.jl 0.25.136, where '
            '`lhs ~ rhs` is `logpdf(rhs, lhs)` returning one number and `lhs .~ rhs` is '
            '`sum(logpdf.(rhs, lhs))`. Produced by `probes.jl` (`CENSUS_LOWER_ONLY=1`), '
            '`julia_reference.jl` and `make_results.py` over `cases.jl`.\n\n')
    f.write('"Same: both accept" says only that both accept the program. Whether RKPPL\'s '
            'value equals Julia\'s is not measured here.\n\n')
    f.write('| Case | Program | RKPPL today | Julia | Comparison | RKPPL detail (error, or the '
            'declaration it lowers to) | Julia detail |\n|---|---|---|---|---|---|---|\n')
    for r in order:
        f.write(f"| {r[0]} | `{r[1].replace('|', '¦')}` | {r[2]} | {r[4]} | {r[6]} | "
                f"{esc(r[3][:420])} | {esc(r[5][:200])} |\n")
print(collections.Counter(r[6] for r in order), len(order))
