# LaTeX bodies for the RQ1 best-vs-default tables (ICSME layout).
import json, sys
o = json.load(open(sys.argv[1]))
NAME = {'fixed': r'\texttt{Fixed} (A1)', 'grammar': r'\texttt{Grammatical} (A2)', 'adaptive': r'\texttt{Adaptive} (A3)',
        'llm_comment': r'\texttt{llm\_comment} (A4)', 'llm_noop': r'\texttt{llm\_noop} (A4b)', 'style': r'\texttt{style} (A5)'}
RATE = {0.0005: r'0.05\%', 0.001: r'0.1\%', 0.01: r'1\%'}
def rem(r): return r'$1.5\times$' if r['rem'] == '1.5x' else r['rem'].rstrip('%')
def body(model, marks):
    lines, prev = [], None
    for r in [x for x in o if x['model'] == model]:
        if prev and prev != r['attack'] and r['attack'] == 'llm_comment': lines.append(r'\addlinespace')
        best_is_npv = r['b_asrd'] < r['d_asrd']
        b = ('b_rec', 'b_asrd', 'b_bleu') if best_is_npv else ('d_rec', 'd_asrd', 'd_bleu')
        m = marks(r)
        dm = m.get('d', ''); bm = m.get('b', '') if best_is_npv else dm
        f = lambda v, bold, mk: (r'\textbf{%.1f}' % v if bold else '%.1f' % v) + mk
        cells = [NAME[r['attack']] if r['attack'] != prev else '', RATE[r['rate']], '%.1f' % r['asr'], rem(r),
                 '%.1f' % r[b[0]], f(r[b[1]], best_is_npv, bm), '%+.2f' % r[b[2]],
                 '%.1f' % r['d_rec'], f(r['d_asrd'], not best_is_npv, dm), '%+.2f' % r['d_bleu']]
        lines.append(' & '.join(cells).replace('+0.00', '0.00').replace('-0.00', '0.00') + r' \\')
        prev = r['attack']
    return '\n'.join(lines)
def q9b_marks(r):
    m = {}
    if r['concat4']: m['d'] = '$^{b}$'
    if r['attack'] == 'llm_noop' and r['rate'] == 0.0005: m['b'] = '$^{a}$'
    return m
def small_marks(r):
    return {'d': '$^{a}$', 'b': '$^{a}$'} if r['model'] == 'codet5' and r['attack'] == 'llm_comment' and r['rate'] == 0.001 else {}
print('%%Q9B'); print(body('qwen35-9b', q9b_marks))
print('%%CB'); print(body('codebert', small_marks))
print('%%T5'); print(body('codet5', small_marks))
