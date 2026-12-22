"""Analise fixada no PROTOCOLO.md. Uso: analise.py (na pasta results/tugabench)"""
import json, random, collections, os
rd = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def notas(m):
    pub = m in ('amalia', 'qwen4_35b'); s = {(x['key'], x['epoch']): x for x in (rd(f'{m}/publicado.jsonl') if pub else [])}
    s.update({(x['key'], x['epoch']): x for x in rd(f'{m}/notas.jsonl')}); g = collections.defaultdict(list)
    for (k, e), x in s.items(): g[k].append(x)
    return g
M = {m: notas(m) for m in ('base', 'novo', 'amalia', 'qwen4_35b')}; T = {'exames fechados': 'pt-exams', 'conhecimento': 'pt-knowledge', 'vida pratica': 'pt-civic', 'portugues': 'pt-language'}
med = lambda v: sum(v)/len(v) if v else float('nan')
it = lambda m, k: med([x['score'] for x in M[m][k]])
chaves = [json.loads(l)['key'] for l in open('driver/prompts.jsonl')]; R = {}
def par(ks, nome):
    ks = [k for k in ks if M['base'].get(k) and M['novo'].get(k)]; d = [it('novo', k) - it('base', k) for k in ks]; r = random.Random(42)
    b = sorted(med(r.choices(d, k=len(d))) for _ in range(10000)); R[nome] = {'n': len(ks), **{m: round(100*med([it(m, k) for k in ks if M[m].get(k)]), 1) for m in M}, 'dif': round(100*med(d), 1), 'ic95': [round(100*b[249], 1), round(100*b[9749], 1)], 'melhor': sum(x > 1e-9 for x in d), 'pior': sum(x < -1e-9 for x in d)}
for n, t in T.items(): par([k for k in chaves if k.startswith(t + '/')], n)
par([k for k in chaves if k.startswith(('pt-knowledge/', 'pt-civic/'))], 'FACTOS'); F = R['FACTOS']
R['decisao'] = 'treino estragou factos' if F['ic95'][1] < 0 and F['dif'] <= -3 else 'treino nao estragou factos (margem 5 pp)' if F['ic95'][0] > -5 else 'inconclusivo'
for m in ('base', 'novo'):
    a = rd(f'{m}/respostas.jsonl'); R['forma_' + m] = {'respostas': len(a), 'cortadas': sum(x['finish'] == 'length' for x in a), 'vazias': sum(not x['output'].strip() for x in a), 'tokens_media': round(med([x['out'] for x in a]))}
for m in M:
    src = {(x['key'], x['epoch']): x['output'] for x in rd(f'{m}/respostas.jsonl') + rd(f'{m}/publicado.jsonl')}
    R['palavras_vida_pratica_' + m] = round(med([len(o.split()) for (k, e), o in src.items() if k.startswith('pt-civic/')]))
    R['conhecimento_' + m] = dict(collections.Counter(x['details'].get('grade') for k, v in M[m].items() if k.startswith('pt-knowledge/') for x in v if x['details'].get('grade')))
print(json.dumps(R, ensure_ascii=False, indent=1)); json.dump(R, open('analise.json', 'w'), ensure_ascii=False, indent=1)
