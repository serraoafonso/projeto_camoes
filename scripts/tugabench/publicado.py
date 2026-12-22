"""Extrai respostas e notas publicadas pela LayerX (parte util). Uso: publicado.py REPO SAIDA_DIR"""
import json, sys, glob, os
root, out = sys.argv[1:]; keys = {json.loads(l)['key'] for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prompts.jsonl'))}
for nome, pasta in (('amalia', 'layerx-labs_AMALIA*'), ('qwen4_35b', 'qwen_qwen4-35b*')):
    f = sorted(glob.glob(f'{root}/results/0.1.0/{pasta}/*.json'))[-1]; j = json.load(open(f)); os.makedirs(f'{out}/{nome}', exist_ok=True); n = 0
    with open(f'{out}/{nome}/publicado.jsonl', 'w') as g:
        for i in j['items']:
            k = f"{i['task']}/{i['itemId']}"
            if k in keys: n += 1; g.write(json.dumps({'key': k, 'epoch': i['epoch'], 'output': i['output'] or '', 'score': i['score'] or 0, 'details': i['details'], 'category': i['category'], 'out': i['usage']['outputTokens']}, ensure_ascii=False) + '\n')
    print(nome, os.path.basename(f), n)
