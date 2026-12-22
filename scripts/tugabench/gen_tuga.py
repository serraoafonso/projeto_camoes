"""Remoto: gera respostas ao TugaBench no vLLM local. Uso: gen_tuga.py MODELO PROMPTS SAIDA [concorrencia]. Retoma o que falta."""
import sys, json, os, time, threading
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
model, src, out = sys.argv[1:4]; conc = int(sys.argv[4]) if len(sys.argv) > 4 else 64
E, TEMP, MAXT = 3, 0.7, 8192
P = [json.loads(l) for l in open(src)]; done = set(); os.makedirs(os.path.dirname(out), exist_ok=True)
if os.path.exists(out):
    ok = []
    for l in open(out):
        try: x = json.loads(l)
        except ValueError: continue
        if x.get('output') is not None and (x['key'], x['epoch']) not in done: done.add((x['key'], x['epoch'])); ok.append(x)
    with open(out, 'w') as f: f.writelines(json.dumps(x, ensure_ascii=False) + '\n' for x in ok)
jobs = [(e, p) for e in range(E) for p in P if (p['key'], e) not in done]
c = OpenAI(base_url='http://127.0.0.1:8000/v1', api_key='x', timeout=600, max_retries=0)
lock = threading.Lock(); f = open(out, 'a'); n = [len(done), 0, 0]; tot = E * len(P); t0 = time.time()
def one(j):
    e, p = j; err = None
    for a in range(4):
        t = time.time()
        try:
            r = c.chat.completions.create(model=model, messages=p['messages'], temperature=TEMP, max_tokens=MAXT, seed=42 + e, extra_body={'chat_template_kwargs': {'reasoning_effort': 'low'}})
            m = r.choices[0]; g = m.message
            o = {'key': p['key'], 'epoch': e, 'output': g.content or '', 'reasoning': getattr(g, 'reasoning_content', None) or getattr(g, 'reasoning', None), 'finish': m.finish_reason, 'in': r.usage.prompt_tokens, 'out': r.usage.completion_tokens, 's': round(time.time() - t, 2)}; break
        except Exception as x: err = f'{type(x).__name__}: {x}'[:200]; time.sleep(2 * (a + 1))
    else:
        with lock: n[2] += 1; print('ERRO', p['key'], e, err, flush=True)
        return
    with lock:
        f.write(json.dumps(o, ensure_ascii=False) + '\n'); f.flush(); n[0] += 1; n[1] += o['out']
        if n[0] % 20 == 0 or n[0] == tot: print(f"{n[0]}/{tot} respostas {n[1]/(time.time()-t0):.0f} tok/s erros={n[2]}", flush=True)
with ThreadPoolExecutor(conc) as ex: list(ex.map(one, jobs))
print(f'FIM {n[0]}/{tot} erros={n[2]}', flush=True); sys.exit(1 if n[0] < tot else 0)
