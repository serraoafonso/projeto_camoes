// uso: node score.ts <repo TugaBench> <respostas.jsonl> <saida.jsonl> [concorrencia] — pontuadores oficiais; juiz = Opus 5.5 via `claude -p`
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
const [root, src, out, conc = "6"] = process.argv.slice(2) as string[];
const { loadTasks } = await import(`${root}/packages/harness/src/datasets.ts`);
const { SCORERS } = await import(`${root}/packages/harness/src/scorers/index.ts`);
const cache = join(import.meta.dirname, "../cache_juiz"), vazio = "/private/tmp/juiz_vazio_tuga"; mkdirSync(cache, { recursive: true }); mkdirSync(vazio, { recursive: true });
const MODEL = "claude-opus-5-5"; let chamadas = 0, falhas = 0;
function claude(prompt: string): Promise<string> {
  return new Promise((ok, no) => {
    const env: Record<string, string | undefined> = { ...process.env, MAX_THINKING_TOKENS: "0" }; delete env.ANTHROPIC_API_KEY; delete env.CLAUDECODE;
    const p = spawn("claude", ["-p", "--model", MODEL, "--system-prompt", "Follow the user's instructions exactly.", "--tools", "", "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"], { cwd: vazio, env });
    let o = "", e = ""; const t = setTimeout(() => p.kill(), 180_000);
    p.stdout.on("data", (b) => { o += b; }); p.stderr.on("data", (b) => { e += b; });
    p.on("close", () => { clearTimeout(t); try { const j = JSON.parse(o); if (j.is_error || !j.modelUsage?.[MODEL] || typeof j.result !== "string") throw new Error(String(j.result).slice(0, 200)); ok(j.result); } catch (x) { no(new Error(`juiz: ${(x as Error).message} ${e.slice(0, 200)}`)); } });
    p.stdin.end(prompt);
  });
}
const judgeN = (slot: number) => async (messages: { content: string }[]) => {
  const prompt = messages.map((m) => m.content).join("\n"), f = join(cache, `${createHash("sha256").update(`${slot}|${prompt}`).digest("hex")}.txt`);
  if (!existsSync(f)) { chamadas++; let r: string | null = null, err: unknown; for (let a = 0; a < 3 && r === null; a++) try { r = await claude(prompt); } catch (x) { err = x; await new Promise((z) => setTimeout(z, 5000 * (a + 1))); } if (r === null) { if (++falhas > 5) { console.error("PARADO: juiz indisponivel", String(err)); process.exit(4); } throw err; } writeFileSync(f, r); }
  return { text: readFileSync(f, "utf8"), usage: { inputTokens: 0, outputTokens: 0, costUsd: 0 } };
};
const items = new Map(loadTasks(root).flatMap((t: any) => t.items.map((i: any) => [`${i.task}/${i.id}`, i])));
const L = readFileSync(src, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
const feito = new Set(existsSync(out) ? readFileSync(out, "utf8").split("\n").filter(Boolean).map((l) => { const x = JSON.parse(l); return `${x.key}|${x.epoch}`; }) : []);
mkdirSync(dirname(out), { recursive: true }); let k = 0, n = 0; const fila = L.filter((x) => !feito.has(`${x.key}|${x.epoch}`));
await Promise.all(Array.from({ length: Number(conc) }, async () => {
  while (k < fila.length) {
    const x = fila[k++], item: any = items.get(x.key), S = SCORERS[item.scorer as keyof typeof SCORERS];
    try {
      const s = await S({ item, output: x.output, judge: judgeN(0) }).catch(() => S({ item, output: x.output, judge: judgeN(1) }));
      appendFileSync(out, `${JSON.stringify({ key: x.key, epoch: x.epoch, scorer: item.scorer, category: item.category, score: s.score, details: s.details })}\n`);
    } catch (e) { console.error("ERRO", x.key, x.epoch, String(e).slice(0, 200)); }
    if (++n % 50 === 0) console.log(`${n}/${fila.length} chamadas=${chamadas}`);
  }
}));
console.log(`FIM ${n}/${fila.length} chamadas=${chamadas} falhas=${falhas}`);
