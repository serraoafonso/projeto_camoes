// uso: node export.ts <repo TugaBench> <saida.jsonl> — mensagens exatas do TugaBench (parte util: 413 perguntas)
import { writeFileSync } from "node:fs";
const [root, out] = process.argv.slice(2) as [string, string];
const { loadTasks } = await import(`${root}/packages/harness/src/datasets.ts`);
const { buildMessages } = await import(`${root}/packages/harness/src/prompt.ts`);
const L: string[] = [];
for (const t of loadTasks(root)) for (const it of t.items) {
  if (it.task === "pt-current" || (it.task === "pt-exams" && it.scorer === "rubric")) continue;
  L.push(JSON.stringify({ key: `${it.task}/${it.id}`, scorer: it.scorer, messages: buildMessages(t.def.systemPrompt, it) }));
}
writeFileSync(out, `${L.join("\n")}\n`); console.log(L.length);
