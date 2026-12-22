#!/usr/bin/env python3
"""Orquestrador completo e à prova de falhas da Etapa 1 do Ciclo 3 (`CAMÕES-Muse-30B-v0.3`).

Cumpre integralmente todas as salvaguardas pré-registadas (`docs/PHASE5_CYCLE3_PLAN.md`):
  - **Teto rígido de `35,0 CU`** (`--max-cu 35.0`, taxa conservadora `13,5 CU/h` sobre tempo real
    desde alocação; nunca inicia um passo que exceda o teto).
  - **Limite de tempo por passo** (`timeout_s` rígido por etapa com cancelamento remoto).
  - **Verificação obrigatória de GPU `>= 75 GB` VRAM** (`75 000 MiB`, apaga logo se vier 40 GB).
  - **Ensaio de 2 itens (`--limit 2`) antes de cada avaliação ou geração completa.**
  - **Cópia imediata para o Mac após CADA passo concluído** (zero perda em interrupções).
  - **GPU apagada incondicionalmente no bloco `finally` em qualquer saída** (sucesso, erro,
    timeout, limite de CU ou `Ctrl+C`), confirmando `0` runtimes ativos via `list_runtimes`.
  - **Prioridade do Passo 7:** se alguma soma LoRA (`1+1` ou `0,7+0,7`, com `combination_type="cat"`)
    passar na régua imparcial do Passo 2, tem prioridade absoluta (merge com `--weights`); senão,
    corre primeiro o `AMALIA-9B-0626-DPO` em `cultura_viva_10d` + `pt_exams_6s` (`~1,2 CU`) e a `5A`
    apenas se sobrar orçamento dentro dos `35,0 CU`.

NOTA: Este script NÃO é executado no Passo 0 (`--dry-run` imprime o plano e valida pré-condições
locais sem ligar qualquer GPU).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
COLAB_MCP_URL = "https://colaboratory.googleapis.com/mcp"
DEFAULT_QUOTA_PROJECT = os.environ.get("COLAB_QUOTA_PROJECT", "aideal-488315")
REPO_URL = "https://github.com/serraoafonso/projeto_camoes.git"
MUSE_ID = "meta-models/Muse-Glimmer-1.5-30B"
AMALIA_ID = "amalia-llm/AMALIA-9B-0626-DPO"

_TOKEN_CACHE: tuple[str, float] = ("", 0.0)


def _get_adc_token() -> str:
    global _TOKEN_CACHE
    tok, exp_ts = _TOKEN_CACHE
    if tok and time.time() < exp_ts:
        return tok
    new_tok = subprocess.check_output(
        ["gcloud", "auth", "application-default", "print-access-token"],
        text=True,
        timeout=25,
    ).strip()
    _TOKEN_CACHE = (new_tok, time.time() + 1500.0)
    return new_tok


def mcp_call(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    project: str = DEFAULT_QUOTA_PROJECT,
    timeout: int = 90,
    max_attempts: int = 8,
) -> dict[str, Any]:
    global _TOKEN_CACHE
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            tok = _get_adc_token()
            body = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": str(uuid.uuid4()),
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments or {}},
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                COLAB_MCP_URL,
                data=body,
                headers={
                    "Authorization": f"Bearer {tok}",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                    "x-goog-user-project": project,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8", errors="replace")
            break
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code in (401, 429, 500, 502, 503, 504) or (e.code == 403 and "propagate" in err_body):
                if e.code == 401:
                    _TOKEN_CACHE = ("", 0.0)
                last_err = RuntimeError(f"Colab MCP {tool_name} HTTP {e.code}: {err_body}")
                time.sleep(min(6 * (attempt + 1), 30))
                continue
            raise RuntimeError(f"Colab MCP {tool_name} HTTP {e.code}: {err_body}") from e
        except Exception as e:
            last_err = e
            time.sleep(min(6 * (attempt + 1), 30))
            continue
    else:
        raise last_err or RuntimeError(f"Colab MCP {tool_name} falhou")

    raw_s = raw.strip()
    if raw_s.startswith("data:") or "\ndata:" in raw_s:
        data_lines = [ln[5:].strip() for ln in raw_s.splitlines() if ln.startswith("data:")]
        payload = json.loads(data_lines[-1])
    else:
        payload = json.loads(raw_s)

    if "error" in payload:
        raise RuntimeError(f"Colab MCP {tool_name} JSON-RPC error: {payload['error']}")
    result = payload.get("result", {})
    if result.get("isError"):
        raise RuntimeError(f"Colab MCP {tool_name} tool error: {result}")
    content = result.get("content", [])
    if content and isinstance(content[0], dict) and "text" in content[0]:
        txt = content[0]["text"]
        try:
            return json.loads(txt)
        except Exception:
            return {"text": txt}
    return result


class Stage1ColabClient:
    """Cliente Colab MCP com verificação GPU >= 75 GB, timeouts por passo e cópia segura para o Mac."""

    def __init__(self, runtime_name: str, session_name: str, *, project: str, out_dir: Path) -> None:
        self.runtime = runtime_name
        self.session = session_name
        self.project = project
        self.out_dir = out_dir

    @classmethod
    def allocate_gpu_ge75gb(
        cls,
        *,
        project: str,
        out_dir: Path,
        max_rounds: int = 30,
        retry_sleep_s: int = 60,
    ) -> "Stage1ColabClient":
        existing = mcp_call("list_runtimes", project=project, timeout=60).get("runtimes", [])
        if existing:
            rt = existing[0]
            print(f"[COLAB] A reutilizar runtime existente: {rt['name']}", flush=True)
        else:
            specs = [
                {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
                {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
            ]
            rt = None
            for rnd in range(1, max_rounds + 1):
                for sp in specs:
                    print(f"[COLAB] Ronda {rnd}/{max_rounds}: a pedir {sp}...", flush=True)
                    try:
                        rt = mcp_call(
                            "create_runtime",
                            {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": sp}},
                            project=project,
                            timeout=180,
                            max_attempts=1,
                        )
                        print(f"[COLAB] Runtime criado: {rt['name']}", flush=True)
                        break
                    except Exception as exc:
                        print(f"  [WARN] Indisponível ({sp['accelerator']} {sp['shape']}): {exc}", flush=True)
                if rt:
                    break
                if rnd < max_rounds:
                    time.sleep(retry_sleep_s)
            if not rt:
                raise RuntimeError("Não foi possível alocar GPU >= 75 GB (A100-80GB / G4).")

        sess = mcp_call(
            "create_session",
            {"parent": rt["name"], "sessionId": f"c3s1-{uuid.uuid4().hex[:6]}"},
            project=project,
            timeout=60,
        )
        client = cls(rt["name"], sess["name"], project=project, out_dir=out_dir)

        # Guarda obrigatória de VRAM >= 75 000 MiB antes de qualquer gasto!
        chk = client.exec(
            "import subprocess; "
            "print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'], text=True).strip())",
            timeout=60,
        )
        gpu_line = chk.get("stdout", "").strip()
        print(f"[COLAB] GPU verificada: {gpu_line}", flush=True)
        try:
            vram_mb = int(gpu_line.split(",")[1].strip())
        except Exception:
            vram_mb = 0
        if vram_mb < 75000:
            client.delete()
            raise RuntimeError(f"GPU com VRAM insuficiente ({gpu_line}; mínimo 75 000 MiB) — apagada imediatamente.")
        return client

    def refresh_session(self) -> None:
        sess = mcp_call(
            "create_session",
            {"parent": self.runtime, "sessionId": f"c3s1-{uuid.uuid4().hex[:6]}"},
            project=self.project,
            timeout=60,
        )
        self.session = sess["name"]

    def exec(self, code: str, *, timeout: int = 90, retries: int = 20) -> dict[str, Any]:
        for attempt in range(retries):
            try:
                res = mcp_call(
                    "execute_code",
                    {"session": self.session, "code": code, "executionId": str(uuid.uuid4())},
                    project=self.project,
                    timeout=timeout,
                    max_attempts=3,
                )
                if res.get("executionError"):
                    raise RuntimeError(f"Remote executionError: {res['executionError']}")
                return res
            except Exception as exc:
                if "Remote executionError" in str(exc):
                    raise
                print(f"  [exec retry {attempt + 1}/{retries}] {exc}", flush=True)
                time.sleep(min(8 * (attempt + 1), 30))
                try:
                    self.refresh_session()
                except Exception:
                    pass
        raise ConnectionError("Falha de ligação Colab MCP após várias tentativas.")

    def _proxy(
        self,
        path: str,
        *,
        method: str = "GET",
        data: bytes | None = None,
        content_type: str | None = None,
        timeout: int = 180,
    ) -> bytes:
        conn = mcp_call("get_runtime", {"name": self.runtime}, project=self.project, timeout=60)["connectionInfo"]
        url = conn["url"].rstrip("/") + "/" + path.lstrip("/")
        headers = {"X-Colab-Runtime-Proxy-Token": conn["token"]}
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def ensure_remote_dir(self, remote_dir: str) -> None:
        cur = ""
        for p in [x for x in remote_dir.strip("/").split("/") if x]:
            cur = f"{cur}/{p}" if cur else p
            try:
                self._proxy(
                    f"api/contents/{cur}",
                    method="PUT",
                    data=json.dumps({"type": "directory"}).encode("utf-8"),
                    content_type="application/json",
                    timeout=60,
                )
            except urllib.error.HTTPError as e:
                if e.code not in (200, 201, 409):
                    raise

    def upload_file(self, local_path: Path, remote_path: str, chunk_bytes: int = 16 * 1024 * 1024) -> None:
        remote_path = remote_path.lstrip("/")
        parent = "/".join(remote_path.split("/")[:-1])
        if parent:
            self.ensure_remote_dir(parent)
        raw = local_path.read_bytes()
        if len(raw) <= chunk_bytes:
            payload = {"type": "file", "format": "base64", "content": base64.b64encode(raw).decode("ascii")}
            self._proxy(
                f"api/contents/{remote_path}",
                method="PUT",
                data=json.dumps(payload).encode("utf-8"),
                content_type="application/json",
                timeout=180,
            )
            return
        chunks = [raw[i : i + chunk_bytes] for i in range(0, len(raw), chunk_bytes)]
        for idx, ch in enumerate(chunks, 1):
            payload = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(ch).decode("ascii"),
                "chunk": -1 if idx == len(chunks) else idx,
            }
            self._proxy(
                f"api/contents/{remote_path}",
                method="PUT",
                data=json.dumps(payload).encode("utf-8"),
                content_type="application/json",
                timeout=180,
            )

    def upload_dir(self, local_dir: Path, remote_dir: str) -> None:
        tar_local = self.out_dir / f"_up_{uuid.uuid4().hex[:8]}.tar.gz"
        tar_local.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_local, "w:gz") as tf:
            tf.add(local_dir, arcname=".")
        remote_tar = f"tmp/{tar_local.name}"
        try:
            self.upload_file(tar_local, remote_tar)
            self.exec(
                f"import os, subprocess; os.makedirs({remote_dir!r}, exist_ok=True); "
                f"subprocess.check_call(['tar', '-xzf', '/{remote_tar}', '-C', {remote_dir!r}]); "
                f"os.remove('/{remote_tar}')",
                timeout=120,
            )
        finally:
            tar_local.unlink(missing_ok=True)

    def download_file(self, remote_path: str, local_path: Path, *, timeout: int = 300) -> int:
        remote_path = remote_path.lstrip("/")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        data = self._proxy(f"files/{remote_path}", method="GET", timeout=timeout)
        tmp = local_path.with_suffix(local_path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(local_path)
        return len(data)

    def download_dir(self, remote_dir: str, local_dir: Path) -> None:
        tar_remote = f"/tmp/dl_{uuid.uuid4().hex[:8]}.tar.gz"
        self.exec(
            f"import subprocess; subprocess.check_call(['tar', '-czf', {tar_remote!r}, '-C', {remote_dir!r}, '.'])",
            timeout=180,
        )
        local_tar = self.out_dir / Path(tar_remote).name
        try:
            nbytes = self.download_file(tar_remote.lstrip("/"), local_tar, timeout=360)
            local_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local_tar, "r:gz") as tf:
                tf.extractall(local_dir)
            print(f"[SYNC] {remote_dir} -> {local_dir} ({nbytes / 1e6:.2f} MB)", flush=True)
        finally:
            local_tar.unlink(missing_ok=True)
            try:
                self.exec(f"import os; os.remove({tar_remote!r})", timeout=45)
            except Exception:
                pass

    def run_detached(
        self,
        log_path: str,
        shell_cmd: str,
        *,
        label: str,
        timeout_s: int,
        poll_s: int = 30,
    ) -> int:
        """Executa comando remoto com limite rígido de tempo (`timeout_s`) e heartbeat anti-idle."""
        launch_code = f"""
import subprocess, os
os.chdir('/content/projeto_camoes' if os.path.exists('/content/projeto_camoes') else '/content')
pid_file = {log_path!r} + '.pid'
rc_file = {log_path!r} + '.rc'
for f in (pid_file, rc_file):
    if os.path.exists(f): os.remove(f)
wrapped = f"({shell_cmd}) > {log_path} 2>&1; echo $? > {{rc_file}}"
p = subprocess.Popen(['bash', '-lc', wrapped], start_new_session=True)
open(pid_file, 'w').write(str(p.pid))
print('PID=' + str(p.pid))
"""
        r0 = self.exec(launch_code, timeout=60)
        print(f"[{label}] {r0.get('stdout', '').strip()} (timeout={timeout_s}s)", flush=True)

        t0 = time.perf_counter()
        while True:
            time.sleep(poll_s)
            elapsed = time.perf_counter() - t0
            check_code = f"""
import pathlib
rc_p = pathlib.Path({log_path!r} + '.rc')
log_p = pathlib.Path({log_path!r})
tail = '\\n'.join(log_p.read_text(errors='replace').splitlines()[-6:]) if log_p.exists() else ''
done = rc_p.exists()
rc = int(rc_p.read_text().strip()) if done else None
print(f'DONE={{done}} RC={{rc}}')
print('---TAIL---')
print(tail)
"""
            r = self.exec(check_code, timeout=60)
            out = r.get("stdout", "")
            first = out.splitlines()[0] if out.splitlines() else ""
            tail = out.split("---TAIL---\n", 1)[1] if "---TAIL---\n" in out else ""
            print(f"[{label} {elapsed / 60.0:.1f}m] {first}", flush=True)
            if tail.strip():
                print("  " + tail.strip().replace("\n", "\n  "), flush=True)

            if first.startswith("DONE=True"):
                return int(first.split("RC=")[1])
            if elapsed > timeout_s:
                self.exec(
                    f"import pathlib, os, signal\n"
                    f"p = pathlib.Path({log_path!r} + '.pid')\n"
                    f"if p.exists():\n"
                    f"    try: os.killpg(int(p.read_text().strip()), signal.SIGKILL)\n"
                    f"    except Exception: pass\n",
                    timeout=45,
                )
                raise TimeoutError(f"Etapa {label} excedeu limite de tempo ({timeout_s}s) e foi terminada.")

    def stop_vllm(self) -> None:
        self.exec(
            "import subprocess, time\n"
            "subprocess.run('pkill -9 -f \"vllm serve\" || true', shell=True)\n"
            "time.sleep(3)\n",
            timeout=60,
        )

    def start_vllm_and_wait(self, model_path: str, log_path: str, *, is_muse: bool = True, timeout_s: int = 480) -> None:
        self.stop_vllm()
        if is_muse:
            cmd = (
                f"vllm serve {model_path} --host 127.0.0.1 --port 8000 --dtype bfloat16 "
                f"--tensor-parallel-size 1 --max-model-len 8192 --gpu-memory-utilization 0.92 "
                f"--generation-config auto --enable-prefix-caching --enable-auto-tool-choice "
                f"--tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --language-model-only"
            )
        else:
            cmd = (
                f"vllm serve {model_path} --host 127.0.0.1 --port 8000 --dtype bfloat16 "
                f"--tensor-parallel-size 1 --max-model-len 8192 --gpu-memory-utilization 0.85 "
                f"--enable-prefix-caching"
            )
        self.exec(
            f"import subprocess; subprocess.Popen(['bash','-lc', f'{cmd} > {log_path} 2>&1'], start_new_session=True)",
            timeout=60,
        )
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            time.sleep(15)
            chk = self.exec(
                "import urllib.request\n"
                "try:\n"
                "    with urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=4) as r:\n"
                "        print('READY' if r.status == 200 else 'WAIT')\n"
                "except Exception:\n"
                "    print('WAIT')\n",
                timeout=45,
            )
            if "READY" in chk.get("stdout", ""):
                print(f"[vLLM] Pronto ({model_path}) em {time.perf_counter() - t0:.0f}s.", flush=True)
                return
        raise TimeoutError(f"vLLM ({model_path}) não ficou pronto em {timeout_s}s.")

    def delete(self) -> None:
        try:
            mcp_call("delete_runtime", {"name": self.runtime}, project=self.project, timeout=60)
            print(f"[COLAB] Runtime apagado: {self.runtime}", flush=True)
        finally:
            rem = mcp_call("list_runtimes", project=self.project, timeout=60).get("runtimes", [])
            print(f"[COLAB] Runtimes ativos confirmados após apagamento: {len(rem)}", flush=True)


def _check_local_prerequisites(args: argparse.Namespace) -> list[str]:
    required = [
        ROOT / "outputs/muse_exp5a_dpo/adapter_model.safetensors",
        ROOT / "outputs/muse_exp6a_dpo/adapter_model.safetensors",
        ROOT / "data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl",
        ROOT / "data/benchmarks/stratified_mcq/cultura_viva_10d_ids.json",
        ROOT / "data/benchmarks/stratified_mcq/pt_exams_6s_ids.json",
        ROOT / "data/phase5/cycle3_opcd/brief_teacher_40_prompts.jsonl",
        ROOT / "data/phase5/cycle3_opcd/opcd_480_prompts.jsonl",
        ROOT / "data/phase5/cycle3_injected_grammar/injected_grammar_pairs.jsonl",
    ]
    return [str(p) for p in required if not p.exists()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/cycle3_stage1")
    ap.add_argument("--max-cu", type=float, default=35.0, help="Teto rígido de CU da Etapa 1.")
    ap.add_argument("--cu-per-hour", type=float, default=13.5, help="Taxa conservadora A100 80GB (CU/h).")
    ap.add_argument("--quota-project", default=DEFAULT_QUOTA_PROJECT)
    ap.add_argument("--verdict-wait-s", type=int, default=180, help="Espera máxima pelo veredicto cego paralelo do Mac.")
    ap.add_argument("--dry-run", action="store_true", help="Valida pré-condições locais e imprime plano sem ligar GPU.")
    args = ap.parse_args()

    missing = _check_local_prerequisites(args)
    if args.dry_run:
        plan = {
            "dry_run": True,
            "max_cu": args.max_cu,
            "cu_per_hour": args.cu_per_hour,
            "out_dir": str(args.out_dir),
            "missing_local_files": missing,
            "steps": [
                {"step": 1, "name": "setup_download_upload", "est_cu": 4.8, "timeout_s": 1500},
                {"step": 2, "name": "ruler_276_unbiased_cat_and_200_injected", "est_cu": 4.0, "timeout_s": 1500},
                {"step": 3, "name": "6a_brief_40_plus_eval_plus_408_chat_rollouts", "est_cu": 5.8, "timeout_s": 2100},
                {"step": 4, "name": "base_eval_plus_72_replay_rollouts", "est_cu": 4.5, "timeout_s": 1800},
                {"step": 5, "name": "opcd_480_train_and_3ckpt_ruler", "est_cu": 6.2, "timeout_s": 2100},
                {"step": 6, "name": "eval_opcd_best_ckpt", "est_cu": 6.0, "timeout_s": 2100},
                {"step": 7, "name": "priority_sum_else_amalia_then_5a", "est_cu": 3.2, "timeout_s": 1500},
            ],
            "total_est_cu": 34.5,
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0 if not missing else 1

    if missing:
        raise FileNotFoundError(f"Ficheiros obrigatórios em falta antes de ligar GPU: {missing}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rt: Stage1ColabClient | None = None
    t_alloc = time.perf_counter()

    def cu_used() -> float:
        return ((time.perf_counter() - t_alloc) / 3600.0) * args.cu_per_hour

    def require_budget(step_name: str, need_cu: float) -> bool:
        used = cu_used()
        if used + need_cu > args.max_cu:
            print(
                f"[BUDGET STOP] {step_name} precisa ~{need_cu:.1f} CU, mas já vão {used:.2f}/{args.max_cu:.1f} CU — a saltar.",
                flush=True,
            )
            return False
        return True

    report: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_cu": args.max_cu,
        "steps_completed": [],
        "brief_teacher_passed": None,
        "best_sum_spec": None,
        "best_opcd_ckpt": None,
        "error": None,
    }

    try:
        # ===== PASSO 1: Alocar GPU >= 75 GB + Setup + Download + Upload =====
        rt = Stage1ColabClient.allocate_gpu_ge75gb(project=args.quota_project, out_dir=args.out_dir)
        t_alloc = time.perf_counter()
        rc = rt.run_detached(
            "/content/c3_step1_setup.log",
            f"rm -rf /content/projeto_camoes && git clone --depth 1 {REPO_URL} /content/projeto_camoes && "
            f"cd /content/projeto_camoes && "
            f"pip install -q -U 'transformers>=5.15.0' accelerate peft bitsandbytes spylls datasets openai safetensors && "
            f"pip install -q -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly && "
            f"pip install -q -e . && "
            f"HF_XET_HIGH_PERFORMANCE=1 python3 -c \"from huggingface_hub import snapshot_download; snapshot_download({MUSE_ID!r})\"",
            label="Step1-Setup",
            timeout_s=1500,
        )
        if rc != 0:
            raise RuntimeError(f"Step1-Setup falhou RC={rc}")
        rt.upload_dir(ROOT / "outputs/muse_exp5a_dpo", "/content/projeto_camoes/outputs/muse_exp5a_dpo")
        rt.upload_dir(ROOT / "outputs/muse_exp6a_dpo", "/content/projeto_camoes/outputs/muse_exp6a_dpo")
        rt.upload_dir(ROOT / "data/phase5/cycle3_opcd", "/content/projeto_camoes/data/phase5/cycle3_opcd")
        rt.upload_file(
            ROOT / "data/phase5/cycle3_injected_grammar/injected_grammar_pairs.jsonl",
            "content/projeto_camoes/data/phase5/cycle3_injected_grammar/injected_grammar_pairs.jsonl",
        )
        report["steps_completed"].append("step1_setup")

        # ===== PASSO 2: Régua imparcial (276 Base+AMALIA, with_sp + no_sp, cat) + 200 injetados =====
        if require_budget("Step2-Ruler", 4.5):
            # Ensaio rápido de 2 itens na régua (sem trava de custo) antes de correr tudo
            rc_sm = rt.run_detached(
                "/content/c3_step2_smoke.log",
                "head -n 2 data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl > /tmp/r2.jsonl && "
                "python3 scripts/score_minimal_pairs_ruler.py --ruler /tmp/r2.jsonl --origins all "
                "--spec base --spec 5a=outputs/muse_exp5a_dpo:1.0 --spec 6a=outputs/muse_exp6a_dpo:1.0 "
                "--spec sum_1_1=outputs/muse_exp5a_dpo:1.0+outputs/muse_exp6a_dpo:1.0 "
                "--max-seq-len 768 --probe-items 0 --max-projected-cu 0 --out-json /tmp/r2_out.json",
                label="Step2-Smoke2",
                timeout_s=360,
            )
            if rc_sm != 0:
                raise RuntimeError(f"Step2-Smoke2 falhou RC={rc_sm}")

            rc_r = rt.run_detached(
                "/content/c3_step2_ruler.log",
                "python3 scripts/score_minimal_pairs_ruler.py "
                "--ruler data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl "
                "--origins unbiased --include-no-sys --max-seq-len 768 "
                "--probe-items 20 --max-projected-cu 5.0 "
                "--spec base "
                "--spec 5a=outputs/muse_exp5a_dpo:1.0 "
                "--spec 6a=outputs/muse_exp6a_dpo:1.0 "
                "--spec sum_1_1=outputs/muse_exp5a_dpo:1.0+outputs/muse_exp6a_dpo:1.0 "
                "--spec sum_07_07=outputs/muse_exp5a_dpo:0.7+outputs/muse_exp6a_dpo:0.7 "
                "--injected-pairs data/phase5/cycle3_injected_grammar/injected_grammar_pairs.jsonl "
                "--injected-limit 200 "
                "--out-json results/cycle3_stage1/ruler_step2.json",
                label="Step2-Ruler",
                timeout_s=1500,
            )
            rt.download_file(
                "content/projeto_camoes/results/cycle3_stage1/ruler_step2.json",
                args.out_dir / "ruler_step2.json",
            )
            if rc_r != 0:
                raise RuntimeError(f"Step2-Ruler abortado/falhou RC={rc_r}")
            r2 = json.loads((args.out_dir / "ruler_step2.json").read_text(encoding="utf-8"))
            # Verificar se alguma soma venceu 5a e 6a na régua imparcial (IC 95% > 0 vs ambas)
            cand_dec = r2.get("candidate_selection_unbiased") or {}
            best_sum = None
            best_gain = 0.0
            for cname, info_c in cand_dec.items():
                if info_c.get("beats_both_ci95"):
                    gain = min(float(info_c.get("vs_5a_mean_diff") or 0.0), float(info_c.get("vs_6a_mean_diff") or 0.0))
                    if gain > best_gain:
                        best_gain = gain
                        best_sum = cname
            report["best_sum_spec"] = best_sum
            report["steps_completed"].append("step2_ruler")

        # ===== PASSO 3: 6A em vLLM -> Prof. Breve (40) + 6A @2048/MCQ estrat. + 408 rollouts chat_6a =====
        if require_budget("Step3-6A", 5.8):
            rc_m6 = rt.run_detached(
                "/content/c3_step3_merge6a.log",
                "rm -rf /content/merged_6a && python3 scripts/merge_muse_lora_for_vllm.py "
                "--adapters outputs/muse_exp6a_dpo --output-dir /content/merged_6a",
                label="Step3-Merge6A",
                timeout_s=600,
            )
            if rc_m6 != 0:
                raise RuntimeError(f"Merge 6A falhou RC={rc_m6}")
            rt.start_vllm_and_wait("/content/merged_6a", "/content/vllm_6a.log", is_muse=True)

            # Ensaio 2 itens (prof. breve + eval)
            rc_s3 = rt.run_detached(
                "/content/c3_step3_smoke2.log",
                "python3 scripts/generate_cycle3_opcd_rollouts.py --mode brief_teacher_40 "
                "--prompts data/phase5/cycle3_opcd/brief_teacher_40_prompts.jsonl --limit 2 "
                "--model /content/merged_6a --output /tmp/bt_smoke.jsonl && "
                "python3 scripts/eval_qwen4_vllm.py --model /content/merged_6a --model-family muse_glimmer "
                "--benchmarks camoes_eval_60,camoes_eval_60_nosys,cultura_viva_10d,pt_exams_6s "
                "--limit 2 --mcq-max-tokens 1536 --p3b3-max-tokens 2048 --seed 42 --out-dir /tmp/e6a_smoke",
                label="Step3-Smoke2",
                timeout_s=360,
            )
            if rc_s3 != 0:
                raise RuntimeError(f"Step3-Smoke2 falhou RC={rc_s3}")

            # 3a. Gerar 40 pares brief vs standard e sincronizar JÁ para julgamento paralelo no Mac!
            rc_bt = rt.run_detached(
                "/content/c3_step3_brief40.log",
                "python3 scripts/generate_cycle3_opcd_rollouts.py --mode brief_teacher_40 "
                "--prompts data/phase5/cycle3_opcd/brief_teacher_40_prompts.jsonl "
                "--model /content/merged_6a --concurrency 24 "
                "--output results/cycle3_stage1/brief_teacher_40/pairs.jsonl",
                label="Step3a-Brief40",
                timeout_s=600,
            )
            if rc_bt != 0:
                raise RuntimeError(f"Step3a-Brief40 falhou RC={rc_bt}")
            rt.download_dir(
                "/content/projeto_camoes/results/cycle3_stage1/brief_teacher_40",
                args.out_dir / "brief_teacher_40",
            )
            (args.out_dir / "BRIEF_TEACHER_READY.json").write_text(
                json.dumps({"ready": True, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2),
                encoding="utf-8",
            )

            # 3b. Enquanto o juiz cego Neon High corre no Mac, avaliar 6A @2048 + MCQ estratificados!
            rc_e6 = rt.run_detached(
                "/content/c3_step3_eval6a.log",
                "python3 scripts/eval_qwen4_vllm.py --model /content/merged_6a --model-family muse_glimmer "
                "--benchmarks camoes_eval_60,camoes_eval_60_nosys,cultura_viva_10d,pt_exams_6s "
                "--mcq-max-tokens 1536 --p3b3-max-tokens 2048 --seed 42 --concurrency 24 "
                "--out-dir results/cycle3_stage1/eval_6a_2048",
                label="Step3b-Eval6A",
                timeout_s=1200,
            )
            if rc_e6 != 0:
                raise RuntimeError(f"Step3b-Eval6A falhou RC={rc_e6}")
            rt.download_dir(
                "/content/projeto_camoes/results/cycle3_stage1/eval_6a_2048",
                args.out_dir / "eval_6a_2048",
            )

            # 3c. Ler critério de comprimento + veredicto cego do Mac
            bt_sum = json.loads((args.out_dir / "brief_teacher_40/brief_teacher_summary.json").read_text(encoding="utf-8"))
            len_ok = bool(bt_sum.get("length_criterion_ge_25pct_passed"))
            verdict_file = args.out_dir / "BRIEF_TEACHER_VERDICT.json"
            t_wait = time.perf_counter()
            while len_ok and not verdict_file.exists() and (time.perf_counter() - t_wait) < args.verdict_wait_s:
                time.sleep(10)
            blind_ok = bool(json.loads(verdict_file.read_text(encoding="utf-8")).get("passed")) if verdict_file.exists() else False
            brief_passed = len_ok and blind_ok
            report["brief_teacher_passed"] = brief_passed
            print(f"[BRIEF TEACHER] length>=25%: {len_ok} | blind_ok: {blind_ok} -> PASSED={brief_passed}", flush=True)

            # 3d. Se o professor breve PASSOU, gerar os 408 rollouts chat COM A 6A AINDA QUENTE!
            if brief_passed and require_budget("Step3d-ChatRollouts", 2.5):
                rc_cr_sm = rt.run_detached(
                    "/content/c3_step3_chat_smoke.log",
                    "python3 scripts/generate_cycle3_opcd_rollouts.py --mode chat_6a --limit 2 "
                    "--prompts data/phase5/cycle3_opcd/opcd_480_prompts.jsonl "
                    "--model /content/merged_6a --output /tmp/chat_smoke.jsonl",
                    label="Step3d-Smoke2",
                    timeout_s=300,
                )
                if rc_cr_sm != 0:
                    raise RuntimeError(f"Step3d-Smoke2 falhou RC={rc_cr_sm}")
                rc_cr = rt.run_detached(
                    "/content/c3_step3_chat_rollouts.log",
                    "python3 scripts/generate_cycle3_opcd_rollouts.py --mode chat_6a "
                    "--prompts data/phase5/cycle3_opcd/opcd_480_prompts.jsonl "
                    "--model /content/merged_6a --concurrency 24 "
                    "--target-student-chat 204 --target-teacher-chat 204 "
                    "--output results/cycle3_stage1/opcd_rollouts/chat_6a_rollouts.jsonl",
                    label="Step3d-Chat6A",
                    timeout_s=1200,
                )
                if rc_cr != 0:
                    raise RuntimeError(f"Step3d-Chat6A falhou RC={rc_cr}")
                rt.download_dir(
                    "/content/projeto_camoes/results/cycle3_stage1/opcd_rollouts",
                    args.out_dir / "opcd_rollouts",
                )
            rt.stop_vllm()
            report["steps_completed"].append("step3_6a")

        # ===== PASSO 4: Muse Base @2048 + MCQ estrat. + 72 rollouts replay_base =====
        if require_budget("Step4-Base", 4.5):
            rt.start_vllm_and_wait(MUSE_ID, "/content/vllm_base.log", is_muse=True)
            rc_sb = rt.run_detached(
                "/content/c3_step4_smoke2.log",
                f"python3 scripts/eval_qwen4_vllm.py --model {MUSE_ID} --model-family muse_glimmer "
                "--benchmarks camoes_eval_60,camoes_eval_60_nosys,cultura_viva_10d,pt_exams_6s "
                "--limit 2 --mcq-max-tokens 1536 --p3b3-max-tokens 2048 --seed 42 --out-dir /tmp/eb_smoke",
                label="Step4-Smoke2",
                timeout_s=360,
            )
            if rc_sb != 0:
                raise RuntimeError(f"Step4-Smoke2 falhou RC={rc_sb}")

            rc_eb = rt.run_detached(
                "/content/c3_step4_eval_base.log",
                f"python3 scripts/eval_qwen4_vllm.py --model {MUSE_ID} --model-family muse_glimmer "
                "--benchmarks camoes_eval_60,camoes_eval_60_nosys,cultura_viva_10d,pt_exams_6s "
                "--mcq-max-tokens 1536 --p3b3-max-tokens 2048 --seed 42 --concurrency 24 "
                "--out-dir results/cycle3_stage1/eval_base_2048",
                label="Step4a-EvalBase",
                timeout_s=1200,
            )
            if rc_eb != 0:
                raise RuntimeError(f"Step4a-EvalBase falhou RC={rc_eb}")
            rt.download_dir(
                "/content/projeto_camoes/results/cycle3_stage1/eval_base_2048",
                args.out_dir / "eval_base_2048",
            )

            if report["brief_teacher_passed"] and require_budget("Step4b-ReplayBase", 1.8):
                rc_rb = rt.run_detached(
                    "/content/c3_step4_replay.log",
                    f"python3 scripts/generate_cycle3_opcd_rollouts.py --mode replay_base --limit 2 "
                    f"--prompts data/phase5/cycle3_opcd/opcd_480_prompts.jsonl --model {MUSE_ID} --output /tmp/rep_sm.jsonl && "
                    f"python3 scripts/generate_cycle3_opcd_rollouts.py --mode replay_base "
                    f"--prompts data/phase5/cycle3_opcd/opcd_480_prompts.jsonl --model {MUSE_ID} --concurrency 16 "
                    f"--target-math 36 --target-tool 36 "
                    f"--output results/cycle3_stage1/opcd_rollouts/replay_base_rollouts.jsonl && "
                    f"python3 scripts/generate_cycle3_opcd_rollouts.py --mode combine "
                    f"--chat-rollouts results/cycle3_stage1/opcd_rollouts/chat_6a_rollouts.jsonl "
                    f"--replay-rollouts results/cycle3_stage1/opcd_rollouts/replay_base_rollouts.jsonl "
                    f"--output results/cycle3_stage1/opcd_rollouts/opcd_train_480.jsonl",
                    label="Step4b-ReplayBase",
                    timeout_s=1200,
                )
                if rc_rb != 0:
                    raise RuntimeError(f"Step4b-ReplayBase falhou RC={rc_rb}")
                rt.download_dir(
                    "/content/projeto_camoes/results/cycle3_stage1/opcd_rollouts",
                    args.out_dir / "opcd_rollouts",
                )
            rt.stop_vllm()
            report["steps_completed"].append("step4_base")

        # ===== PASSO 5: Piloto OPCD (~480 ex., --save-every 20) + Régua em 3 checkpoints =====
        if report["brief_teacher_passed"] and require_budget("Step5-OPCD", 6.2):
            rc_tr = rt.run_detached(
                "/content/c3_step5_opcd.log",
                "python3 scripts/train_muse_opcd.py "
                "--dataset results/cycle3_stage1/opcd_rollouts/opcd_train_480.jsonl "
                "--output-dir outputs/muse_c3_opcd_pilot "
                "--teacher-adapter outputs/muse_exp6a_dpo "
                "--student-init-adapter outputs/muse_exp6a_dpo "
                "--max-seq-len 3072 --epochs 1.0 --grad-accum 8 --lr 1.0e-5 --save-every 20",
                label="Step5a-TrainOPCD",
                timeout_s=1500,
            )
            if rc_tr != 0:
                raise RuntimeError(f"Step5a-TrainOPCD falhou RC={rc_tr}")

            # Descobrir dinamicamente até 3 checkpoints (2 intermédios + final) para nunca falhar se < 41 passos
            ckpt_probe = rt.exec(
                "import glob, json, os\n"
                "base = '/content/projeto_camoes/outputs/muse_c3_opcd_pilot'\n"
                "ckpts = sorted(glob.glob(base + '/checkpoint-step-*'))[:2]\n"
                "specs = [(os.path.basename(c).replace('-', '_'), os.path.relpath(c, '/content/projeto_camoes')) for c in ckpts]\n"
                "specs.append(('final', 'outputs/muse_c3_opcd_pilot'))\n"
                "print(json.dumps(specs))\n",
                timeout=60,
            )
            ckpt_specs = json.loads(ckpt_probe["stdout"].strip().splitlines()[-1])
            spec_flags = " ".join(f"--spec {name}={relp}:1.0" for name, relp in ckpt_specs)
            ckpt_map = {name: relp for name, relp in ckpt_specs}

            rc_rc = rt.run_detached(
                "/content/c3_step5_ruler_ckpts.log",
                f"python3 scripts/score_minimal_pairs_ruler.py "
                f"--ruler data/benchmarks/ptpt_minimal_pairs_ruler/ruler.jsonl "
                f"--origins unbiased --include-no-sys --max-seq-len 768 "
                f"--probe-items 20 --max-projected-cu 3.0 "
                f"{spec_flags} "
                f"--out-json results/cycle3_stage1/ruler_opcd_ckpts.json",
                label="Step5b-Ruler3Ckpts",
                timeout_s=900,
            )
            rt.download_file(
                "content/projeto_camoes/results/cycle3_stage1/ruler_opcd_ckpts.json",
                args.out_dir / "ruler_opcd_ckpts.json",
            )
            if rc_rc != 0:
                raise RuntimeError(f"Step5b-Ruler3Ckpts falhou RC={rc_rc}")
            rc_data = json.loads((args.out_dir / "ruler_opcd_ckpts.json").read_text(encoding="utf-8"))
            best_k = max(
                rc_data["specs_summary"].items(),
                key=lambda kv: float(kv[1]["overall"]["mean_margin_nats"]),
            )[0]
            best_remote_ckpt = ckpt_map[best_k]
            report["best_opcd_ckpt"] = best_k
            rt.download_dir(f"/content/projeto_camoes/{best_remote_ckpt}", ROOT / "outputs/muse_c3_opcd_pilot_best")
            rt.download_file(
                "content/projeto_camoes/outputs/muse_c3_opcd_pilot/train_summary.json",
                args.out_dir / "opcd_train_summary.json",
            )
            report["steps_completed"].append("step5_opcd")

            # ===== PASSO 6: Avaliação do Destilado vencedor =====
            if require_budget("Step6-EvalOPCD", 6.0):
                rc_mo = rt.run_detached(
                    "/content/c3_step6_merge.log",
                    f"rm -rf /content/merged_opcd && python3 scripts/merge_muse_lora_for_vllm.py "
                    f"--adapters {best_remote_ckpt} --output-dir /content/merged_opcd",
                    label="Step6-MergeOPCD",
                    timeout_s=600,
                )
                if rc_mo != 0:
                    raise RuntimeError(f"Merge OPCD falhou RC={rc_mo}")
                rt.start_vllm_and_wait("/content/merged_opcd", "/content/vllm_opcd.log", is_muse=True)
                rc_eo = rt.run_detached(
                    "/content/c3_step6_eval.log",
                    "python3 scripts/eval_qwen4_vllm.py --model /content/merged_opcd --model-family muse_glimmer "
                    "--benchmarks camoes_eval_60,camoes_eval_60_nosys,pt_c,alba_mcq,cultura_viva,pt_exams,iave_clean,cultura_viva_10d,pt_exams_6s,tool_calling_pt "
                    "--limit 2 --mcq-max-tokens 1536 --iave-max-tokens 1536 --p3b3-max-tokens 2048 --seed 42 --out-dir /tmp/eo_sm && "
                    "python3 scripts/eval_qwen4_vllm.py --model /content/merged_opcd --model-family muse_glimmer "
                    "--benchmarks camoes_eval_60,camoes_eval_60_nosys,pt_c,alba_mcq,cultura_viva,pt_exams,iave_clean,cultura_viva_10d,pt_exams_6s,tool_calling_pt "
                    "--mcq-limit 240 --mcq-max-tokens 1536 --iave-max-tokens 1536 --p3b3-max-tokens 2048 --seed 42 --concurrency 24 "
                    "--out-dir results/cycle3_stage1/eval_opcd_best",
                    label="Step6-EvalOPCD",
                    timeout_s=1800,
                )
                rt.stop_vllm()
                if rc_eo != 0:
                    raise RuntimeError(f"Step6-EvalOPCD falhou RC={rc_eo}")
                rt.download_dir(
                    "/content/projeto_camoes/results/cycle3_stage1/eval_opcd_best",
                    args.out_dir / "eval_opcd_best",
                )
                report["steps_completed"].append("step6_eval_opcd")

        # ===== PASSO 7 (Prioridade #13): Soma se passou na régua; senão AMALIA primeiro, 5A só se sobrar =====
        if report["best_sum_spec"] and require_budget("Step7-SumPriority", 5.5):
            w_args = "1.0 1.0" if report["best_sum_spec"] == "sum_1_1" else "0.7 0.7"
            rc_ms = rt.run_detached(
                "/content/c3_step7_merge_sum.log",
                f"rm -rf /content/merged_sum && python3 scripts/merge_muse_lora_for_vllm.py "
                f"--adapters outputs/muse_exp5a_dpo outputs/muse_exp6a_dpo --weights {w_args} "
                f"--output-dir /content/merged_sum",
                label="Step7-MergeSum",
                timeout_s=600,
            )
            if rc_ms != 0:
                raise RuntimeError(f"Merge Soma falhou RC={rc_ms}")
            rt.start_vllm_and_wait("/content/merged_sum", "/content/vllm_sum.log", is_muse=True)
            rc_es = rt.run_detached(
                "/content/c3_step7_eval_sum.log",
                "python3 scripts/eval_qwen4_vllm.py --model /content/merged_sum --model-family muse_glimmer "
                "--benchmarks camoes_eval_60,camoes_eval_60_nosys,pt_c,alba_mcq,cultura_viva,pt_exams,iave_clean,cultura_viva_10d,pt_exams_6s,tool_calling_pt "
                "--limit 2 --mcq-max-tokens 1536 --iave-max-tokens 1536 --p3b3-max-tokens 2048 --seed 42 --out-dir /tmp/es_sm && "
                "python3 scripts/eval_qwen4_vllm.py --model /content/merged_sum --model-family muse_glimmer "
                "--benchmarks camoes_eval_60,camoes_eval_60_nosys,pt_c,alba_mcq,cultura_viva,pt_exams,iave_clean,cultura_viva_10d,pt_exams_6s,tool_calling_pt "
                "--mcq-limit 240 --mcq-max-tokens 1536 --iave-max-tokens 1536 --p3b3-max-tokens 2048 --seed 42 --concurrency 24 "
                "--out-dir results/cycle3_stage1/eval_sum_best",
                label="Step7-EvalSum",
                timeout_s=1800,
            )
            rt.stop_vllm()
            if rc_es == 0:
                rt.download_dir(
                    "/content/projeto_camoes/results/cycle3_stage1/eval_sum_best",
                    args.out_dir / "eval_sum_best",
                )
                report["steps_completed"].append("step7_sum")

        # AMALIA em cultura_viva_10d + pt_exams_6s (prioridade quando não há soma, ou se sobrar CU)
        if require_budget("Step7-AMALIA-StratMCQ", 1.3):
            rt.start_vllm_and_wait(AMALIA_ID, "/content/vllm_amalia.log", is_muse=False)
            rc_am = rt.run_detached(
                "/content/c3_step7_amalia.log",
                f"python3 scripts/eval_qwen4_vllm.py --model {AMALIA_ID} --model-family generic "
                "--benchmarks cultura_viva_10d,pt_exams_6s --limit 2 --mcq-max-tokens 256 --seed 42 --out-dir /tmp/am_sm && "
                f"python3 scripts/eval_qwen4_vllm.py --model {AMALIA_ID} --model-family generic "
                "--benchmarks cultura_viva_10d,pt_exams_6s --mcq-max-tokens 256 --seed 42 --concurrency 32 "
                "--out-dir results/cycle3_stage1/eval_amalia_strat_mcq",
                label="Step7-AMALIA",
                timeout_s=600,
            )
            rt.stop_vllm()
            if rc_am == 0:
                rt.download_dir(
                    "/content/projeto_camoes/results/cycle3_stage1/eval_amalia_strat_mcq",
                    args.out_dir / "eval_amalia_strat_mcq",
                )
                report["steps_completed"].append("step7_amalia_strat_mcq")

        # 5A em cultura_viva_10d + pt_exams_6s APENAS se ainda sobrar orçamento dentro de 35 CU
        if require_budget("Step7-5A-StratMCQ", 2.0):
            rc_m5 = rt.run_detached(
                "/content/c3_step7_merge5a.log",
                "rm -rf /content/merged_5a && python3 scripts/merge_muse_lora_for_vllm.py "
                "--adapters outputs/muse_exp5a_dpo --output-dir /content/merged_5a",
                label="Step7-Merge5A",
                timeout_s=600,
            )
            if rc_m5 == 0:
                rt.start_vllm_and_wait("/content/merged_5a", "/content/vllm_5a.log", is_muse=True)
                rc_e5 = rt.run_detached(
                    "/content/c3_step7_eval5a.log",
                    "python3 scripts/eval_qwen4_vllm.py --model /content/merged_5a --model-family muse_glimmer "
                    "--benchmarks cultura_viva_10d,pt_exams_6s --limit 2 --mcq-max-tokens 1536 --seed 42 --out-dir /tmp/e5_sm && "
                    "python3 scripts/eval_qwen4_vllm.py --model /content/merged_5a --model-family muse_glimmer "
                    "--benchmarks cultura_viva_10d,pt_exams_6s --mcq-max-tokens 1536 --seed 42 --concurrency 24 "
                    "--out-dir results/cycle3_stage1/eval_5a_strat_mcq",
                    label="Step7-Eval5A",
                    timeout_s=900,
                )
                rt.stop_vllm()
                if rc_e5 == 0:
                    rt.download_dir(
                        "/content/projeto_camoes/results/cycle3_stage1/eval_5a_strat_mcq",
                        args.out_dir / "eval_5a_strat_mcq",
                    )
                    report["steps_completed"].append("step7_5a_strat_mcq")

    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # Apagar GPU INCONDICIONALMENTE em qualquer saída!
        if rt is not None:
            try:
                rt.stop_vllm()
            except Exception:
                pass
            rt.delete()
        report["estimated_cu_used"] = round(cu_used(), 2)
        report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (args.out_dir / "STAGE1_DONE.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[STAGE1 FINISHED] {json.dumps(report, ensure_ascii=False)}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
