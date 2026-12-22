#!/usr/bin/env python3
"""Orquestrador completo e à prova de falhas da Etapa 1 do Ciclo 3 (`CAMÕES-Muse-30B-v0.3`).

Cumpre integralmente todas as salvaguardas pré-registadas (`docs/PHASE5_CYCLE3_PLAN.md`) e as 7 correções
da 2.ª revisão do Passo 0:
  1. **Zero `SyntaxError` nos comandos remotos:** todos os comandos shell são codificados em base64 para `.sh`
     + wrapper com `.rc` atómico (`mv -f`) e `launch_id` idempotente (retries de `exec` nunca duplicam processos).
  2. **Régua não-fatal:** falha ou `exit 2` da régua no Passo 2 avança para o Passo 3 sem soma; no Passo 5b faz
     fallback seguro para o checkpoint `final`.
  3. **Teto rígido de `35,0 CU` com livro-razão (`cu_ledger.json`):** `run_detached` e `start_vllm_and_wait`
     limitam sempre o tempo a `min(timeout_s, segundos_restantes_até_max_cu)` e acumulam CU entre retomas.
  4. **Resiliência de rede e `--resume`:** 5 tentativas com *backoff* em `_proxy` (uploads/downloads),
     uploads `.tar` sem gzip em paralelo com o `pip`+download do Passo 1, exclusão de `checkpoint-step-*`
     no download de `final`, e `--resume` que salta passos já sincronizados no Mac.
  5. **Veredicto do professor breve antes do treino (Passo 5):** se a redução de palavras `>= 25%` passar,
     gera logo os rollouts `chat_6a` (3d) e `replay_base` (4b) com os modelos quentes e só exige
     `BRIEF_TEACHER_VERDICT.json` antes do Passo 5 (espera máxima `600 s` = 10 min).
  6. **Higiene de disco e VRAM:** apaga cada `/content/merged_*` imediatamente após uso, imprime `df -h /content`
     em cada passo, mata `vllm serve` + `VLLM::EngineCore` e confirma `< 2 GB` de VRAM usada antes de avançar.
  7. **GPU apagada incondicionalmente no `finally`** em qualquer saída, confirmando `0` runtimes ativos.

NOTA: Este script NÃO liga GPU com `--dry-run`.
"""

from __future__ import annotations

import argparse
import base64
import http.client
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
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
COLAB_MCP_URL = "https://colaboratory.googleapis.com/mcp"
DEFAULT_QUOTA_PROJECT = os.environ.get("COLAB_QUOTA_PROJECT", "aideal-488315")
REPO_URL = "https://github.com/serraoafonso/projeto_camoes.git"
MUSE_ID = "meta-models/Muse-Glimmer-1.5-30B"
AMALIA_ID = "amalia-llm/AMALIA-9B-0626-DPO"

_TOKEN_CACHE: tuple[str, float] = ("", 0.0)


class BudgetExhaustedError(RuntimeError):
    """Lançada quando o teto rígido de CU é atingido durante a execução."""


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


def _load_cu_ledger(path: Path, *, reset: bool = False) -> dict[str, Any]:
    if not reset and path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "cumulative_cu" in data:
                return data
        except Exception:
            pass
    return {"cumulative_cu": 0.0, "sessions": []}


def _save_cu_ledger(
    path: Path,
    ledger: dict[str, Any],
    *,
    session_id: str,
    prior_cu: float,
    session_cu: float,
    status: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sessions = [s for s in ledger.get("sessions", []) if s.get("session_id") != session_id]
    sessions.append(
        {
            "session_id": session_id,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "session_cu": round(session_cu, 3),
            "status": status,
        }
    )
    out = {
        "cumulative_cu": round(prior_cu + session_cu, 3),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sessions": sessions,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class Stage1ColabClient:
    """Cliente Colab MCP com GPU >= 75 GB, lançamentos base64 idempotentes, retries no proxy e teto rígido."""

    def __init__(
        self,
        runtime_name: str,
        session_name: str,
        *,
        project: str,
        out_dir: Path,
        remaining_budget_s_fn: Callable[[], float] | None = None,
    ) -> None:
        self.runtime = runtime_name
        self.session = session_name
        self.project = project
        self.out_dir = out_dir
        self.remaining_budget_s_fn = remaining_budget_s_fn

    def _effective_timeout(self, timeout_s: int, label: str) -> int:
        if self.remaining_budget_s_fn is None:
            return int(timeout_s)
        rem = float(self.remaining_budget_s_fn())
        if rem <= 5.0:
            raise BudgetExhaustedError(f"Teto de CU atingido antes de {label} (restam {rem:.1f}s).")
        return max(1, int(min(float(timeout_s), rem)))

    @classmethod
    def allocate_gpu_ge75gb(
        cls,
        *,
        project: str,
        out_dir: Path,
        max_rounds: int = 30,
        retry_sleep_s: int = 60,
        remaining_budget_s_fn: Callable[[], float] | None = None,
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
        client = cls(
            rt["name"],
            sess["name"],
            project=project,
            out_dir=out_dir,
            remaining_budget_s_fn=remaining_budget_s_fn,
        )

        chk = client.exec(
            "import subprocess\n"
            "out = subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader,nounits'], text=True).strip()\n"
            "print(out)\n",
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
        max_attempts: int = 5,
    ) -> bytes:
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            try:
                conn = mcp_call("get_runtime", {"name": self.runtime}, project=self.project, timeout=60)["connectionInfo"]
                url = conn["url"].rstrip("/") + "/" + path.lstrip("/")
                headers = {"X-Colab-Runtime-Proxy-Token": conn["token"]}
                if content_type:
                    headers["Content-Type"] = content_type
                req = urllib.request.Request(url, data=data, headers=headers, method=method)
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (408, 429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                    wait_s = min(3 * (2**attempt), 30)
                    print(f"  [_proxy retry {attempt + 1}/{max_attempts}] HTTP {exc.code} em {path}; espera {wait_s}s", flush=True)
                    time.sleep(wait_s)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                last_err = exc
                if attempt + 1 < max_attempts:
                    wait_s = min(3 * (2**attempt), 30)
                    print(f"  [_proxy retry {attempt + 1}/{max_attempts}] {type(exc).__name__} em {path}; espera {wait_s}s", flush=True)
                    time.sleep(wait_s)
                    continue
                raise
        raise last_err or RuntimeError(f"Proxy falhou em {path}")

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
        """Envia diretório usando tar SEM gzip (muito mais rápido para safetensors)."""
        tar_local = self.out_dir / f"_up_{uuid.uuid4().hex[:8]}.tar"
        tar_local.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_local, "w") as tf:
            tf.add(local_dir, arcname=".")
        remote_tar = f"tmp/{tar_local.name}"
        try:
            self.upload_file(tar_local, remote_tar)
            self.exec(
                "import os, subprocess\n"
                f"remote_dir = {remote_dir!r}\n"
                f"remote_tar = {'/' + remote_tar!r}\n"
                "os.makedirs(remote_dir, exist_ok=True)\n"
                "subprocess.check_call(['tar', '-xf', remote_tar, '-C', remote_dir])\n"
                "if os.path.exists(remote_tar): os.remove(remote_tar)\n",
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

    def download_dir(
        self,
        remote_dir: str,
        local_dir: Path,
        *,
        exclude_globs: list[str] | None = None,
    ) -> None:
        """Descarrega diretório em tar sem gzip, excluindo padrões opcionais (ex.: `checkpoint-step-*`)."""
        tar_remote = f"/tmp/dl_{uuid.uuid4().hex[:8]}.tar"
        excludes = list(exclude_globs or [])
        self.exec(
            "import subprocess\n"
            f"cmd = ['tar'] + ['--exclude=' + g for g in {excludes!r}] + ['-cf', {tar_remote!r}, '-C', {remote_dir!r}, '.']\n"
            "subprocess.check_call(cmd)\n",
            timeout=180,
        )
        local_tar = self.out_dir / Path(tar_remote).name
        try:
            nbytes = self.download_file(tar_remote.lstrip("/"), local_tar, timeout=360)
            local_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local_tar, "r:*") as tf:
                tf.extractall(local_dir)
            print(f"[SYNC] {remote_dir} -> {local_dir} ({nbytes / 1e6:.2f} MB)", flush=True)
        finally:
            local_tar.unlink(missing_ok=True)
            try:
                self.exec(
                    "import os\n"
                    f"p = {tar_remote!r}\n"
                    "if os.path.exists(p): os.remove(p)\n",
                    timeout=45,
                )
            except Exception:
                pass

    def rm_remote_dir(self, remote_dir: str) -> None:
        try:
            self.exec(
                "import shutil, os\n"
                f"p = {remote_dir!r}\n"
                "if os.path.exists(p): shutil.rmtree(p, ignore_errors=True)\n",
                timeout=60,
            )
            print(f"[CLEANUP] Removido na VM: {remote_dir}", flush=True)
        except Exception as exc:
            print(f"  [WARN] Falha ao remover {remote_dir}: {exc}", flush=True)

    def log_disk_and_gpu(self, label: str) -> None:
        try:
            res = self.exec(
                "import subprocess\n"
                "df_out = subprocess.check_output(['df', '-h', '/content'], text=True).strip()\n"
                "try:\n"
                "    gpu_out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader'], text=True).strip()\n"
                "except Exception:\n"
                "    gpu_out = 'n/a'\n"
                "print(df_out)\n"
                "print('GPU_MEM:', gpu_out)\n",
                timeout=45,
            )
            out = res.get("stdout", "").strip()
            if out:
                print(f"[SYS {label}]\n  " + out.replace("\n", "\n  "), flush=True)
        except Exception as exc:
            print(f"  [WARN] log_disk_and_gpu({label}): {exc}", flush=True)

    def start_detached(self, log_path: str, shell_cmd: str, *, label: str) -> str:
        """Lança comando remoto via `.sh` base64 + `.rc` atómico + `launch_id` idempotente (0 SyntaxErrors)."""
        launch_id = uuid.uuid4().hex[:12]
        sh_path = f"{log_path}.sh"
        wrap_path = f"{log_path}.wrap.sh"
        rc_tmp = f"{log_path}.rc.tmp"
        rc_file = f"{log_path}.rc"
        wrap_script = (
            "#!/usr/bin/env bash\n"
            f"bash {sh_path!r} > {log_path!r} 2>&1\n"
            "rc=$?\n"
            f"printf '%s\\n' \"$rc\" > {rc_tmp!r} && mv -f {rc_tmp!r} {rc_file!r}\n"
        )
        b64_cmd = base64.b64encode(shell_cmd.encode("utf-8")).decode("ascii")
        b64_wrap = base64.b64encode(wrap_script.encode("utf-8")).decode("ascii")

        launch_code = (
            "import base64, os, pathlib, subprocess\n"
            f"log_path = {log_path!r}\n"
            f"launch_id = {launch_id!r}\n"
            f"b64_cmd = {b64_cmd!r}\n"
            f"b64_wrap = {b64_wrap!r}\n"
            "id_file = pathlib.Path(log_path + '.launch_id')\n"
            "pid_file = pathlib.Path(log_path + '.pid')\n"
            "rc_file = pathlib.Path(log_path + '.rc')\n"
            "rc_tmp = pathlib.Path(log_path + '.rc.tmp')\n"
            "if id_file.exists() and id_file.read_text(encoding='utf-8').strip() == launch_id and pid_file.exists():\n"
            "    print('PID=' + pid_file.read_text(encoding='utf-8').strip() + ' REUSED')\n"
            "else:\n"
            "    os.chdir('/content/projeto_camoes' if os.path.exists('/content/projeto_camoes') else '/content')\n"
            "    for f in (pid_file, rc_file, rc_tmp):\n"
            "        if f.exists(): f.unlink()\n"
            "    pathlib.Path(log_path + '.sh').write_bytes(base64.b64decode(b64_cmd))\n"
            "    pathlib.Path(log_path + '.wrap.sh').write_bytes(base64.b64decode(b64_wrap))\n"
            "    p = subprocess.Popen(['bash', log_path + '.wrap.sh'], start_new_session=True)\n"
            "    pid_file.write_text(str(p.pid), encoding='utf-8')\n"
            "    id_file.write_text(launch_id, encoding='utf-8')\n"
            "    print('PID=' + str(p.pid))\n"
        )
        r0 = self.exec(launch_code, timeout=60)
        print(f"[{label}] {r0.get('stdout', '').strip()}", flush=True)
        return launch_id

    def wait_detached(
        self,
        log_path: str,
        *,
        label: str,
        timeout_s: int,
        poll_s: int = 30,
    ) -> int:
        eff_timeout = self._effective_timeout(timeout_s, label)
        t0 = time.perf_counter()
        while True:
            time.sleep(poll_s)
            elapsed = time.perf_counter() - t0
            check_code = (
                "import pathlib\n"
                f"log_path = {log_path!r}\n"
                "rc_p = pathlib.Path(log_path + '.rc')\n"
                "log_p = pathlib.Path(log_path)\n"
                "tail = '\\n'.join(log_p.read_text(errors='replace').splitlines()[-6:]) if log_p.exists() else ''\n"
                "done = rc_p.exists()\n"
                "rc = int(rc_p.read_text(encoding='utf-8').strip()) if done else None\n"
                "print(f'DONE={done} RC={rc}')\n"
                "print('---TAIL---')\n"
                "print(tail)\n"
            )
            r = self.exec(check_code, timeout=60)
            out = r.get("stdout", "")
            first = out.splitlines()[0] if out.splitlines() else ""
            tail = out.split("---TAIL---\n", 1)[1] if "---TAIL---\n" in out else ""
            print(f"[{label} {elapsed / 60.0:.1f}m] {first}", flush=True)
            if tail.strip():
                print("  " + tail.strip().replace("\n", "\n  "), flush=True)

            if first.startswith("DONE=True"):
                return int(first.split("RC=")[1])

            rem_s = float(self.remaining_budget_s_fn()) if self.remaining_budget_s_fn is not None else float(timeout_s)
            if elapsed > eff_timeout or rem_s <= 5.0:
                kill_code = (
                    "import os, pathlib, signal\n"
                    f"p = pathlib.Path({log_path!r} + '.pid')\n"
                    "if p.exists():\n"
                    "    try:\n"
                    "        os.killpg(int(p.read_text(encoding='utf-8').strip()), signal.SIGKILL)\n"
                    "    except Exception:\n"
                    "        pass\n"
                )
                self.exec(kill_code, timeout=45)
                if rem_s <= 5.0:
                    raise BudgetExhaustedError(f"Etapa {label} terminada: teto rígido de CU atingido.")
                raise TimeoutError(f"Etapa {label} excedeu limite de tempo ({eff_timeout}s) e foi terminada.")

    def run_detached(
        self,
        log_path: str,
        shell_cmd: str,
        *,
        label: str,
        timeout_s: int,
        poll_s: int = 30,
    ) -> int:
        self._effective_timeout(timeout_s, label)
        self.start_detached(log_path, shell_cmd, label=label)
        return self.wait_detached(log_path, label=label, timeout_s=timeout_s, poll_s=poll_s)

    def stop_vllm(self) -> None:
        """Termina `vllm serve` e `VLLM::EngineCore` e confirma `< 2 GB` de VRAM usada antes de seguir."""
        stop_code = (
            "import subprocess, time\n"
            "for pat in ('vllm serve', 'VLLM::EngineCore', 'vllm.entrypoints'):\n"
            "    subprocess.run(['pkill', '-9', '-f', pat], check=False)\n"
            "used_mb = None\n"
            "for _ in range(30):\n"
            "    try:\n"
            "        raw = subprocess.check_output(\n"
            "            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True\n"
            "        ).strip().splitlines()[0].strip()\n"
            "        used_mb = int(float(raw))\n"
            "    except Exception:\n"
            "        used_mb = 0\n"
            "    if used_mb < 2048:\n"
            "        break\n"
            "    time.sleep(2)\n"
            "print(f'VRAM_USED_MB={used_mb}')\n"
        )
        res = self.exec(stop_code, timeout=90)
        out = res.get("stdout", "").strip()
        if out:
            print(f"[vLLM-STOP] {out}", flush=True)
            if "VRAM_USED_MB=" in out:
                try:
                    mb = int(out.split("VRAM_USED_MB=")[-1].splitlines()[0].strip())
                    if mb >= 2048:
                        raise RuntimeError(f"VRAM não libertou após parar vLLM ({mb} MiB >= 2048 MiB).")
                except ValueError:
                    pass

    def start_vllm_and_wait(self, model_path: str, log_path: str, *, is_muse: bool = True, timeout_s: int = 480) -> None:
        eff_timeout = self._effective_timeout(timeout_s, f"vLLM({model_path})")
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
        launch_id = uuid.uuid4().hex[:12]
        b64_cmd = base64.b64encode((cmd + f" > {log_path!r} 2>&1\n").encode("utf-8")).decode("ascii")
        launch_code = (
            "import base64, pathlib, subprocess\n"
            f"log_path = {log_path!r}\n"
            f"launch_id = {launch_id!r}\n"
            f"b64_cmd = {b64_cmd!r}\n"
            "id_file = pathlib.Path(log_path + '.launch_id')\n"
            "if id_file.exists() and id_file.read_text(encoding='utf-8').strip() == launch_id:\n"
            "    print('VLLM_REUSED')\n"
            "else:\n"
            "    sh = pathlib.Path(log_path + '.sh')\n"
            "    sh.write_bytes(base64.b64decode(b64_cmd))\n"
            "    subprocess.Popen(['bash', str(sh)], start_new_session=True)\n"
            "    id_file.write_text(launch_id, encoding='utf-8')\n"
            "    print('VLLM_STARTED')\n"
        )
        self.exec(launch_code, timeout=60)
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < eff_timeout:
            if self.remaining_budget_s_fn is not None and float(self.remaining_budget_s_fn()) <= 5.0:
                self.stop_vllm()
                raise BudgetExhaustedError(f"Teto rígido de CU atingido ao arrancar vLLM ({model_path}).")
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
        self.stop_vllm()
        raise TimeoutError(f"vLLM ({model_path}) não ficou pronto em {eff_timeout}s.")

    def delete(self) -> None:
        try:
            mcp_call("delete_runtime", {"name": self.runtime}, project=self.project, timeout=60)
            print(f"[COLAB] Runtime apagado: {self.runtime}", flush=True)
        finally:
            rem = mcp_call("list_runtimes", project=self.project, timeout=60).get("runtimes", [])
            print(f"[COLAB] Runtimes ativos confirmados após apagamento: {len(rem)}", flush=True)


def _check_local_prerequisites() -> list[str]:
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


def _extract_best_sum(ruler_json_path: Path) -> str | None:
    if not ruler_json_path.exists():
        return None
    try:
        r2 = json.loads(ruler_json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if r2.get("aborted_budget_exceeded"):
        return None
    cand_dec = r2.get("candidate_selection_unbiased") or {}
    best_sum = None
    best_gain = 0.0
    for cname, info_c in cand_dec.items():
        if info_c.get("beats_both_ci95"):
            gain = min(float(info_c.get("vs_5a_mean_diff") or 0.0), float(info_c.get("vs_6a_mean_diff") or 0.0))
            if gain > best_gain:
                best_gain = gain
                best_sum = cname
    return best_sum


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/cycle3_stage1")
    ap.add_argument("--max-cu", type=float, default=35.0, help="Teto rígido acumulado de CU da Etapa 1.")
    ap.add_argument("--cu-per-hour", type=float, default=13.5, help="Taxa conservadora A100 80GB (CU/h).")
    ap.add_argument("--quota-project", default=DEFAULT_QUOTA_PROJECT)
    ap.add_argument("--verdict-wait-s", type=int, default=600, help="Espera máxima (s) pelo veredicto cego antes do Passo 5.")
    ap.add_argument("--opcd-best-dir", type=Path, default=ROOT / "outputs/muse_c3_opcd_pilot_best")
    ap.add_argument("--resume", action="store_true", help="Salta passos cujos artefactos já existam no Mac.")
    ap.add_argument("--reset-cu-ledger", action="store_true", help="Reinicia cu_ledger.json a 0.0.")
    ap.add_argument("--dry-run", action="store_true", help="Valida pré-condições locais e imprime plano sem ligar GPU.")
    args = ap.parse_args()

    missing = _check_local_prerequisites()
    if args.dry_run:
        plan = {
            "dry_run": True,
            "max_cu": args.max_cu,
            "cu_per_hour": args.cu_per_hour,
            "out_dir": str(args.out_dir),
            "verdict_wait_s": args.verdict_wait_s,
            "resume": args.resume,
            "missing_local_files": missing,
            "steps": [
                {"step": 1, "name": "setup_download_and_parallel_tar_uploads", "est_cu": 4.5, "timeout_s": 1500},
                {"step": 2, "name": "ruler_276_unbiased_cat_and_200_injected_nonfatal", "est_cu": 4.0, "timeout_s": 1500},
                {"step": 3, "name": "6a_brief_40_plus_eval_plus_408_chat_rollouts", "est_cu": 5.8, "timeout_s": 2100},
                {"step": 4, "name": "base_eval_plus_72_replay_rollouts", "est_cu": 4.5, "timeout_s": 1800},
                {"step": 5, "name": "verdict_gate_then_opcd_480_train_and_3ckpt_ruler", "est_cu": 6.2, "timeout_s": 2100},
                {"step": 6, "name": "eval_opcd_best_ckpt", "est_cu": 6.0, "timeout_s": 2100},
                {"step": 7, "name": "priority_sum_else_amalia_then_5a", "est_cu": 3.2, "timeout_s": 1500},
            ],
            "total_est_cu": 34.2,
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0 if not missing else 1

    if missing:
        raise FileNotFoundError(f"Ficheiros obrigatórios em falta antes de ligar GPU: {missing}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = args.out_dir / "cu_ledger.json"
    ledger = _load_cu_ledger(ledger_path, reset=args.reset_cu_ledger)
    prior_cu = float(ledger.get("cumulative_cu", 0.0))
    session_id = f"s1-{uuid.uuid4().hex[:8]}"

    if prior_cu >= args.max_cu:
        raise BudgetExhaustedError(
            f"Orçamento acumulado já esgotado em {ledger_path} ({prior_cu:.2f}/{args.max_cu:.2f} CU). "
            "Não foi alocada qualquer GPU."
        )

    rt: Stage1ColabClient | None = None
    t_alloc: float | None = None

    def session_cu() -> float:
        if t_alloc is None:
            return 0.0
        return ((time.perf_counter() - t_alloc) / 3600.0) * args.cu_per_hour

    def total_cu() -> float:
        return prior_cu + session_cu()

    def remaining_budget_s() -> float:
        rem_cu = max(0.0, args.max_cu - total_cu())
        return (rem_cu / args.cu_per_hour) * 3600.0

    def persist_ledger(status: str) -> None:
        _save_cu_ledger(
            ledger_path,
            ledger,
            session_id=session_id,
            prior_cu=prior_cu,
            session_cu=session_cu(),
            status=status,
        )

    def require_budget(step_name: str, need_cu: float) -> bool:
        used = total_cu()
        if used + need_cu > args.max_cu:
            print(
                f"[BUDGET STOP] {step_name} precisa ~{need_cu:.1f} CU, mas já vão {used:.2f}/{args.max_cu:.1f} CU — a saltar.",
                flush=True,
            )
            return False
        return True

    report: dict[str, Any] = {
        "session_id": session_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "max_cu": args.max_cu,
        "prior_cu": round(prior_cu, 3),
        "resume": args.resume,
        "steps_completed": [],
        "step2_ruler_status": None,
        "step4b_combine_status": None,
        "step5b_ruler_status": None,
        "brief_len_passed": None,
        "brief_teacher_passed": None,
        "best_sum_spec": None,
        "best_opcd_ckpt": None,
        "error": None,
    }

    try:
        # ===== PASSO 1: Alocar GPU >= 75 GB + Setup em paralelo com uploads (.tar sem gzip) =====
        rt = Stage1ColabClient.allocate_gpu_ge75gb(
            project=args.quota_project,
            out_dir=args.out_dir,
            remaining_budget_s_fn=remaining_budget_s,
        )
        t_alloc = time.perf_counter()
        persist_ledger("running_step1")

        setup_cmd = (
            f"rm -rf /content/projeto_camoes && git clone --depth 1 {REPO_URL} /content/projeto_camoes && "
            f"cd /content/projeto_camoes && "
            f"pip install -q -U 'transformers>=5.15.0' accelerate peft bitsandbytes spylls datasets openai safetensors && "
            f"pip install -q -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly && "
            f"pip install -q -e . && "
            f"HF_XET_HIGH_PERFORMANCE=1 python3 -c \"from huggingface_hub import snapshot_download; snapshot_download({MUSE_ID!r})\""
        )
        rt.start_detached("/content/c3_step1_setup.log", setup_cmd, label="Step1-Setup")

        # Uploads em PARALELO com o pip + download do modelo (para fora do repo clonado!)
        rt.upload_dir(ROOT / "outputs/muse_exp5a_dpo", "/content/_stage1_uploads/outputs/muse_exp5a_dpo")
        rt.upload_dir(ROOT / "outputs/muse_exp6a_dpo", "/content/_stage1_uploads/outputs/muse_exp6a_dpo")
        rt.upload_dir(ROOT / "data/phase5/cycle3_opcd", "/content/_stage1_uploads/data/phase5/cycle3_opcd")
        rt.upload_file(
            ROOT / "data/phase5/cycle3_injected_grammar/injected_grammar_pairs.jsonl",
            "content/_stage1_uploads/data/phase5/cycle3_injected_grammar/injected_grammar_pairs.jsonl",
        )
        if args.resume and (args.out_dir / "opcd_rollouts").is_dir():
            rt.upload_dir(args.out_dir / "opcd_rollouts", "/content/_stage1_uploads/results/cycle3_stage1/opcd_rollouts")
        if args.resume and (args.opcd_best_dir / "adapter_config.json").exists():
            rt.upload_dir(args.opcd_best_dir, "/content/_stage1_uploads/outputs/muse_c3_opcd_pilot_best")

        rc = rt.wait_detached("/content/c3_step1_setup.log", label="Step1-Setup", timeout_s=1500)
        if rc != 0:
            raise RuntimeError(f"Step1-Setup falhou RC={rc}")

        # Mover uploads para dentro do repo clonado (<0.1s)
        rt.exec(
            "import os, shutil\n"
            "src_root = '/content/_stage1_uploads'\n"
            "dst_root = '/content/projeto_camoes'\n"
            "for dirpath, _, filenames in os.walk(src_root):\n"
            "    rel = os.path.relpath(dirpath, src_root)\n"
            "    dst_dir = os.path.join(dst_root, rel)\n"
            "    os.makedirs(dst_dir, exist_ok=True)\n"
            "    for fn in filenames:\n"
            "        shutil.move(os.path.join(dirpath, fn), os.path.join(dst_dir, fn))\n"
            "shutil.rmtree(src_root, ignore_errors=True)\n",
            timeout=90,
        )
        rt.log_disk_and_gpu("after_step1")
        report["steps_completed"].append("step1_setup")
        persist_ledger("after_step1")

        # ===== PASSO 2: Régua imparcial (NÃO-FATAL em caso de falha ou exit 2) =====
        r2_local = args.out_dir / "ruler_step2.json"
        if args.resume and r2_local.exists() and not json.loads(r2_local.read_text(encoding="utf-8")).get("aborted_budget_exceeded"):
            report["best_sum_spec"] = _extract_best_sum(r2_local)
            report["step2_ruler_status"] = "resumed"
            report["steps_completed"].append("step2_ruler")
            print(f"[RESUME] Step2-Ruler já existe no Mac (best_sum={report['best_sum_spec']}).", flush=True)
        elif require_budget("Step2-Ruler", 4.5):
            try:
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
                    raise RuntimeError(f"Step2-Smoke2 RC={rc_sm}")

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
                try:
                    rt.download_file("content/projeto_camoes/results/cycle3_stage1/ruler_step2.json", r2_local)
                except Exception as dl_exc:
                    print(f"  [WARN] Não foi possível descarregar ruler_step2.json: {dl_exc}", flush=True)
                if rc_r != 0:
                    report["step2_ruler_status"] = f"nonfatal_rc_{rc_r}"
                    report["best_sum_spec"] = None
                    print(f"[WARN] Step2-Ruler terminou com RC={rc_r} (não-fatal) — a seguir para o Passo 3 sem soma.", flush=True)
                else:
                    report["best_sum_spec"] = _extract_best_sum(r2_local)
                    report["step2_ruler_status"] = "ok"
                    report["steps_completed"].append("step2_ruler")
            except BudgetExhaustedError:
                raise
            except Exception as exc:
                report["step2_ruler_status"] = f"nonfatal_error:{type(exc).__name__}"
                report["best_sum_spec"] = None
                print(f"[WARN] Step2-Ruler falhou ({exc}) — não-fatal, a seguir para o Passo 3 sem soma.", flush=True)
            rt.log_disk_and_gpu("after_step2")
            persist_ledger("after_step2")

        # ===== PASSO 3: 6A em vLLM -> Prof. Breve (40) + 6A @2048/MCQ estrat. + 408 rollouts chat_6a =====
        bt_sum_path = args.out_dir / "brief_teacher_40/brief_teacher_summary.json"
        e6_done = (args.out_dir / "eval_6a_2048/scoreboard.json").exists()
        chat_rollouts_done = (args.out_dir / "opcd_rollouts/chat_6a_rollouts.jsonl").exists()
        need_step3 = not (args.resume and bt_sum_path.exists() and e6_done and chat_rollouts_done)

        if not need_step3:
            bt_sum = json.loads(bt_sum_path.read_text(encoding="utf-8"))
            report["brief_len_passed"] = bool(bt_sum.get("length_criterion_ge_25pct_passed"))
            report["steps_completed"].append("step3_6a")
            print(f"[RESUME] Step3-6A já completo no Mac (len_ok={report['brief_len_passed']}).", flush=True)
        elif require_budget("Step3-6A", 5.8):
            try:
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

                # Ensaio 2 itens antes das corridas completas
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

                # 3a. 40 pares brief vs standard -> sync imediato + sinal BRIEF_TEACHER_READY.json para juiz paralelo no Mac!
                if not (args.resume and bt_sum_path.exists()):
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
                        json.dumps({"ready": True, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                bt_sum = json.loads(bt_sum_path.read_text(encoding="utf-8"))
                len_ok = bool(bt_sum.get("length_criterion_ge_25pct_passed"))
                report["brief_len_passed"] = len_ok
                print(f"[BRIEF TEACHER LEN] reduction>=25%: {len_ok} ({bt_sum.get('median_word_reduction_pct')}%)", flush=True)

                # 3b. Avaliar 6A @2048 + MCQ estratificados (enquanto o juiz cego Neon High corre no Mac!)
                if not (args.resume and e6_done):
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
                    rt.download_dir("/content/projeto_camoes/results/cycle3_stage1/eval_6a_2048", args.out_dir / "eval_6a_2048")

                # 3d (Ponto #5): se comprimento >= 25% passou, gerar LOGO os 408 rollouts chat na 6A quente!
                # O veredicto cego só é exigido antes do Passo 5 (treino OPCD).
                if len_ok and not (args.resume and chat_rollouts_done) and require_budget("Step3d-ChatRollouts", 2.5):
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
                    rt.download_dir("/content/projeto_camoes/results/cycle3_stage1/opcd_rollouts", args.out_dir / "opcd_rollouts")
                report["steps_completed"].append("step3_6a")
            finally:
                rt.stop_vllm()
                rt.rm_remote_dir("/content/merged_6a")
                rt.log_disk_and_gpu("after_step3")
                persist_ledger("after_step3")

        # ===== PASSO 4: Muse Base @2048 + MCQ estrat. + 72 rollouts replay_base (se len_ok) =====
        eb_done = (args.out_dir / "eval_base_2048/scoreboard.json").exists()
        train480_done = (args.out_dir / "opcd_rollouts/opcd_train_480.jsonl").exists()
        need_step4 = not (args.resume and eb_done and (not report["brief_len_passed"] or train480_done))

        if not need_step4:
            report["steps_completed"].append("step4_base")
            print("[RESUME] Step4-Base já completo no Mac.", flush=True)
        elif require_budget("Step4-Base", 4.5):
            try:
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

                if not (args.resume and eb_done):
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
                    rt.download_dir("/content/projeto_camoes/results/cycle3_stage1/eval_base_2048", args.out_dir / "eval_base_2048")

                if report["brief_len_passed"] and not (args.resume and train480_done) and require_budget("Step4b-ReplayBase", 1.8):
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
                    try:
                        rt.download_dir("/content/projeto_camoes/results/cycle3_stage1/opcd_rollouts", args.out_dir / "opcd_rollouts")
                    except Exception as dl_exc:
                        print(f"  [WARN] Não foi possível descarregar opcd_rollouts: {dl_exc}", flush=True)
                    if rc_rb != 0:
                        report["step4b_combine_status"] = f"nonfatal_rc_{rc_rb}"
                        print(
                            f"[WARN] Step4b-ReplayBase/combine falhou RC={rc_rb} (não-fatal) — "
                            "rollouts preservados no Mac; a saltar Passos 5 e 6 e seguir para o Passo 7.",
                            flush=True,
                        )
                    else:
                        report["step4b_combine_status"] = "ok"
                report["steps_completed"].append("step4_base")
            finally:
                rt.stop_vllm()
                rt.log_disk_and_gpu("after_step4")
                persist_ledger("after_step4")

        # ===== PORTÃO DO VEREDICTO CEGO (Ponto #5: só exigido antes do Passo 5, até 10 min) =====
        verdict_file = args.out_dir / "BRIEF_TEACHER_VERDICT.json"
        opcd_train_ready = (report["step4b_combine_status"] == "ok") or (
            args.resume and (args.out_dir / "opcd_rollouts/opcd_train_480.jsonl").exists()
        )
        if report["brief_len_passed"] and opcd_train_ready:
            t_wait = time.perf_counter()
            max_wait = min(float(args.verdict_wait_s), max(0.0, remaining_budget_s() - 30.0))
            while not verdict_file.exists() and (time.perf_counter() - t_wait) < max_wait:
                time.sleep(10)
            blind_ok = bool(json.loads(verdict_file.read_text(encoding="utf-8")).get("passed")) if verdict_file.exists() else False
            report["brief_teacher_passed"] = bool(report["brief_len_passed"] and blind_ok)
        else:
            report["brief_teacher_passed"] = False
        print(
            f"[BRIEF TEACHER GATE] len_ok={report['brief_len_passed']} | opcd_train_ready={opcd_train_ready} | "
            f"verdict_exists={verdict_file.exists()} -> PASSED={report['brief_teacher_passed']}",
            flush=True,
        )

        # ===== PASSO 5: Piloto OPCD (~480 ex., --max-seq-len 4096, --save-every 20) + Régua em 3 pontos =====
        opcd_best_local = args.opcd_best_dir
        step5_resumed = args.resume and (args.out_dir / "opcd_train_summary.json").exists() and (opcd_best_local / "adapter_config.json").exists()
        best_remote_ckpt = "outputs/muse_c3_opcd_pilot_best" if step5_resumed else "outputs/muse_c3_opcd_pilot"

        if step5_resumed:
            report["best_opcd_ckpt"] = "resumed"
            report["steps_completed"].append("step5_opcd")
            print("[RESUME] Step5-OPCD já completo no Mac.", flush=True)
        elif report["brief_teacher_passed"] and opcd_train_ready and require_budget("Step5-OPCD", 6.2):
            rc_tr = rt.run_detached(
                "/content/c3_step5_opcd.log",
                "python3 scripts/train_muse_opcd.py "
                "--dataset results/cycle3_stage1/opcd_rollouts/opcd_train_480.jsonl "
                "--output-dir outputs/muse_c3_opcd_pilot "
                "--teacher-adapter outputs/muse_exp6a_dpo "
                "--student-init-adapter outputs/muse_exp6a_dpo "
                "--max-seq-len 4096 --max-drop-pct 10.0 --epochs 1.0 --grad-accum 8 --lr 1.0e-5 --save-every 20",
                label="Step5a-TrainOPCD",
                timeout_s=1500,
            )
            if rc_tr != 0:
                raise RuntimeError(f"Step5a-TrainOPCD falhou RC={rc_tr}")

            best_k = "final"
            best_remote_ckpt = "outputs/muse_c3_opcd_pilot"
            try:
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
                try:
                    rt.download_file(
                        "content/projeto_camoes/results/cycle3_stage1/ruler_opcd_ckpts.json",
                        args.out_dir / "ruler_opcd_ckpts.json",
                    )
                except Exception as dl_exc:
                    print(f"  [WARN] Não foi possível descarregar ruler_opcd_ckpts.json: {dl_exc}", flush=True)
                if rc_rc != 0:
                    report["step5b_ruler_status"] = f"fallback_final_rc_{rc_rc}"
                    print(f"[WARN] Step5b-Ruler3Ckpts RC={rc_rc} (não-fatal) — a usar checkpoint `final`.", flush=True)
                else:
                    rc_data = json.loads((args.out_dir / "ruler_opcd_ckpts.json").read_text(encoding="utf-8"))
                    if rc_data.get("specs_summary"):
                        best_k = max(
                            rc_data["specs_summary"].items(),
                            key=lambda kv: float(kv[1]["overall"]["mean_margin_nats"]),
                        )[0]
                        best_remote_ckpt = ckpt_map[best_k]
                        report["step5b_ruler_status"] = "ok"
                    else:
                        report["step5b_ruler_status"] = "fallback_final_empty"
            except BudgetExhaustedError:
                raise
            except Exception as exc:
                report["step5b_ruler_status"] = f"fallback_final:{type(exc).__name__}"
                print(f"[WARN] Step5b-Ruler3Ckpts falhou ({exc}) — fallback seguro para `final`.", flush=True)

            report["best_opcd_ckpt"] = best_k
            # Excluir `checkpoint-step-*` (~2,4 GB) quando descarregamos `final`!
            try:
                rt.download_dir(
                    f"/content/projeto_camoes/{best_remote_ckpt}",
                    opcd_best_local,
                    exclude_globs=["checkpoint-step-*"],
                )
            except TypeError:
                rt.download_dir(f"/content/projeto_camoes/{best_remote_ckpt}", opcd_best_local)
            rt.download_file(
                "content/projeto_camoes/outputs/muse_c3_opcd_pilot/train_summary.json",
                args.out_dir / "opcd_train_summary.json",
            )
            rt.log_disk_and_gpu("after_step5")
            report["steps_completed"].append("step5_opcd")
            persist_ledger("after_step5")

        # ===== PASSO 6: Avaliação do Destilado vencedor =====
        eo_done = (args.out_dir / "eval_opcd_best/scoreboard.json").exists()
        if args.resume and eo_done:
            report["steps_completed"].append("step6_eval_opcd")
            print("[RESUME] Step6-EvalOPCD já completo no Mac.", flush=True)
        elif (report["brief_teacher_passed"] or step5_resumed) and ("step5_opcd" in report["steps_completed"]) and require_budget("Step6-EvalOPCD", 6.0):
            try:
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
                if rc_eo != 0:
                    raise RuntimeError(f"Step6-EvalOPCD falhou RC={rc_eo}")
                rt.download_dir("/content/projeto_camoes/results/cycle3_stage1/eval_opcd_best", args.out_dir / "eval_opcd_best")
                report["steps_completed"].append("step6_eval_opcd")
            finally:
                rt.stop_vllm()
                rt.rm_remote_dir("/content/merged_opcd")
                rt.log_disk_and_gpu("after_step6")
                persist_ledger("after_step6")

        # ===== PASSO 7 (Prioridade #13): Soma se passou na régua; senão AMALIA primeiro, 5A só se sobrar =====
        sum_done = (args.out_dir / "eval_sum_best/scoreboard.json").exists()
        if report["best_sum_spec"] and not (args.resume and sum_done) and require_budget("Step7-SumPriority", 5.5):
            w_args = "1.0 1.0" if report["best_sum_spec"] == "sum_1_1" else "0.7 0.7"
            try:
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
                if rc_es == 0:
                    rt.download_dir("/content/projeto_camoes/results/cycle3_stage1/eval_sum_best", args.out_dir / "eval_sum_best")
                    report["steps_completed"].append("step7_sum")
            finally:
                rt.stop_vllm()
                rt.rm_remote_dir("/content/merged_sum")
                rt.log_disk_and_gpu("after_step7_sum")
                persist_ledger("after_step7_sum")

        am_done = (args.out_dir / "eval_amalia_strat_mcq/scoreboard.json").exists()
        if not (args.resume and am_done) and require_budget("Step7-AMALIA-StratMCQ", 1.3):
            try:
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
                if rc_am == 0:
                    rt.download_dir("/content/projeto_camoes/results/cycle3_stage1/eval_amalia_strat_mcq", args.out_dir / "eval_amalia_strat_mcq")
                    report["steps_completed"].append("step7_amalia_strat_mcq")
            finally:
                rt.stop_vllm()
                rt.log_disk_and_gpu("after_step7_amalia")
                persist_ledger("after_step7_amalia")

        e5_done = (args.out_dir / "eval_5a_strat_mcq/scoreboard.json").exists()
        if not (args.resume and e5_done) and require_budget("Step7-5A-StratMCQ", 2.0):
            try:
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
                    if rc_e5 == 0:
                        rt.download_dir("/content/projeto_camoes/results/cycle3_stage1/eval_5a_strat_mcq", args.out_dir / "eval_5a_strat_mcq")
                        report["steps_completed"].append("step7_5a_strat_mcq")
            finally:
                rt.stop_vllm()
                rt.rm_remote_dir("/content/merged_5a")
                rt.log_disk_and_gpu("after_step7_5a")
                persist_ledger("after_step7_5a")

    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if rt is not None:
            try:
                rt.stop_vllm()
            except Exception:
                pass
            rt.delete()
        report["session_cu_used"] = round(session_cu(), 3)
        report["cumulative_cu_used"] = round(total_cu(), 3)
        report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        persist_ledger("error" if report["error"] else "completed")
        (args.out_dir / "STAGE1_DONE.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[STAGE1 FINISHED] {json.dumps(report, ensure_ascii=False)}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
