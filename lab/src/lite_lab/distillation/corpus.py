"""Reproducible open bilingual distillation corpus builder and Teacher embedding cache."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from lite_lab.config import Tier2Config, load_hf_token, load_tier2_config
from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend


def collect_benchmark_texts(repo_root: Path) -> set[str]:
    """Collect normalized benchmark texts to enforce strict zero-leakage during distillation."""
    bench_dir = repo_root / "data" / "benchmarks"
    forbidden: set[str] = set()
    for jf in bench_dir.glob("*.jsonl"):
        for line in jf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("text", "query", "text_a", "text_b"):
                if key in row:
                    forbidden.add(str(row[key]).strip().lower())
    return forbidden


def _build_domain_technical_augmentations() -> list[dict[str, str]]:
    """Deterministic, self-authored bilingual IoT/CLI/systems/RAG corpus (strictly disjoint)."""
    rows: list[tuple[str, str, str]] = []

    # 1. Combinatorial Smart Home / IoT bilingual utterances (disjoint rooms/devices/actions)
    rooms_pt = [
        "corredor",
        "varanda",
        "banheiro social",
        "área de serviço",
        "sala de jantar",
        "quarto de hóspedes",
        "sótão",
        "porão",
        "escritório lateral",
        "copa",
    ]
    rooms_en = [
        "hallway",
        "balcony",
        "guest bathroom",
        "laundry utility room",
        "dining room",
        "guest bedroom",
        "attic",
        "basement",
        "side study",
        "pantry",
    ]
    iot_templates_pt = [
        ("query", "acender a iluminação do {room} agora"),
        ("query", "apagar todas as lâmpadas do {room}"),
        ("query", "reduzir o brilho da luz no {room} para 25 por cento"),
        ("query", "qual a temperatura e a umidade medidas no {room}"),
        ("query", "ligar o exaustor e a ventilação no {room}"),
        ("query", "desligar o aquecedor elétrico do {room}"),
        ("query", "verificar se o sensor de presença detectou movimento no {room}"),
        ("query", "checar o consumo elétrico instantâneo das tomadas do {room}"),
        ("document", "Control smart lighting brightness and power state in the {room_en}"),
        ("document", "Read temperature, humidity, and air quality telemetry from {room_en}"),
        ("document", "Manage HVAC ventilation and portable heating outlets inside {room_en}"),
        ("document", "Inspect motion presence events and power wattage sensors in {room_en}"),
    ]
    iot_templates_en = [
        ("query", "switch on the overhead LED strip in the {room_en}"),
        ("query", "turn off every light fixture in the {room_en}"),
        ("query", "dim the {room_en} ceiling lamp to thirty percent warm glow"),
        ("query", "check current temperature and relative humidity inside the {room_en}"),
        ("query", "activate air circulation fan in the {room_en}"),
        ("query", "shut down the space heater outlet in the {room_en}"),
        ("query", "check recent occupancy sensor activity for the {room_en}"),
        ("query", "measure real-time smart plug power draw in the {room_en}"),
    ]
    for r_pt, r_en in zip(rooms_pt, rooms_en, strict=True):
        for prompt_name, tmpl in iot_templates_pt:
            rows.append(
                (
                    prompt_name,
                    "pt-BR" if "{room}" in tmpl else "en",
                    tmpl.format(room=r_pt, room_en=r_en),
                )
            )
        for prompt_name, tmpl in iot_templates_en:
            rows.append((prompt_name, "en", tmpl.format(room_en=r_en)))

    # 2. Linux CLI / DevOps / Systems bilingual commands & descriptions
    cli_pairs: list[tuple[str, str, str]] = [
        (
            "ip -br link show",
            "listar interfaces de rede físicas e status link up/down",
            "list network link interfaces and operational state",
        ),
        (
            "ss -s",
            "exibir estatísticas resumidas de sockets TCP e UDP abertos",
            "display summary statistics of open TCP and UDP sockets",
        ),
        (
            "vmstat 2 10",
            "monitorar memória virtual, paginação, swap e espera de I/O a cada 2 segundos",
            "monitor virtual memory paging, swap, and CPU I/O wait every 2s",
        ),
        (
            "iostat -xz 1 5",
            "analisar latência de leitura e fila de disco NVMe com iostat",
            "inspect disk utilization, queue depth, and NVMe I/O latency",
        ),
        (
            "lsblk -f",
            "listar dispositivos de bloco, UUIDs e sistemas de arquivos montados",
            "show block devices with filesystem types and mountpoints",
        ),
        (
            "mount | grep -E 'ext4|btrfs|xfs'",
            "verificar partições ext4, btrfs e xfs montadas e suas opções",
            "inspect mounted ext4, btrfs, or xfs partitions and flags",
        ),
        (
            "chmod -R u+rwX,go-w ./scripts",
            "garantir leitura/escrita ao dono e remover escrita de grupo e outros",
            "set owner read-write permissions and remove group/world write",
        ),
        (
            "getfacl /srv/shared",
            "inspecionar listas de controle de acesso ACL de um diretório",
            "display POSIX ACL permissions on a shared directory",
        ),
        (
            "journalctl --since today -p warning..emerg",
            "filtrar avisos e erros críticos do systemd gerados hoje",
            "view systemd journal warnings and critical errors from today",
        ),
        (
            "systemd-analyze critical-chain",
            "rastrear cadeia crítica de serviços que atrasam o boot do Linux",
            "trace critical systemd unit chain slowing down Linux boot",
        ),
        (
            "systemctl list-unit-files --state=enabled",
            "listar todos os serviços habilitados para iniciar no boot",
            "show all enabled systemd unit files at startup",
        ),
        (
            "tar -tzf release.tar.gz | head -n 40",
            "inspecionar conteúdo de um pacote tar.gz sem extrair no disco",
            "preview files inside a gzipped tar archive without extracting",
        ),
        (
            "gzip -dc app.log.gz | grep -c 'TIMEOUT'",
            "contar ocorrências de TIMEOUT dentro de log compactado com gzip",
            "count timeout errors directly inside a compressed log archive",
        ),
        (
            "split -b 50M dump.sql chunk_",
            "dividir um dump SQL grande em pedaços de 50 megabytes",
            "split a large SQL dump file into 50MB chunks",
        ),
        (
            "diff -u old.yaml new.yaml",
            "comparar diferenças linha a linha entre dois arquivos YAML",
            "show unified line-by-line diff between two YAML configs",
        ),
        (
            "git status --short --branch",
            "mostrar resumo compacto da branch atual e arquivos modificados no git",
            "display concise git branch tracking and modified files",
        ),
        (
            "git reflog -n 20",
            "consultar histórico local de movimentações de HEAD para recuperar commits",
            "inspect local git reflog to recover lost commit hashes",
        ),
        (
            "git cherry-pick -x abc1234",
            "aplicar um commit específico de outra branch preservando referência",
            "apply a single commit onto current branch recording source hash",
        ),
        (
            "git worktree add ../hotfix main",
            "criar diretório de trabalho paralelo sem duplicar o repositório git",
            "create a linked git worktree for parallel branch work",
        ),
        (
            "docker compose logs -f --tail=50 api",
            "acompanhar as últimas 50 linhas de log do container api no compose",
            "follow recent logs for the api service in docker compose",
        ),
        (
            "docker inspect --format '{{.HostConfig.Memory}}' web",
            "verificar limite rígido de memória cgroups configurado em container",
            "inspect configured cgroups memory limit of a Docker container",
        ),
        (
            "cargo check --workspace --all-targets",
            "validar compilação de todos os crates e testes Rust sem gerar binário",
            "typecheck entire Rust workspace and test targets quickly",
        ),
        (
            "cargo tree --duplicates",
            "detectar versões duplicadas de dependências no grafo do Cargo",
            "find duplicate crate versions in Rust dependency tree",
        ),
        (
            "uv pip list --format=json",
            "listar pacotes Python instalados no ambiente uv em formato JSON",
            "export installed Python packages in uv virtualenv as JSON",
        ),
        (
            "pytest -k 'parity' -x --tb=short",
            "rodar apenas testes contendo parity parando na primeira falha",
            "run filtered pytest cases stopping immediately on first failure",
        ),
        (
            "ruff check --fix src/ && ruff format src/",
            "corrigir avisos de lint e formatar código Python com ruff",
            "autofix lint warnings and format Python files via ruff",
        ),
        (
            "mypy --strict src/",
            "executar verificação estrita de tipagem estática em Python",
            "run strict static type checking across Python source modules",
        ),
        (
            "sqlite3 metrics.db '.schema'",
            "exibir definição de tabelas e índices de um banco SQLite",
            "print table and index DDL schema of a SQLite database",
        ),
        (
            "pg_dump --format=custom --compress=6 mydb > mydb.dump",
            "gerar backup comprimido de banco PostgreSQL com pg_dump",
            "create a compressed custom-format PostgreSQL database dump",
        ),
        (
            "openssl rand -hex 32",
            "gerar chave criptográfica aleatória segura de 256 bits em hexadecimal",
            "generate a cryptographically secure 32-byte hex secret",
        ),
        (
            "ssh-keygen -t ed25519 -C 'edge@local'",
            "criar novo par de chaves SSH ed25519 moderno",
            "generate a new ed25519 SSH keypair for remote login",
        ),
        (
            "nc -zv 127.0.0.1 6379",
            "testar conectividade TCP rápida na porta local do Redis",
            "probe TCP port connectivity to localhost Redis instance",
        ),
        (
            "mtr -rwzbc 20 1.1.1.1",
            "diagnosticar perda de pacotes e latência por salto de rede com mtr",
            "trace packet loss and per-hop network latency report",
        ),
        (
            "nmcli device wifi list",
            "escanear redes Wi-Fi próximas e potência de sinal pelo terminal",
            "list nearby wireless SSIDs and signal strength via nmcli",
        ),
        (
            "chronyc tracking",
            "verificar sincronização e desvio do relógio NTP no Linux",
            "check NTP clock synchronization offset with chronyc",
        ),
        (
            "uname -r && lscpu | grep 'Flags'",
            "ver versão do kernel Linux e instruções SIMD suportadas pela CPU",
            "check Linux kernel version and supported CPU SIMD flags",
        ),
        (
            "objdump -h target/release/lite-embed",
            "inspecionar seções ELF e tamanho de código de um binário compilado",
            "inspect ELF section sizes of a compiled release binary",
        ),
        (
            "ldd ./lite-embed",
            "listar bibliotecas dinâmicas compartilhadas exigidas por um executável",
            "show shared library dependencies of an ELF binary",
        ),
        (
            "timeout 30s ./run_test.sh",
            "executar script de teste com limite máximo de 30 segundos",
            "run a shell command with a hard 30-second execution timeout",
        ),
        (
            "nohup ./worker > worker.log 2>&1 &",
            "iniciar processo em segundo plano desacoplado do terminal",
            "launch detached background process redirecting stdout and stderr",
        ),
    ]
    for cmd, desc_pt, desc_en in cli_pairs:
        rows.append(("document", "en", cmd))
        rows.append(("query", "pt-BR", desc_pt))
        rows.append(("query", "en", desc_en))
        rows.append(("STS", "pt-BR", f"Comando Linux para {desc_pt}: {cmd}"))

    # 3. Embedded ML / RAG / Local Assistant technical prose (disjoint from personal_rag_corpus)
    tech_notes: list[tuple[str, str, str]] = [
        (
            "document",
            "pt-BR",
            "A fatoração SVD da matriz de embeddings de entrada projeta o vocabulário podado "
            "para uma dimensão intermediária reduzida antes de expandir para o hidden_size do "
            "Transformer, economizando megabytes de RAM com mínima perda de representação.",
        ),
        (
            "document",
            "en",
            "Truncated SVD factorization splits a large token embedding table into a compact "
            "lookup matrix followed by a lightweight linear up-projection, freeing parameter "
            "budget for deeper Transformer attention layers.",
        ),
        (
            "document",
            "pt-BR",
            "Na destilação de embeddings com perda relacional em lote, alinhamos não apenas o "
            "ângulo absoluto de cada vetor estudante ao professor, mas toda a matriz de "
            "similaridade par-a-par entre os textos do mini-batch.",
        ),
        (
            "document",
            "en",
            "In-batch relational similarity distillation trains a compact student encoder to "
            "replicate the pairwise cosine similarity matrix produced by a frozen teacher, "
            "preserving semantic neighborhood rankings.",
        ),
        (
            "document",
            "pt-BR",
            "Reduzir um arquivo tokenizer.json BPE de 33 MB para cerca de 1.5 MB removendo "
            "merges raros corta o tempo de carga fria em ferramentas CLI Rust em mais de dez "
            "vezes mantendo byte-fallback sem tokens desconhecidos.",
        ),
        (
            "document",
            "en",
            "Pruning rare BPE merges while enforcing merge-closure and keeping all 256 "
            "byte-fallback tokens shrinks tokenizer.json over twentyfold and slashes CLI "
            "cold-start latency in native Rust binaries.",
        ),
        (
            "document",
            "pt-BR",
            "Em gateways Raspberry Pi Zero 2W com 512 MB de RAM total, manter o motor de "
            "embeddings abaixo de 50 MB residentes garante estabilidade 24/7 junto com o broker "
            "MQTT e automações locais.",
        ),
        (
            "document",
            "en",
            "On constrained ARM Linux gateways such as Raspberry Pi Zero 2W, keeping resident "
            "memory under 50 MB leaves ample headroom for MQTT brokers, Home Assistant, and OS "
            "page cache.",
        ),
        (
            "document",
            "pt-BR",
            "O formato external data no ONNX separa o grafo protobuf leve do blob contíguo de "
            "pesos, permitindo que o sistema operacional faça mmap sob demanda sem duplicar "
            "centenas de megabytes no heap.",
        ),
        (
            "document",
            "en",
            "Splitting ONNX models into a lightweight graph file plus an external weight blob "
            "lets the Linux kernel memory-map weights directly without double-allocating buffers "
            "during protobuf parsing.",
        ),
        (
            "document",
            "pt-BR",
            "Ao avaliar roteamento de intenções em dispositivos domésticos, a margem entre o "
            "primeiro e o segundo candidato protege contra ações acidentais quando o comando "
            "falado é ambíguo ou coloquial.",
        ),
        (
            "document",
            "en",
            "Tracking the Top-1 versus Top-2 similarity margin in local intent routers prevents "
            "false-positive triggers when spoken smart home requests are noisy or ambiguous.",
        ),
        (
            "document",
            "pt-BR",
            "A busca vetorial híbrida usa um índice compacto de 1 bit em memória RAM para "
            "filtrar rapidamente os candidatos promissores via XOR e POPCNT e depois aplica "
            "re-ranking preciso em INT8.",
        ),
        (
            "document",
            "en",
            "Two-stage hybrid vector search scans bitpacked 1-bit signatures in RAM via hardware "
            "POPCNT to retrieve top candidates, then rescores only that short list with INT8 dot "
            "products.",
        ),
        (
            "document",
            "pt-BR",
            "Sistemas de RAG pessoal offline indexam anotações em Markdown, históricos de "
            "comandos e manuais técnicos localmente sem jamais transmitir dados sensíveis para "
            "servidores externos.",
        ),
        (
            "document",
            "en",
            "Private offline personal RAG pipelines index local Markdown notes, terminal "
            "histories, and technical docs directly on CPU without sending sensitive content to "
            "third-party APIs.",
        ),
        (
            "document",
            "pt-BR",
            "A cross-compilação de binários Rust para aarch64 dentro de containers Docker "
            "reproduzíveis elimina a necessidade de instalar toolchains pesadas no sistema "
            "operacional de desenvolvimento.",
        ),
        (
            "document",
            "en",
            "Cross-compiling Rust binaries for ARM64 Linux inside reproducible Docker containers "
            "produces stripped aarch64 executables without polluting the host workstation.",
        ),
        (
            "document",
            "pt-BR",
            "Durante o treinamento com MRL multi-dimensão, aplicamos a função de perda "
            "simultaneamente nas primeiras 64 e 128 dimensões re-normalizadas em L2 para "
            "garantir degradação suave ao truncar vetores.",
        ),
        (
            "document",
            "en",
            "Multi-resolution Matryoshka training applies cosine and relational losses "
            "simultaneously to truncated 64-dimensional and 128-dimensional L2-normalized "
            "prefixes.",
        ),
    ]
    rows.extend(tech_notes)

    return [
        {"prompt_name": p, "lang": lang, "source": "curated_domain", "text": txt}
        for p, lang, txt in rows
    ]


def build_distillation_corpus(cfg: Tier2Config) -> dict[str, Any]:
    """Download open Tatoeba PT-EN parallel slice + curated domain corpus with zero leakage."""
    dc = cfg.distillation_corpus
    out_dir = cfg.repo_root / dc.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    forbidden = collect_benchmark_texts(cfg.repo_root)
    rng = random.Random(cfg.training.seed)

    # 1. Open permissive Tatoeba PT-EN parallel corpus (CC-BY 2.0 FR / open license on HF)
    hf_token = load_hf_token(cfg.repo_root)
    print(
        f"[lite-lab/corpus] Fetching {dc.tatoeba_repo}/{dc.tatoeba_filename}...",
        file=sys.stderr,
        flush=True,
    )
    local_file = Path(
        hf_hub_download(
            repo_id=dc.tatoeba_repo,
            filename=dc.tatoeba_filename,
            repo_type="dataset",
            token=hf_token,
        )
    )

    tatoeba_pairs: list[tuple[str, str]] = []
    if local_file.suffix == ".parquet":
        table = pq.read_table(local_file)
        col_names = list(table.column_names)
        col_en = table[col_names[0]].to_pylist()
        col_pt = table[col_names[1]].to_pylist()
        for raw_en, raw_pt in zip(col_en, col_pt, strict=True):
            en_txt, pt_txt = str(raw_en).strip(), str(raw_pt).strip()
            if not (12 <= len(en_txt) <= 320 and 12 <= len(pt_txt) <= 320):
                continue
            if en_txt.lower() in forbidden or pt_txt.lower() in forbidden:
                continue
            tatoeba_pairs.append((en_txt, pt_txt))
    else:
        with gzip.open(local_file, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                en_txt, pt_txt = parts[0].strip(), parts[1].strip()
                if not (12 <= len(en_txt) <= 320 and 12 <= len(pt_txt) <= 320):
                    continue
                if en_txt.lower() in forbidden or pt_txt.lower() in forbidden:
                    continue
                tatoeba_pairs.append((en_txt, pt_txt))

    rng.shuffle(tatoeba_pairs)
    selected_pairs = tatoeba_pairs[: dc.max_tatoeba_pairs]

    # Build balanced records across query / document / STS prompts
    records: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    def _add_record(prompt_name: str, lang: str, source: str, text: str) -> None:
        clean = text.strip()
        key = clean.lower()
        if not clean or key in forbidden or key in seen_texts:
            return
        seen_texts.add(key)
        records.append(
            {
                "prompt_name": prompt_name,
                "lang": lang,
                "source": source,
                "text": clean,
            }
        )

    prompt_cycle = ("query", "document", "STS")
    for idx, (en_txt, pt_txt) in enumerate(selected_pairs):
        p_en = prompt_cycle[idx % 3]
        p_pt = prompt_cycle[(idx + 1) % 3]
        _add_record(p_en, "en", "tatoeba_open", en_txt)
        _add_record(p_pt, "pt-BR", "tatoeba_open", pt_txt)

    # 2. Add disjoint calibration samples (already verified disjoint from benchmarks!)
    calib_file = cfg.repo_root / cfg.tier1.quantization.calibration_file
    if calib_file.is_file():
        for line in calib_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            _add_record(
                str(row.get("prompt_name", "query")),
                str(row.get("lang", "pt-BR")),
                "calibration_disjoint",
                str(row["text"]),
            )

    # 3. Add self-authored bilingual IoT / CLI / Systems domain corpus
    for item in _build_domain_technical_augmentations():
        _add_record(item["prompt_name"], item["lang"], item["source"], item["text"])

    rng.shuffle(records)
    val_count = max(100, int(len(records) * dc.val_fraction))
    for idx, rec in enumerate(records):
        rec["id"] = f"dist_{idx + 1:06d}"
        rec["split"] = "val" if idx < val_count else "train"

    corpus_path = cfg.repo_root / dc.corpus_file
    serialized = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    corpus_path.write_text(serialized, encoding="utf-8")
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    by_source: dict[str, int] = {}
    by_lang: dict[str, int] = {}
    for rec in records:
        by_source[rec["source"]] = by_source.get(rec["source"], 0) + 1
        by_lang[rec["lang"]] = by_lang.get(rec["lang"], 0) + 1

    manifest = {
        "version": "1.0.0",
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "seed": cfg.training.seed,
        "total_samples": len(records),
        "train_samples": len(records) - val_count,
        "val_samples": val_count,
        "by_source": by_source,
        "by_lang": by_lang,
        "zero_benchmark_leakage_verified": True,
        "corpus_file": dc.corpus_file,
        "sha256": digest,
    }
    manifest_path = cfg.repo_root / dc.manifest_file
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[lite-lab/corpus] Saved {len(records)} disjoint samples "
        f"(train={manifest['train_samples']}, val={manifest['val_samples']}) -> {corpus_path}",
        file=sys.stderr,
        flush=True,
    )
    return manifest


def precompute_teacher_cache(cfg: Tier2Config) -> dict[str, Any]:
    """Precompute and cache Teacher embeddings (256d FP32) once for fast CPU distillation."""
    dc = cfg.distillation_corpus
    corpus_path = cfg.repo_root / dc.corpus_file
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}. Build corpus first.")

    rows = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    teacher_dir = cfg.repo_root / dc.teacher_model_dir
    print(
        f"[lite-lab/teacher-cache] Loading Teacher ({teacher_dir.name}) on all CPUs "
        f"to encode {len(rows)} samples (dim={dc.teacher_dim})...",
        file=sys.stderr,
        flush=True,
    )
    teacher = OnnxEmbeddingBackend(teacher_dir, num_threads=cfg.training.num_threads)

    # Group by prompt_name so official Gemma prompt prefixes are preserved cleanly
    all_emb = np.zeros((len(rows), dc.teacher_dim), dtype=np.float32)  # [N, teacher_dim]
    grouped: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        grouped.setdefault(str(row["prompt_name"]), []).append(idx)

    done = 0
    for prompt_name, indices in grouped.items():
        texts = [str(rows[i]["text"]) for i in indices]
        bs = dc.teacher_batch_size
        for start in range(0, len(texts), bs):
            chunk_texts = texts[start : start + bs]
            chunk_idxs = indices[start : start + bs]
            vecs = teacher.encode(
                chunk_texts,
                prompt_name=prompt_name,
                batch_size=bs,
                target_dim=dc.teacher_dim,
            )  # [B, teacher_dim]
            all_emb[chunk_idxs] = vecs
            done += len(chunk_texts)
            if done % 2000 == 0 or done == len(rows):
                print(
                    f"[lite-lab/teacher-cache] Encoded {done}/{len(rows)} samples...",
                    file=sys.stderr,
                    flush=True,
                )

    is_val = np.array([row["split"] == "val" for row in rows], dtype=np.bool_)
    cache_path = cfg.repo_root / dc.teacher_cache_file
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        embeddings=all_emb.astype(np.float16),  # Compact float16 cache (~6 MB for 13k x 256)
        is_val=is_val,
    )
    size_mb = cache_path.stat().st_size / (1024.0 * 1024.0)
    summary = {
        "teacher_cache_file": str(cache_path),
        "teacher_model": teacher.manifest["model_id"],
        "num_samples": len(rows),
        "teacher_dim": dc.teacher_dim,
        "cache_size_mb": round(size_mb, 2),
    }
    print(
        f"[lite-lab/teacher-cache] Saved {len(rows)}x{dc.teacher_dim} cache "
        f"({size_mb:.2f} MiB) -> {cache_path}",
        file=sys.stderr,
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Tier 2 distillation corpus & teacher cache."
    )
    parser.add_argument("--config", required=True, help="Path to configs/tier2_distill.yaml.")
    parser.add_argument(
        "--step",
        required=True,
        choices=["corpus", "teacher_cache", "all"],
        help="Pipeline stage to execute.",
    )
    args = parser.parse_args()

    cfg = load_tier2_config(Path(args.config).resolve())
    out: dict[str, Any] = {}
    if args.step in ("corpus", "all"):
        out["corpus"] = build_distillation_corpus(cfg)
    if args.step in ("teacher_cache", "all"):
        out["teacher_cache"] = precompute_teacher_cache(cfg)

    print(json.dumps(out, indent=2, ensure_ascii=False), file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
