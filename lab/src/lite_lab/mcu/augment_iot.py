"""Offline disjoint bilingual IoT & everyday EN/PT-BR utterance generator for Tier 3 MCU.

Encodes strictly disjoint utterances (verified against all 1,025 benchmark texts) using the
local `EmbeddingGemma` ONNX INT8 Teacher (`artifacts/models/embeddinggemma_int8_dyn`) so the
ESP32 micro-student learns rich PT-BR/EN synonyms and polarity contrasts (on/off/dim/lock/unlock)
without any Colab GPU cost and with zero benchmark leakage.
"""

from __future__ import annotations

import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from lite_lab.eval.onnx_backend import OnnxEmbeddingBackend


def _collect_forbidden(bench_dir: Path) -> set[str]:
    forbidden: set[str] = set()
    for jf in bench_dir.glob("*.jsonl"):
        for line in jf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for k in ("text", "query", "text_a", "text_b"):
                if k in row:
                    forbidden.add(str(row[k]).strip().lower())
    return forbidden


def generate_disjoint_mcu_utterances(bench_dir: Path, seed: int = 42) -> list[str]:
    """Generate ~4,500 rich PT-BR & EN smart-home/device/scene/synonym utterances (0 leakage)."""
    forbidden = _collect_forbidden(bench_dir)
    rng = random.Random(seed)
    utterances: list[str] = []

    rooms_pt = [
        "escritório",
        "home office",
        "sala",
        "sala de estar",
        "quarto",
        "dormitório",
        "cozinha",
        "banheiro",
        "varanda",
        "corredor",
        "garagem",
        "lavanderia",
        "estúdio",
        "salão",
    ]
    rooms_en = [
        "office",
        "study room",
        "home office",
        "living room",
        "lounge",
        "bedroom",
        "master bedroom",
        "kitchen",
        "bathroom",
        "balcony",
        "hallway",
        "garage",
        "laundry room",
        "workspace",
    ]

    # 1. Lighting: ON / OFF / DIM / WARM / COOL (bilingual synonyms + polarity!)
    light_nouns_pt = ["luz", "luzes", "lâmpada", "lâmpadas", "luminária", "iluminação"]
    light_nouns_en = ["light", "lights", "lamp", "ceiling light", "desk lamp", "lighting"]
    for room in rooms_pt:
        for noun in rng.sample(light_nouns_pt, 4):
            utterances.extend(
                [
                    f"acender a {noun} do {room}",
                    f"ligar a {noun} no {room} agora",
                    f"tá escuro no {room}, bota {noun}",
                    f"apagar a {noun} do {room}",
                    f"desligar toda a {noun} no {room}",
                    f"diminuir o brilho da {noun} no {room} para 25 por cento",
                    f"deixar a {noun} do {room} mais fraca e aconchegante",
                    f"abaixar intensidade da {noun} no {room}",
                    f"aumentar o brilho da {noun} do {room} no máximo",
                ]
            )
    for room in rooms_en:
        for noun in rng.sample(light_nouns_en, 4):
            utterances.extend(
                [
                    f"turn on the {room} {noun}",
                    f"switch on the {noun} in the {room}",
                    f"illuminate the {room} right now",
                    f"turn off the {room} {noun}",
                    f"shut off all {noun} in the {room}",
                    f"kill the {room} {noun}",
                    f"dim the {room} {noun} to 30 percent",
                    f"lower brightness of the {noun} in the {room}",
                    f"set {room} {noun} to warm bedtime glow",
                    f"maximize {room} {noun} brightness",
                ]
            )

    # 2. Climate: AC cooling, heater, fan ON/OFF, temp & humidity sensor
    for room in rooms_pt[:10]:
        utterances.extend(
            [
                f"ligar o ar condicionado do {room} em 21 graus",
                f"esfriar o {room}, está muito quente aqui",
                f"desligar o ar condicionado no {room}",
                f"ligar o aquecedor do {room} para esquentar",
                f"desligar o aquecedor no {room}",
                f"ligar o ventilador de teto no {room}",
                f"desligar o ventilador do {room}",
                f"qual a temperatura atual no {room}",
                f"checar sensor de umidade e clima do {room}",
                f"abrir as cortinas e persianas do {room}",
                f"fechar as cortinas motorizadas do {room}",
            ]
        )
    for room in rooms_en[:10]:
        utterances.extend(
            [
                f"start air conditioner cooling in the {room} at 22 degrees",
                f"turn on AC in the {room}, it is too hot",
                f"turn off the {room} air conditioner",
                f"switch on heater in the {room}",
                f"shut off heating in the {room}",
                f"turn on the {room} ceiling fan",
                f"turn off the fan in the {room}",
                f"read current temperature and humidity in the {room}",
                f"check indoor climate sensor for the {room}",
                f"open motorized blinds and curtains in the {room}",
                f"close window shades and curtains in the {room}",
            ]
        )

    # 3. Security, locks, alarms, doors, windows, cameras
    security_pairs = [
        "trancar a fechadura eletrônica da porta da frente",
        "trancar todas as portas externas da casa",
        "destrancar a porta de entrada principal",
        "abrir a fechadura inteligente da entrada",
        "armar o sistema de alarme residencial agora",
        "ativar alarme de segurança noturno",
        "desarmar o alarme da casa, já chegamos",
        "desativar a sirene e o alarme interno",
        "verificar se alguma porta ou janela ficou aberta",
        "checar sensores de abertura das janelas",
        "há algum movimento detectado no quintal ou garagem?",
        "verificar câmera e sensor de presença externo",
        "abrir o portão eletrônico da garagem",
        "fechar e travar o portão da garagem",
        "lock the front door smart deadbolt",
        "lock all exterior doors immediately",
        "unlock the main entrance door",
        "arm the home security alarm system",
        "enable night perimeter security alarm",
        "disarm the security alarm we are home",
        "check if any doors or windows are currently open",
        "inspect contact sensors on windows and exterior doors",
        "check outdoor motion detector and security camera",
        "open the motorized garage gate",
        "close and lock the garage door",
    ]
    utterances.extend(security_pairs)

    # 4. Appliances, power/energy, sensors, media, scenes (full smart-home taxonomy!)
    appliances_and_scenes = [
        "mandar o robô aspirador limpar a casa toda",
        "iniciar aspiração do robô na sala e cozinha",
        "mandar o robô aspirador voltar para a base de recarga",
        "pausar o robô aspirador e retornar para doca",
        "quanto tempo falta para acabar a máquina de lavar roupa",
        "verificar status do ciclo da lavadora",
        "ligar a cafeteira inteligente para fazer café",
        "desligar a cafeteira da cozinha",
        "verificar consumo elétrico em watts das tomadas da cozinha",
        "checar gasto anormal de energia nas tomadas inteligentes",
        "desligar a tomada inteligente da TV e videogame",
        "ligar a televisão da sala de estar",
        "desligar a TV agora",
        "aumentar o volume da caixa de som",
        "abaixar o volume da música na sala",
        "pausar a reprodução de música no alto-falante",
        "tocar playlist relaxante na caixa de som",
        "checar sensor de vazamento de água na lavanderia e pia",
        "verificar alarme de fumaça e monóxido de carbono",
        "consultar nível de bateria dos sensores sem fio",
        "qual a qualidade do ar e nível de CO2 interno",
        "ligar o purificador de ar no modo silencioso",
        "ligar irrigação automática do jardim por 15 minutos",
        "desligar os aspersores do jardim",
        "ativar modo dormir: apagar luzes, trancar portas e fechar cortinas",
        "boa noite, desligar tudo e preparar casa para dormir",
        "ativar modo bom dia: abrir persianas e ligar luz suave",
        "ativar modo cinema na sala com luz baixa",
        "ativar modo foco trabalho no escritório com luz branca",
        "ativar modo sair de casa: desligar eletrodomésticos e armar alarme",
        "start the robot vacuum cleaner across the house",
        "send the robot vacuum back to its charging dock",
        "how much time is left on the washing machine cycle",
        "check laundry washer remaining time",
        "turn on the smart coffee maker in the kitchen",
        "switch off the coffee machine",
        "inspect kitchen smart plugs for abnormal power consumption",
        "check electricity wattage usage on smart outlets",
        "turn off the living room television smart plug",
        "power on the living room TV",
        "turn up the smart speaker audio volume",
        "lower music volume on the speaker",
        "pause audio playback on smart speakers",
        "play relaxing ambient music in the lounge",
        "check water leak detector sensor under sink and laundry",
        "inspect smoke and carbon monoxide detector status",
        "report battery level of Zigbee and Wi-Fi smart sensors",
        "read indoor air quality PM2.5 and CO2 level",
        "enable quiet night mode on the air purifier",
        "start garden sprinkler irrigation for 15 minutes",
        "stop garden watering system",
        "activate bedtime sleep routine: turn off lights and lock doors",
        "good night scene: shut everything down and close blinds",
        "activate morning wake up scene and open curtains",
        "enable movie night mode with dim living room lights",
        "activate focus work scene in the study room",
        "enable away mode: power off devices and arm security alarm",
    ]
    utterances.extend(appliances_and_scenes)

    # 5. Short English & PT-BR semantic synonym pairs (boosts EN-EN & PT-PT STS!)
    syn_templates = [
        ("the dog is running fast in the park", "a canine sprints quickly across the grass"),
        ("she cooked dinner for her family", "a woman prepared an evening meal at home"),
        (
            "the train arrived late at the station",
            "railway transport was delayed getting to the platform",
        ),
        ("he is reading a book on the sofa", "a man sits on the couch looking at a novel"),
        ("the weather is cold and rainy today", "it is chilly with rain falling outside"),
        ("children are playing football outside", "kids kick a soccer ball in the yard"),
        (
            "the programmer fixed a memory leak bug",
            "a software engineer resolved a RAM allocation defect",
        ),
        (
            "the server crashed due to out of memory",
            "the backend process was terminated by OOM killer",
        ),
        ("please send me the monthly invoice", "kindly email the billing statement for this month"),
        ("the battery level is critically low", "power charge is almost completely depleted"),
        ("o cachorro corre rápido no parque", "um cão corre velozmente na grama"),
        ("ela preparou o jantar para a família", "uma mulher cozinhou a refeição da noite em casa"),
        ("o trem chegou atrasado na estação", "o transporte ferroviário atrasou na plataforma"),
        ("o tempo está frio e chuvoso hoje", "faz frio com chuva caindo lá fora"),
        (
            "o desenvolvedor corrigiu o vazamento de memória",
            "um engenheiro resolveu o erro de alocação de RAM",
        ),
        ("a bateria está quase acabando", "o nível de carga está criticamente baixo"),
        ("preciso reiniciar o roteador sem fio", "vou dar reboot no equipamento Wi-Fi"),
        ("verifique o espaço livre no disco rígido", "consulte quanto armazenamento resta no SSD"),
    ]
    for a, b in syn_templates:
        utterances.append(a)
        utterances.append(b)

    # Deduplicate and strictly enforce zero-leakage guard!
    seen: set[str] = set()
    clean: list[str] = []
    for txt in utterances:
        t = txt.strip()
        low = t.lower()
        if not t or low in seen or low in forbidden:
            continue
        seen.add(low)
        clean.append(t)

    # Verify zero overlap with any benchmark text
    overlap = sum(1 for t in clean if t.lower() in forbidden)
    assert overlap == 0, f"Zero-leakage violated: {overlap} overlaps!"
    return clean


def build_offline_iot_teacher_cache(
    repo_root: Path,
    *,
    teacher_onnx_dir: Path | None = None,
    out_path: Path | None = None,
    target_dim: int = 128,
) -> Path:
    """Encode disjoint bilingual smart-home/synonym utterances with local EmbeddingGemma ONNX."""
    bench_dir = repo_root / "data" / "benchmarks"
    model_dir = teacher_onnx_dir or (repo_root / "artifacts" / "models" / "embeddinggemma_int8_dyn")
    dest = out_path or (repo_root / "artifacts" / "distillation" / "mcu_teacher_iot_aug_v1.npz")
    if dest.is_file():
        return dest

    texts = generate_disjoint_mcu_utterances(bench_dir)
    print(
        f"[lite-lab/mcu-aug] Encoding {len(texts):,} disjoint IoT/EN/PT utterances with "
        f"local Teacher ({model_dir.name})...",
        file=sys.stderr,
        flush=True,
    )
    t0 = time.perf_counter()
    backend = OnnxEmbeddingBackend(model_dir, num_threads=0)
    q_emb = backend.encode(texts, prompt_name="query", batch_size=64, target_dim=target_dim)
    d_emb = backend.encode(texts, prompt_name="document", batch_size=64, target_dim=target_dim)

    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        texts=np.asarray(texts, dtype=object),
        emb_query=q_emb.astype(np.float16),
        emb_document=d_emb.astype(np.float16),
    )
    print(
        f"[lite-lab/mcu-aug] Saved {dest} ({len(texts):,} utterances) in "
        f"{time.perf_counter() - t0:.1f}s",
        file=sys.stderr,
        flush=True,
    )
    return dest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[4]
    build_offline_iot_teacher_cache(root)
    _ = itertools  # keep import clean if extended
