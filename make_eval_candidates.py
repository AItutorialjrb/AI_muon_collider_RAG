import json

CHUNKS_PATH = "/eos/home-r/rjiang/RAG_muon_collider/data/index/chunks.json"

KEYWORDS = [
    "beam-induced background",
    "BIB",
    "shield",
    "machine detector interface",
    "timing",
    "power per luminosity",
    "sustainable",
    "compact",
    "Higgs",
    "highest energies"
]

with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

for kw in KEYWORDS:
    print(f"\n===== KEYWORD: {kw} =====")
    n = 0
    for c in chunks:
        text = c["text"].lower()
        if kw.lower() in text:
            preview = c["text"][:300].replace("\n", " ")
            print(f"chunk_id={c['chunk_id']} | source={c['source']}")
            print(f"preview={preview}")
            print()
            n += 1
            if n >= 10:
                break
