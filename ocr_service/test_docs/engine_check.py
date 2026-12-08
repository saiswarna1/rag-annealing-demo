"""Runs inside rag-ocr: OCR the test files and compare with the text they were made from.

Run:  docker compose exec ocr mkdir -p /tmp/t
      for f in ocr_service/test_docs/*; do docker compose cp "$f" ocr:/tmp/t/; done
      docker compose exec ocr python3 /tmp/t/engine_check.py
"""
import difflib, json, sys, time
sys.path.insert(0, "/app")
from ocr_engine import OcrEngine

engine = OcrEngine(["en"], 300, "/models/model")
truth = json.load(open("/tmp/t/truth.json"))
for name, pages in truth.items():
    data = open(f"/tmp/t/{name}", "rb").read()
    started = time.perf_counter()
    got, total = engine.read(data, name)
    seconds = time.perf_counter() - started
    for number, (text, want) in enumerate(zip(got, pages), 1):
        want_words, got_words = want.split(), text.split()
        match = difflib.SequenceMatcher(None, want_words, got_words)
        same = sum(block.size for block in match.get_matching_blocks())
        print(f"===== {name} page {number}/{total}: {same}/{len(want_words)} words exact "
              f"({same / len(want_words):.0%}), {seconds:.1f} s for the file")
        print(text)
        wrong = [(" ".join(want_words[a:b]), " ".join(got_words[c:d]))
                 for tag, a, b, c, d in match.get_opcodes() if tag != "equal"]
        if wrong:
            print("  differences (expected -> got):", wrong)
