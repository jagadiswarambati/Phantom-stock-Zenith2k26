"""Check YOUR filled deck against the blank template. Usage:
python scripts/check_deck.py blank_template.pptx filled.pptx   (needs python-pptx)
Counts include spaces and line breaks. It cannot see text overflow: look at each slide."""
import re, sys
from pptx import Presentation

blank, mine = Presentation(sys.argv[1]), Presentation(sys.argv[2])
fails = []
if len(mine.slides) != len(blank.slides):
    fails.append(f"slide count is {len(mine.slides)}, template has {len(blank.slides)}")
pictures = 0
for n, (b, m) in enumerate(zip(blank.slides, mine.slides), 1):
    have = {s.name: s for s in m.shapes}
    want = {s.name: s for s in b.shapes}
    for name, s in want.items():
        if name == "IMG_ARCH" and name not in have:
            continue
        if name not in have:
            fails.append(f"slide {n}: box {name} is missing")
            continue
        h = have[name]
        if (h.left, h.top, h.width, h.height) != (s.left, s.top, s.width, s.height):
            fails.append(f"slide {n}: box {name} was moved or resized")
        if name.startswith("F") and name != "FOOT":
            label = want["L" + name[1:]].text_frame.text
            limit = int(re.search(r"\(max (\d+)\)", label).group(1)) if "(max" in label else None
            text = h.text_frame.text.replace("\v", "\n").strip()
            count = f"{len(text)}/{limit}" if limit else str(len(text))
            problem = ("empty" if not text else "placeholder not replaced" if text == s.text_frame.text.strip()
                       else "over limit" if limit and len(text) > limit else "")
            print(f"slide {n} {name:18s} {count:>8s} {'FAIL: ' + problem if problem else 'PASS'}")
            if problem:
                fails.append(f"slide {n}: {name} {problem}")
    extra = [s for s in m.shapes if s.name not in want]
    pictures += sum(s.shape_type == 13 for s in extra)
    fails += [f"slide {n}: added box {s.name}" for s in extra if not (n == 3 and s.shape_type == 13)]
if pictures > 1:
    fails.append("more than one image on slide 3")
print("\nOVERALL:", "FAIL" if fails else "PASS (still check overflow and truthfulness by eye)")
for f in fails:
    print(" -", f)
