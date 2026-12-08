"""Makes test documents that look like scans (pictures only, no text layer).

Run:  python3 ocr_service/test_docs/make_test_docs.py ocr_service/test_docs
"""
import json, random, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

out = Path(sys.argv[1])
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

def page(lines, size, font_size):
    """lines: list of (text, bold) ; "" = blank line. Returns a slightly noisy grey 'scan'."""
    img = Image.new("L", size, 238)
    d = ImageDraw.Draw(img)
    regular, bold = ImageFont.truetype(FONT, font_size), ImageFont.truetype(BOLD, int(font_size * 1.15))
    y = int(font_size * 2.5)
    for text, is_bold in lines:
        if text:
            d.text((int(font_size * 2.5), y), text, font=bold if is_bold else regular, fill=25)
        y += int(font_size * 1.5)
    random.seed(1)
    px = img.load()
    for _ in range(size[0] * size[1] // 60):           # speckles, like a scanner
        x, yy = random.randrange(size[0]), random.randrange(size[1])
        px[x, yy] = random.choice((120, 180, 255))
    return img.rotate(0.4, fillcolor=238, resample=Image.BICUBIC).filter(ImageFilter.GaussianBlur(0.6))

notice = [
    ("SERVICE NOTICE - OCR TEST DOCUMENT", True), ("", False),
    ("Model: XC-18ZTEST Split Air Conditioner", False), ("", False),
    ("Filter cleaning", True),
    ("Clean the air filter every 14 days. Wash it in lukewarm water", False),
    ("below 40 degrees C and let it dry in the shade before refitting.", False), ("", False),
    ("Error code E7", True),
    ("E7 means the outdoor fan motor is blocked. Switch off the unit,", False),
    ("remove leaves or debris around the outdoor unit and restart", False),
    ("after 10 minutes.", False), ("", False),
    ("Service hotline: 1800-123-4567 (Monday to Saturday, 9 am to 6 pm)", False),
]
pdf_pages = [
    [("INSTALLATION CHECKLIST - OCR TEST PDF", True), ("", False),
     ("Page one: before installation", True),
     ("Keep at least 30 cm of free space above the indoor unit.", False),
     ("The outdoor unit must stand on a level base, 10 cm above the ground.", False),
     ("Use a dedicated 16 A socket with earthing for the air conditioner.", False)],
    [("REMOTE CONTROL - OCR TEST PDF", True), ("", False),
     ("Page two: batteries and pairing", True),
     ("The remote control uses two AAA batteries.", False),
     ("To pair it again, press and hold the TIMER button for 7 seconds", False),
     ("until the display shows the letters PR.", False)],
]

page(notice, (1700, 1150), 36).save(out / "ocr_test_notice.png")
pages = [page(p, (1240, 1754), 30).convert("RGB") for p in pdf_pages]   # A4 at 150 dpi
pages[0].save(out / "ocr_test_scan.pdf", save_all=True, append_images=pages[1:], resolution=150)
truth = {"ocr_test_notice.png": ["\n".join(t for t, _ in notice if t)],
         "ocr_test_scan.pdf": ["\n".join(t for t, _ in p if t) for p in pdf_pages]}
(out / "truth.json").write_text(json.dumps(truth, indent=1))
print("made", sorted(p.name for p in out.iterdir()))
