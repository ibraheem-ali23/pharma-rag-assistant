"""Create the demo leaflets used to try the upload flow by hand (drag-and-drop in the web app).

    python scripts/make_demo_samples.py

Writes demo_samples/sample_leaflet_panadol_extra.png (a photographed-style bilingual leaflet, read by local OCR)
and demo_samples/sample_leaflet_motilium.pdf (a digital PDF, read by PyMuPDF). The text follows the usual content
of these leaflets but is a demo sample, not an official manufacturer document. Nothing is indexed by this script.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "demo_samples"

CSS = """
* { font-family: sans-serif; }
body { color: #0e1726; font-size: 11pt; line-height: 1.35; }
h1 { font-size: 20pt; margin: 0 0 2pt 0; color: #0b5d63; }
.sub { font-size: 10.5pt; color: #3a4a5c; margin: 0 0 8pt 0; }
h2 { font-size: 13pt; margin: 10pt 0 2pt 0; color: #0b5d63; border-bottom: 1px solid #9fc7c9; }
p, li { margin: 0 0 3pt 0; }
.ar { direction: rtl; text-align: right; }
.note { font-size: 8.5pt; color: #6b7785; margin-top: 12pt; }
"""

PANADOL_EXTRA = """
<h1>PANADOL EXTRA</h1>
<p class="sub">Paracetamol 500 mg + Caffeine 65 mg film-coated tablets — Patient information leaflet</p>
<p class="sub ar">بانادول إكسترا — باراسيتامول ٥٠٠ مجم + كافيين ٦٥ مجم</p>

<h2>Indications</h2>
<p>Panadol Extra is used for the relief of mild to moderate pain, including headache, migraine, toothache,
backache, period pain, muscle and joint pain, and for reducing fever and the discomfort of colds and flu.</p>
<p class="ar">دواعي الاستعمال: تخفيف الآلام الخفيفة والمتوسطة مثل الصداع وآلام الأسنان والظهر وآلام الدورة، وخفض الحرارة.</p>

<h2>Dosage</h2>
<p>Adults and children aged 12 years and over: 2 tablets every 4 to 6 hours as needed.
Do not take more than 8 tablets in 24 hours. Leave at least 4 hours between doses.
Not recommended for children under 12 years.</p>
<p class="ar">الجرعة: للبالغين والأطفال من ١٢ سنة فأكثر قرصان كل ٤ إلى ٦ ساعات، بحد أقصى ٨ أقراص في ٢٤ ساعة.</p>

<h2>Warnings</h2>
<p>Do not take with any other paracetamol-containing products. Taking more than the recommended dose may cause
serious liver damage. Ask a doctor before use if you have liver or kidney disease or drink alcohol regularly.
Limit coffee, tea and other caffeine-containing drinks while taking this medicine.</p>
<p class="ar">التحذيرات: لا تستخدمه مع أدوية أخرى تحتوي على الباراسيتامول. الجرعة الزائدة قد تسبب تلفًا خطيرًا في الكبد.</p>

<h2>Side Effects</h2>
<p>Side effects are rare. Stop taking the medicine and tell your doctor if you notice allergic reactions such as
skin rash or swelling, breathing problems, or unexplained bruising. Caffeine may cause nervousness, sleeplessness
and a fast heartbeat.</p>
<p class="ar">الآثار الجانبية: نادرة، وقد يسبب الكافيين العصبية والأرق وسرعة ضربات القلب.</p>

<h2>Storage</h2>
<p>Store below 25°C in a dry place. Keep out of the sight and reach of children.</p>

<p class="note">Demo sample prepared for testing the PharmaLens upload feature — not an official manufacturer leaflet.</p>
"""

MOTILIUM = """
<h1>MOTILIUM 10 mg</h1>
<p class="sub">Domperidone 10 mg film-coated tablets — Package leaflet: information for the patient</p>
<p class="sub ar">موتيليوم ١٠ مجم — دومبيريدون</p>

<h2>Indications</h2>
<p>Motilium is used in adults and adolescents 12 years of age and older weighing 35 kg or more to treat nausea
and vomiting.</p>

<h2>Dosage</h2>
<p>Adults and adolescents 12 years and older weighing 35 kg or more: one 10 mg tablet up to three times per day,
if possible before meals. Do not take more than 30 mg (three tablets) per day. Treatment should not normally
last longer than one week.</p>

<h2>Contraindications</h2>
<p>Do not take Motilium if you have moderate or severe liver disease, a heart condition that affects the heart
rhythm (such as prolonged QT interval), a prolactin-releasing pituitary tumour, or if you take medicines such as
ketoconazole, erythromycin or clarithromycin.</p>

<h2>Warnings</h2>
<p>Domperidone may be associated with an increased risk of heart rhythm disorder and cardiac arrest, especially in
people over 60 years old or taking more than 30 mg per day. Tell your doctor if you have heart, liver or kidney
problems. Stop treatment and contact your doctor if you have palpitations, fainting or a fast heartbeat.</p>

<h2>Side Effects</h2>
<p>Common: dry mouth. Uncommon: anxiety, drowsiness, headache, diarrhoea, itching, breast enlargement or pain,
and unusual production of breast milk. Not known: heart rhythm disorders, convulsions, and allergic reactions.</p>

<h2>Pregnancy and breast-feeding</h2>
<p>Ask your doctor or pharmacist for advice before taking this medicine if you are pregnant or breast-feeding.</p>

<h2>Storage</h2>
<p>Store below 30°C in the original package. Keep out of the sight and reach of children.</p>

<p class="note">Demo sample prepared for testing the PharmaLens upload feature — not an official manufacturer leaflet.</p>
"""


def build_pdf(body: str, path: Path) -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # A4 in points
    spare, _ = page.insert_htmlbox(pymupdf.Rect(48, 44, 547, 806), body, css=CSS)
    if spare < 0:
        raise SystemExit(f"{path.name}: text does not fit on one page")
    doc.save(path, garbage=3, deflate=True)
    return doc


def main() -> int:
    OUT_DIR.mkdir(exist_ok=True)
    motilium = OUT_DIR / "sample_leaflet_motilium.pdf"
    build_pdf(MOTILIUM, motilium).close()

    panadol_pdf = build_pdf(PANADOL_EXTRA, OUT_DIR / "_panadol.pdf")
    image = OUT_DIR / "sample_leaflet_panadol_extra.png"
    panadol_pdf[0].get_pixmap(dpi=150).save(image)  # a scanned / photographed page: no selectable text
    panadol_pdf.close()
    (OUT_DIR / "_panadol.pdf").unlink()

    for f in (image, motilium):
        print(f"{f} ({f.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
