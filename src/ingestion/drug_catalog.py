"""Curated list of widely used drugs to fetch from openFDA."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ProductPref = Literal["rx", "otc"]


@dataclass(frozen=True)
class DrugTarget:
    key: str                    # canonical snake_case generic key (leaflet filename)
    query: str                  # openFDA generic_name search phrase
    category: str
    prefer: ProductPref = "rx"  # Rx labels are richer; OTC for drugs mainly sold OTC
    route: str = "ORAL"         # preferred openFDA route
    combo: bool = False         # True if the generic is a fixed-dose combination
    note: str = ""              # caveat stored on the leaflet (e.g. which strength the label covers)

    @property
    def display_name(self) -> str:
        return self.query.title() if not self.combo else self.query.title().replace(" And ", " / ")


_INH = "RESPIRATORY (INHALATION)"

DRUG_CATALOG: tuple[DrugTarget, ...] = (
    # Analgesics / NSAIDs
    DrugTarget("acetaminophen", "acetaminophen", "analgesic", prefer="otc"),
    DrugTarget("ibuprofen", "ibuprofen", "analgesic_nsaid"),
    DrugTarget("diclofenac", "diclofenac", "analgesic_nsaid"),
    DrugTarget("aspirin", "aspirin", "analgesic_nsaid", prefer="otc"),
    DrugTarget("naproxen", "naproxen", "analgesic_nsaid"),
    DrugTarget("celecoxib", "celecoxib", "analgesic_nsaid"),
    DrugTarget("meloxicam", "meloxicam", "analgesic_nsaid"),
    DrugTarget("tramadol", "tramadol", "analgesic_opioid"),
    # Antibiotics / anti-infectives
    DrugTarget("amoxicillin", "amoxicillin", "antibiotic"),
    DrugTarget("amoxicillin_clavulanate", "amoxicillin and clavulanate potassium", "antibiotic", combo=True),
    DrugTarget("azithromycin", "azithromycin", "antibiotic"),
    DrugTarget("ciprofloxacin", "ciprofloxacin", "antibiotic"),
    DrugTarget("levofloxacin", "levofloxacin", "antibiotic"),
    DrugTarget("doxycycline", "doxycycline", "antibiotic"),
    DrugTarget("cephalexin", "cephalexin", "antibiotic"),
    DrugTarget("cefuroxime", "cefuroxime axetil", "antibiotic"),
    DrugTarget("clarithromycin", "clarithromycin", "antibiotic"),
    DrugTarget("metronidazole", "metronidazole", "antibiotic"),
    DrugTarget("nitrofurantoin", "nitrofurantoin", "antibiotic"),
    DrugTarget("sulfamethoxazole_trimethoprim", "sulfamethoxazole and trimethoprim", "antibiotic", combo=True),
    DrugTarget("clindamycin", "clindamycin", "antibiotic"),
    # Cardiovascular / hypertension / lipids / anticoagulants
    DrugTarget("bisoprolol", "bisoprolol fumarate", "cardiovascular"),
    DrugTarget("amlodipine", "amlodipine besylate", "cardiovascular"),
    DrugTarget("atorvastatin", "atorvastatin calcium", "cardiovascular_lipid"),
    DrugTarget("rosuvastatin", "rosuvastatin calcium", "cardiovascular_lipid"),
    DrugTarget("simvastatin", "simvastatin", "cardiovascular_lipid"),
    DrugTarget("lisinopril", "lisinopril", "cardiovascular"),
    DrugTarget("enalapril", "enalapril maleate", "cardiovascular"),
    DrugTarget("losartan", "losartan potassium", "cardiovascular"),
    DrugTarget("valsartan", "valsartan", "cardiovascular"),
    DrugTarget("metoprolol", "metoprolol", "cardiovascular"),
    DrugTarget("carvedilol", "carvedilol", "cardiovascular"),
    DrugTarget("hydrochlorothiazide", "hydrochlorothiazide", "cardiovascular_diuretic"),
    DrugTarget("furosemide", "furosemide", "cardiovascular_diuretic"),
    DrugTarget("spironolactone", "spironolactone", "cardiovascular_diuretic"),
    DrugTarget("clopidogrel", "clopidogrel", "cardiovascular_antiplatelet"),
    DrugTarget("warfarin", "warfarin sodium", "cardiovascular_anticoagulant"),
    # Diabetes
    DrugTarget("metformin", "metformin hydrochloride", "diabetes"),
    DrugTarget("glimepiride", "glimepiride", "diabetes"),
    DrugTarget("sitagliptin", "sitagliptin", "diabetes"),
    DrugTarget(
        "insulin_glargine", "insulin glargine", "diabetes_insulin", route="SUBCUTANEOUS",
        note="Indexed label is insulin glargine U-300 (300 units/mL, Toujeo-type pens). Lantus and Basaglar are U-100 (100 units/mL); U-300 dosing and pen instructions are not interchangeable unit-for-unit with U-100.",
    ),
    DrugTarget("insulin_lispro", "insulin lispro", "diabetes_insulin", route="SUBCUTANEOUS"),
    DrugTarget("empagliflozin", "empagliflozin", "diabetes"),
    DrugTarget("dapagliflozin", "dapagliflozin", "diabetes"),
    DrugTarget("pioglitazone", "pioglitazone", "diabetes"),
    # GI / stomach
    DrugTarget("omeprazole", "omeprazole", "gastrointestinal"),
    DrugTarget("esomeprazole", "esomeprazole magnesium", "gastrointestinal"),
    DrugTarget("pantoprazole", "pantoprazole sodium", "gastrointestinal"),
    DrugTarget("lansoprazole", "lansoprazole", "gastrointestinal"),
    DrugTarget("famotidine", "famotidine", "gastrointestinal"),
    DrugTarget("metoclopramide", "metoclopramide", "gastrointestinal"),
    DrugTarget("ondansetron", "ondansetron", "gastrointestinal"),
    DrugTarget("loperamide", "loperamide hydrochloride", "gastrointestinal", prefer="otc"),
    DrugTarget("bisacodyl", "bisacodyl", "gastrointestinal", prefer="otc"),
    DrugTarget("lactulose", "lactulose", "gastrointestinal"),
    # Allergy / respiratory
    DrugTarget("cetirizine", "cetirizine hydrochloride", "allergy", prefer="otc"),
    DrugTarget("loratadine", "loratadine", "allergy", prefer="otc"),
    DrugTarget("desloratadine", "desloratadine", "allergy"),
    DrugTarget("fexofenadine", "fexofenadine hydrochloride", "allergy", prefer="otc"),
    DrugTarget("montelukast", "montelukast sodium", "respiratory"),
    DrugTarget("albuterol", "albuterol sulfate", "respiratory", route=_INH),
    DrugTarget("budesonide", "budesonide", "respiratory", route=_INH),
    DrugTarget("fluticasone", "fluticasone propionate", "respiratory", route=_INH),
    DrugTarget("diphenhydramine", "diphenhydramine hydrochloride", "allergy", prefer="otc"),
    DrugTarget("ipratropium", "ipratropium bromide", "respiratory", route=_INH),
    # Vitamins / minerals
    DrugTarget("cyanocobalamin", "cyanocobalamin", "vitamin", route="INTRAMUSCULAR"),
    DrugTarget("folic_acid", "folic acid", "vitamin"),
    DrugTarget("ergocalciferol", "ergocalciferol", "vitamin"),
    DrugTarget("iron_sucrose", "iron sucrose", "mineral", route="INTRAVENOUS"),
    DrugTarget("ascorbic_acid", "ascorbic acid", "vitamin", route="INTRAVENOUS"),
    DrugTarget("potassium_chloride", "potassium chloride", "mineral"),
    # Other commonly used
    DrugTarget("levothyroxine", "levothyroxine sodium", "endocrine"),
    DrugTarget("prednisolone", "prednisolone", "corticosteroid"),
    DrugTarget("dexamethasone", "dexamethasone", "corticosteroid"),
    DrugTarget("fluconazole", "fluconazole", "antifungal"),
    DrugTarget("acyclovir", "acyclovir", "antiviral"),
    DrugTarget("sildenafil", "sildenafil citrate", "urology"),
    DrugTarget("tamsulosin", "tamsulosin hydrochloride", "urology"),
    DrugTarget("allopurinol", "allopurinol", "gout"),
    DrugTarget("colchicine", "colchicine", "gout"),
)
