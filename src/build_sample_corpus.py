"""Generate reproducible ESG and LCA sample PDF briefs using PyMuPDF."""

from pathlib import Path
from typing import Dict, List

import pymupdf


SAMPLE_DOCUMENTS: List[Dict[str, object]] = [
    {
        "filename": "01_li_ion_pyrometallurgical_lca_2023.pdf",
        "title": "Life Cycle Assessment of Pyrometallurgical Recycling for NMC811 EV Batteries",
        "subtitle": "Research Synthesis Brief | Journal of Cleaner Battery Systems (2023)",
        "metadata_block": [
            "Domain: Li-Ion Battery Recycling (Pyrometallurgical)",
            "Functional Unit: 1 kWh of recovered battery cell capacity",
            "System Boundary: Gate-to-Gate (smelter intake to refined alloy output)",
            "Grid Factor: 0.255 kg CO2e/kWh (EU-27 average electricity mix)",
            "GWP Range: 48.2 - 64.5 kg CO2e/kWh recovered capacity",
            "Allocation Method: Cut-off (100:0 recycled content approach)",
        ],
        "sections": [
            (
                "1. Process Scope and Inventory Modeling",
                "Pyrometallurgical treatment feeds disassembled NMC811 modules directly into a high-temperature "
                "shaft furnace operating at 1400 C without prior electrolyte stripping. Cobalt, nickel, and copper "
                "coalesce into a matte alloy phase while lithium, aluminum, and graphite partition into silicate slag "
                "or combust as furnace reductant. Electricity demand for smelting and subsequent solvent extraction "
                "totals 18.4 kWh per kWh of equivalent cell capacity under EU-27 grid carbon intensity (0.255 kg CO2e/kWh). "
                "Natural gas auxiliary burners contribute 29% of direct Scope 1 process emissions. Because graphite "
                "anode carbon oxidizes during smelting, direct CO2 stack release adds 6.8 kg CO2e per kWh of cell capacity.",
            ),
            (
                "2. Impact Results and Sensitivity",
                "Across three European pilot smelter inventories, Cradle/Gate global warming potential spans "
                "48.2 to 64.5 kg CO2e/kWh of recovered capacity when downstream hydrometallurgical refining of the "
                "Co-Ni matte is included. Nickel and cobalt recovery efficiencies exceed 93%, delivering substantial "
                "avoided-mining credits if system expansion were applied. However, this study strictly follows the "
                "cut-off (100:0) allocation rule from ISO 14044 Annex D so that end-of-life credits are not subtracted "
                "from upstream primary cell manufacturing burdens. Replacing EU-27 power with a coal-heavy grid "
                "(0.72 kg CO2e/kWh) shifts total recycling GWP upward by 38%.",
            ),
            (
                "3. Documented Methodology and Data Gaps",
                "Data Gap: High-temperature slag lithium loss rates lack primary industrial smelter measurements and rely on lab mass balances. "
                "Data Gap: Off-gas hydrogen fluoride scrubbing energy is approximated from secondary Ecoinvent 3.8 chemical proxies. "
                "Data Gap: Pre-treatment module transport distances are assumed constant at 150 km without regional logistics variance.",
            ),
        ],
    },
    {
        "filename": "02_li_ion_hydrometallurgical_lca_india_2024.pdf",
        "title": "Hydrometallurgical Black-Mass Recovery for LFP and NMC Packs Under Indian Grid Conditions",
        "subtitle": "Regional LCA Working Paper | South Asia Energy Storage Consortium (2024)",
        "metadata_block": [
            "Domain: Li-Ion Battery Recycling (Hydrometallurgical)",
            "Functional Unit: 1 kg of spent EV battery pack processed",
            "System Boundary: Cradle-to-Grave with End-of-Life avoided-burden credit",
            "Grid Factor: 0.716 kg CO2e/kWh (India CEA national grid weighted average)",
            "GWP Range: 3.85 - 5.10 kg CO2e/kg spent pack",
            "Allocation Method: System expansion (avoided primary metal production)",
        ],
        "sections": [
            (
                "1. Mechanical Pre-Treatment and Leaching Inventory",
                "Spent commercial two-wheeler and passenger EV packs undergo cryogenic or inert-atmosphere shredding, "
                "magnetic separation, and sieving to yield cathode-rich black mass (46% of pack mass). Leaching uses "
                "2.0 M sulfuric acid and hydrogen peroxide at 70 C, followed by selective precipitation of lithium "
                "carbonate and solvent extraction of cobalt and nickel sulfates. Operating in western India under the "
                "Central Electricity Authority national grid emission factor (0.716 kg CO2e/kWh), mechanical shredding "
                "and thermal drying account for 41% of direct energy emissions, while inorganic reagent production "
                "(H2SO4, NaOH, H2O2) drives 44% of total gross climate impact.",
            ),
            (
                "2. Net GWP Accounting and Chemistry Contrast",
                "Gross processing burden equals 3.85 kg CO2e/kg for LFP packs and 5.10 kg CO2e/kg for NMC622 packs "
                "prior to avoided-burden substitution. Applying system expansion credits for recovered battery-grade "
                "lithium carbonate and nickel sulfate yields net negative emissions (-1.92 kg CO2e/kg) for NMC622, "
                "whereas LFP packs remain net positive (+0.64 kg CO2e/kg) due to lower embedded metal credit value. "
                "Direct comparison against studies normalized per kWh of cell capacity requires explicit pack gravimetric "
                "energy density conversion (typically 135-165 Wh/kg at pack level).",
            ),
            (
                "3. Documented Methodology and Data Gaps",
                "Data Gap: Sulfuric acid and hydrogen peroxide emission factors rely on European averages rather than Indian chlor-alkali plant data. "
                "Data Gap: Zero-liquid-discharge sodium sulfate crystallization energy is omitted from plant utility meters. "
                "Data Gap: State-level renewable grid decarbonization trajectories between 2024 and 2030 are excluded from sensitivity runs.",
            ),
        ],
    },
    {
        "filename": "03_li_ion_direct_cathode_recycling_2024.pdf",
        "title": "Direct Cathode Regeneration and Hydrothermal Relithiation LCA for NMC622 Cells",
        "subtitle": "Pilot Scale Assessment | Circular Materials Engineering Review (2024)",
        "metadata_block": [
            "Domain: Li-Ion Battery Recycling (Direct Recycling)",
            "Functional Unit: 1 kg of battery-grade NMC622 cathode active material (CAM)",
            "System Boundary: Cradle-to-Gate (recycling facility intake to regenerated CAM)",
            "Grid Factor: 0.140 kg CO2e/kWh (Renewable-heavy industrial microgrid)",
            "GWP Range: 4.10 - 6.80 kg CO2e/kg CAM",
            "Allocation Method: Mass allocation across cathode, graphite anode, and copper foil",
        ],
        "sections": [
            (
                "1. Direct Regeneration Pathway",
                "Unlike pyrometallurgical smelting or full acid dissolution, direct recycling preserves the layered "
                "crystal morphology of degraded NMC622 cathode particles. Cells are discharged, delaminated using "
                "NMP-free green solvent detachment, and subjected to hydrothermal relithiation in a LiOH/Li2SO4 "
                "autoclave at 220 C followed by short annealing at 800 C. Because chemical precursor resynthesis is "
                "bypassed, total process GWP falls to 4.10 - 6.80 kg CO2e/kg CAM compared to 18.5 - 23.0 kg CO2e/kg "
                "for virgin NMC622 cathode synthesis. Shared dismantling burdens are partitioned using physical mass "
                "allocation across cathode powder, recovered graphite, and aluminum/copper current collectors.",
            ),
            (
                "2. Electricity Mix and Scale Sensitivity",
                "The baseline facility draws from a solar-plus-wind industrial microgrid rated at 0.140 kg CO2e/kWh. "
                "Annealing furnace electricity represents 52% of facility utility demand; shifting the same plant to "
                "a 0.716 kg CO2e/kWh fossil-dominant grid increases regenerated CAM emissions from 4.85 to 9.30 kg CO2e/kg. "
                "Feedstock sorting purity strongly influences yield: mixed LFP/NMC scrap contamination above 3% forces "
                "fallback to hydrometallurgical leaching.",
            ),
            (
                "3. Documented Methodology and Data Gaps",
                "Data Gap: Hydrothermal relithiation autoclave energy intensity is linearly extrapolated from lab-scale 500 g batch reactors. "
                "Data Gap: Cycle-life parity between regenerated CAM and virgin CAM is unverified beyond 400 commercial charge cycles. "
                "Data Gap: Binder removal solvent recovery efficiency is assumed at 95% without continuous pilot-plant validation.",
            ),
        ],
    },
    {
        "filename": "04_solar_pv_mono_si_iso14040_2023.pdf",
        "title": "ISO 14040/14044 Comparative LCA of Utility-Scale Mono-PERC and TOPCon Solar PV in India",
        "subtitle": "Photovoltaic Systems Technical Report | Renewable Infrastructure Lab (2023)",
        "metadata_block": [
            "Domain: Solar PV Utility-Scale LCA",
            "Functional Unit: 1 MWh of AC electricity delivered to the grid over 25 years",
            "System Boundary: Cradle-to-Grave (polysilicon mining through BOS and decommissioning)",
            "Grid Factor: 0.680 kg CO2e/kWh (Hybrid Xinjiang wafer + Gujarat module assembly grid)",
            "GWP Range: 32.4 - 46.8 kg CO2e/MWh AC electricity",
            "Allocation Method: Economic allocation for polysilicon kerf and metallurgical by-products",
        ],
        "sections": [
            (
                "1. Upstream Wafer Supply Chain and Module Efficiency",
                "This ISO 14040/14044 compliant assessment models a 100 MWp ground-mounted solar park in Rajasthan "
                "(GHI 2050 kWh/m2/year, performance ratio 0.81, annual degradation 0.45% for TOPCon vs 0.55% for Mono-PERC). "
                "Upstream Siemens-process polysilicon purification and Czochralski ingot pulling remain the dominant "
                "embodied carbon hotspots, accounting for 58% of module cradle-to-gate emissions under a 0.680 kg CO2e/kWh "
                "hybrid manufacturing electricity mix. Silicon kerf slurry co-products and off-spec chunks are partitioned "
                "using economic allocation based on 5-year market price ratios.",
            ),
            (
                "2. Lifecycle Carbon Intensity and Energy Payback",
                "Delivered AC lifecycle GWP ranges from 32.4 kg CO2e/MWh for bifacial TOPCon with single-axis trackers "
                "to 46.8 kg CO2e/MWh for fixed-tilt Mono-PERC modules. Energy payback time (EPBT) averages 1.15 years "
                "under Rajasthan irradiance. Balance-of-system (galvanized steel mounting structures, aluminum frames, "
                "copper cabling, and central inverters) contributes 24% of total cradle-to-grave GWP. Domestic Indian "
                "wafer manufacturing powered by dedicated 100% solar PPAs would cut delivered lifecycle GWP below 21 kg CO2e/MWh.",
            ),
            (
                "3. Documented Methodology and Data Gaps",
                "Data Gap: Silver paste and intact silicon wafer recovery efficiencies during end-of-life delamination lack Indian commercial recycler data. "
                "Data Gap: Fluidized-bed reactor polysilicon electricity consumption relies on 2019 international literature proxies. "
                "Data Gap: Central inverter replacement intervals over 25 years lack field failure curves for desert thermal dust stress.",
            ),
        ],
    },
    {
        "filename": "05_brsr_indian_steel_climate_disclosure_fy24.pdf",
        "title": "BRSR Core Climate and Scope 3 Disclosure Brief: Integrated Indian Flat-Steel Producer (FY24)",
        "subtitle": "Corporate ESG Assurance & Decarbonization Filing | SEBI BRSR Core Framework",
        "metadata_block": [
            "Domain: Corporate ESG / BRSR (Integrated Steel)",
            "Functional Unit: 1 metric tonne of crude steel produced (tCS)",
            "System Boundary: Operational Control (Scope 1, Scope 2, partial Scope 3 Cat 1 and Cat 4)",
            "Grid Factor: 0.810 kg CO2e/kWh (Captive coal power plant plus Indian grid blend)",
            "GWP Range: 2180 - 2420 kg CO2e/tCS (2.18 - 2.42 tCO2e/tCS)",
            "Allocation Method: Physical mass allocation between hot-rolled coil and granulated slag",
        ],
        "sections": [
            (
                "1. Emissions Profile Under SEBI BRSR Core",
                "For FY 2023-24, crude steel output reached 9.4 million tonnes across blast furnace-basic oxygen furnace "
                "(BF-BOF) routes. Direct Scope 1 combustion and reduction emissions dominate at 1.94 tCO2e/tCS, driven by "
                "imported coking coal and pulverized coal injection. Scope 2 purchased and captive electricity adds "
                "0.24 tCO2e/tCS at a blended emission factor of 0.810 kg CO2e/kWh, pushing plant-to-plant intensity "
                "between 2180 and 2420 kg CO2e/tCS. Granulated blast-furnace slag sold to cement manufacturers is "
                "allocated on a physical mass basis rather than economic value, materially altering attributed steel intensity "
                "compared to Worldsteel system-expansion benchmarks.",
            ),
            (
                "2. CBAM Readiness and Scope 3 Disclosure Maturity",
                "With EU Carbon Border Adjustment Mechanism (CBAM) transitional reporting underway, the company expanded "
                "Scope 3 accounting to Category 1 (purchased iron ore pellets, ferro-alloys, limestone) and Category 4 "
                "(upstream rail and maritime freight). However, primary supplier-specific emission factors cover only 22% "
                "of ferro-alloy procurement spend; the remainder defaults to spend-based EEIO factors, creating a +/-18% "
                "uncertainty band on embedded export emissions.",
            ),
            (
                "3. Documented Methodology and Data Gaps",
                "Data Gap: Upstream coking coal fugitive methane emissions rely on IPCC Tier 1 defaults instead of mine-specific measurements. "
                "Data Gap: Scope 3 Category 11 (use of sold products) and Category 15 (financed investments) are omitted from FY24 filings. "
                "Data Gap: Supplier-specific emission factors cover only 22% of ferro-alloy spend, leaving 78% on spend-based proxies.",
            ),
        ],
    },
    {
        "filename": "06_brsr_indian_ev_oem_esg_report_fy24.pdf",
        "title": "SEBI BRSR and Product Carbon Footprint Brief: Indian Two-Wheeler EV OEM (FY24)",
        "subtitle": "Corporate Climate & Mobility LCA Summary | FY 2023-24 Sustainability Report",
        "metadata_block": [
            "Domain: Corporate ESG / BRSR (2W EV Mobility)",
            "Functional Unit: 1 vehicle-km over 60,000 km service life (vkm)",
            "System Boundary: Well-to-Wheel use phase plus Cradle-to-Gate vehicle assembly",
            "Grid Factor: 0.716 kg CO2e/kWh (India national grid use phase; 0.358 kg CO2e/kWh assembly PPA)",
            "GWP Range: 0.041 - 0.058 kg CO2e/vkm",
            "Allocation Method: Cut-off approach for aluminum die-cast manufacturing scrap",
        ],
        "sections": [
            (
                "1. Vehicle Assembly and Battery Pack Carbon Footprint",
                "The OEM manufactured 142,000 electric two-wheelers equipped with 3.2 kWh LFP and NMC swappable battery "
                "packs. Final assembly plants procure 50% captive solar open-access power, lowering factory Scope 2 "
                "intensity to 0.358 kg CO2e/kWh. Cradle-to-gate vehicle manufacturing generates 1,180 kg CO2e per scooter, "
                "of which imported battery cells represent 47% and aluminum die-cast chassis parts represent 23%. "
                "Manufacturing scrap aluminum uses the cut-off approach with zero downstream recycling credit.",
            ),
            (
                "2. Use-Phase Electricity Emissions and ICE Comparison",
                "Over a 60,000 km commercial delivery lifecycle at 34 Wh/km wall-to-wheel consumption under the Indian "
                "national grid (0.716 kg CO2e/kWh), use-phase electricity emits 0.024 kg CO2e/vkm. Combined cradle-to-grave "
                "product carbon footprint equals 0.041 to 0.058 kg CO2e/vkm, representing a 54% reduction versus a "
                "comparable BS-VI 110cc petrol scooter (0.108 kg CO2e/vkm). Transitioning fleet swap stations to daytime "
                "rooftop solar PPAs further cuts lifecycle emissions to 0.029 kg CO2e/vkm.",
            ),
            (
                "3. Documented Methodology and Data Gaps",
                "Data Gap: Cell-level cathode precursor emissions rely on tier-1 supplier declarations without third-party ISO 14067 verification. "
                "Data Gap: Real-world Indian urban stop-and-go charging losses (12-18%) are approximated using laboratory ARAI drive profiles. "
                "Data Gap: Second-life stationary storage battery reuse credits are unquantified due to lack of standardized SoH transfer rules.",
            ),
        ],
    },
]


def _render_pdf(doc_spec: Dict[str, object], output_path: Path) -> None:
    pdf = pymupdf.open()
    page = pdf.new_page(width=595, height=842)
    margin = 48
    y = 52
    width = 595 - 2 * margin

    def ensure_space(needed: float) -> None:
        nonlocal page, y
        if y + needed > 790:
            page = pdf.new_page(width=595, height=842)
            y = 52

    title = str(doc_spec["title"])
    subtitle = str(doc_spec["subtitle"])

    title_rect = pymupdf.Rect(margin, y, margin + width, y + 48)
    page.insert_textbox(title_rect, title, fontsize=14, fontname="helv", color=(0.08, 0.16, 0.28))
    y += 42

    page.insert_text((margin, y), subtitle, fontsize=9.5, fontname="helv", color=(0.35, 0.40, 0.46))
    y += 14
    page.draw_line((margin, y), (margin + width, y), color=(0.20, 0.38, 0.55), width=1.0)
    y += 16

    page.insert_text((margin, y), "METHODOLOGY PROFILE", fontsize=10, fontname="hebo", color=(0.10, 0.25, 0.40))
    y += 14

    for line in doc_spec["metadata_block"]:  # type: ignore[union-attr]
        ensure_space(18)
        rect = pymupdf.Rect(margin + 6, y, margin + width - 6, y + 26)
        rc = page.insert_textbox(rect, str(line), fontsize=9.5, fontname="helv", color=(0.12, 0.12, 0.12))
        y += 15 if rc >= 0 else 24

    y += 10
    for heading, body in doc_spec["sections"]:  # type: ignore[union-attr]
        ensure_space(110)
        page.insert_text((margin, y), str(heading), fontsize=11, fontname="hebo", color=(0.08, 0.20, 0.34))
        y += 14
        rect = pymupdf.Rect(margin, y, margin + width, y + 170)
        page.insert_textbox(rect, str(body), fontsize=9.8, fontname="helv", color=(0.12, 0.12, 0.12))
        approx_lines = max(3, int(len(str(body)) / 86) + 2)
        y += approx_lines * 13.5 + 12

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.save(output_path)
    pdf.close()


def build_sample_corpus(output_dir: Path) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []
    for spec in SAMPLE_DOCUMENTS:
        target = output_dir / str(spec["filename"])
        _render_pdf(spec, target)
        generated.append(target)
    return generated


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1] / "data" / "sample_pdfs"
    paths = build_sample_corpus(base)
    print(f"Generated {len(paths)} sample PDF briefs in {base}")
