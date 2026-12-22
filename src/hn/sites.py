# Copyright 2026 Shravan Balaji and Joshua Zhao
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Primary-site registry for the ten head and neck PUF files.

NCDB releases the PUF per primary site. Each .dat file shares the same 344-column
fixed-width layout, so the only thing that varies is which ICD-O-3 topography codes
appear in it and which site-specific surgery codes mean "definitive resection".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from salivary.config import DATA_DIR


@dataclass(frozen=True)
class Site:
    """One PUF file and the site group it maps to."""

    key: str
    filename: str
    label: str
    group: str  # coarse anatomic grouping used as a model feature


SITES: tuple[Site, ...] = (
    Site("tongue", "NCDBPUF_Tongue.0.2024.0.dat", "Tongue", "oral_cavity"),
    Site("gum_other_mouth", "NCDBPUF_GumOtMth.0.2024.0.dat", "Gum and other mouth", "oral_cavity"),
    Site("mouth_floor", "NCDBPUF_MouthFlr.0.2024.0.dat", "Floor of mouth", "oral_cavity"),
    Site("lip", "NCDBPUF_Lip.0.2024.0.dat", "Lip", "lip"),
    Site("tonsil", "NCDBPUF_Tonsil.0.2024.0.dat", "Tonsil", "oropharynx"),
    Site("oropharynx", "NCDBPUF_Orophary.0.2024.0.dat", "Oropharynx", "oropharynx"),
    Site("nasopharynx", "NCDBPUF_Nasophar.0.2024.0.dat", "Nasopharynx", "nasopharynx"),
    Site("hypopharynx", "NCDBPUF_Hypophar.0.2024.0.dat", "Hypopharynx", "hypopharynx"),
    Site("pharynx_other", "NCDBPUF_Pharynx.0.2024.0.dat", "Other oral cavity and pharynx", "pharynx_other"),
    Site("salivary", "NCDBPUF_SalivGld.0.2024.0.dat", "Major salivary gland", "salivary"),
)

SITES_BY_KEY = {s.key: s for s in SITES}


def site_path(site: Site, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / site.filename


# --------------------------------------------------------------------------
# Histology registry — top 15 by *surgical* volume across the ten files
# --------------------------------------------------------------------------
#
# Ranked on cases with definitive surgery, not on cases diagnosed. The two orders
# differ substantially: HPV-positive SCC (8085) is 6th by diagnosis (42,685) and
# only 5,704 resected because that disease is treated with chemoradiation, while
# mucoepidermoid (8430) moves from 7th by diagnosis to 3rd by surgery.

@dataclass(frozen=True)
class Histology:
    code: str
    label: str
    family: str  # "squamous" or "non_squamous"
    rank: int
    n_surgical: int = field(default=0, compare=False)


TOP15_HISTOLOGIES: tuple[Histology, ...] = (
    Histology("8070", "SCC, NOS", "squamous", 1, 133_473),
    Histology("8071", "SCC, keratinizing", "squamous", 2, 44_377),
    Histology("8430", "Mucoepidermoid carcinoma", "non_squamous", 3, 13_419),
    Histology("8072", "SCC, non-keratinizing", "squamous", 4, 10_449),
    Histology("8200", "Adenoid cystic carcinoma", "non_squamous", 5, 6_254),
    Histology("8085", "SCC, HPV-positive", "squamous", 6, 5_704),
    Histology("8550", "Acinic cell carcinoma", "non_squamous", 7, 5_563),
    Histology("8083", "Basaloid SCC", "squamous", 8, 3_728),
    Histology("8140", "Adenocarcinoma, NOS", "non_squamous", 9, 3_665),
    Histology("8051", "Verrucous carcinoma", "squamous", 10, 2_655),
    Histology("8010", "Carcinoma, NOS", "non_squamous", 11, 2_575),
    Histology("8500", "Salivary duct carcinoma", "non_squamous", 12, 2_380),
    Histology("8941", "Carcinoma ex pleomorphic adenoma", "non_squamous", 13, 1_653),
    Histology("8525", "Polymorphous adenocarcinoma", "non_squamous", 14, 1_533),
    Histology("8074", "Spindle cell SCC", "squamous", 15, 1_334),
)

HISTOLOGY_BY_CODE = {h.code: h for h in TOP15_HISTOLOGIES}
TOP15_CODES = frozenset(HISTOLOGY_BY_CODE)
SQUAMOUS_CODES = frozenset(h.code for h in TOP15_HISTOLOGIES if h.family == "squamous")
NON_SQUAMOUS_CODES = TOP15_CODES - SQUAMOUS_CODES

# The two largest squamous codes, used as the homogeneous arm of the 2x2 design.
SCC_CORE_CODES = frozenset({"8070", "8071"})


# --------------------------------------------------------------------------
# Extended ICD-O-3 registry — every histology with enough surgical volume to
# carry its own model level
# --------------------------------------------------------------------------
#
# The top-15 registry above is a *reporting* list: it names the histologies the
# per-histology arms fit separately. This second registry serves the pooled arm,
# where the question is not "which histologies deserve their own model" but
# "which deserve their own coefficient". The threshold is volume-based, not
# curated — every code clearing POOLED_MIN_N in the all-histology cohort gets a
# level, and the tail collapses to a single `Other`.
#
# Labels are ICD-O-3 morphology terms, with two head-and-neck-specific readings:
# 8500 is salivary duct carcinoma here (the ICD-O term "invasive carcinoma of no
# special type" is the breast reading), and 8502 is secretory (mammary analogue)
# carcinoma.

POOLED_MIN_N = 100
OTHER_LABEL = "Other (rare histology)"
OTHER_FAMILY = "other"

# code -> (label, family). Family is the same squamous / non_squamous split the
# top-15 registry uses. The sarcomatoid codes (8032, 8033) and adenosquamous
# (8560) are assigned to squamous: at these sites they are squamous variants,
# and 8074 (spindle cell SCC) is already filed that way above.
EXTENDED_HISTOLOGIES: dict[str, tuple[str, str]] = {
    "8000": ("Neoplasm, malignant", "non_squamous"),
    "8010": ("Carcinoma, NOS", "non_squamous"),
    "8012": ("Large cell carcinoma, NOS", "non_squamous"),
    "8020": ("Carcinoma, undifferentiated, NOS", "non_squamous"),
    "8022": ("Pleomorphic carcinoma", "non_squamous"),
    "8032": ("Spindle cell carcinoma, NOS", "squamous"),
    "8033": ("Pseudosarcomatous carcinoma", "squamous"),
    "8041": ("Small cell carcinoma, NOS", "non_squamous"),
    "8051": ("Verrucous carcinoma", "squamous"),
    "8052": ("Papillary SCC", "squamous"),
    "8070": ("SCC, NOS", "squamous"),
    "8071": ("SCC, keratinizing", "squamous"),
    "8072": ("SCC, non-keratinizing", "squamous"),
    "8073": ("SCC, small cell, non-keratinizing", "squamous"),
    "8074": ("Spindle cell SCC", "squamous"),
    "8075": ("Adenoid (acantholytic) SCC", "squamous"),
    "8076": ("SCC, microinvasive", "squamous"),
    "8082": ("Lymphoepithelial carcinoma", "squamous"),
    "8083": ("Basaloid SCC", "squamous"),
    "8085": ("SCC, HPV-positive", "squamous"),
    "8086": ("SCC, HPV-negative", "squamous"),
    "8090": ("Basal cell carcinoma, NOS", "non_squamous"),
    "8140": ("Adenocarcinoma, NOS", "non_squamous"),
    "8147": ("Basal cell adenocarcinoma", "non_squamous"),
    "8200": ("Adenoid cystic carcinoma", "non_squamous"),
    "8246": ("Neuroendocrine carcinoma, NOS", "non_squamous"),
    "8247": ("Merkel cell carcinoma", "non_squamous"),
    "8290": ("Oncocytic carcinoma", "non_squamous"),
    "8310": ("Clear cell adenocarcinoma, NOS", "non_squamous"),
    "8430": ("Mucoepidermoid carcinoma", "non_squamous"),
    "8440": ("Cystadenocarcinoma, NOS", "non_squamous"),
    "8480": ("Mucinous adenocarcinoma", "non_squamous"),
    "8500": ("Salivary duct carcinoma", "non_squamous"),
    "8502": ("Secretory carcinoma", "non_squamous"),
    "8525": ("Polymorphous adenocarcinoma", "non_squamous"),
    "8550": ("Acinic cell carcinoma", "non_squamous"),
    "8560": ("Adenosquamous carcinoma", "squamous"),
    "8562": ("Epithelial-myoepithelial carcinoma", "non_squamous"),
    "8720": ("Melanoma, NOS", "non_squamous"),
    "8940": ("Mixed tumor, malignant, NOS", "non_squamous"),
    "8941": ("Carcinoma ex pleomorphic adenoma", "non_squamous"),
    "8980": ("Carcinosarcoma, NOS", "non_squamous"),
    "8982": ("Myoepithelial carcinoma", "non_squamous"),
}
