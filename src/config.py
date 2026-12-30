"""Paths, source URLs, field names and pre-registered constants (see docs/design.md)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
TAB = RESULTS / "tables"

# Banco Central do Brasil - Consórcios, Banco de dados, "Dados Consolidados" (monthly zips)
PAGE_URL = "https://www.bcb.gov.br/fis/consorcios/port/consorcio_banco_de_dados.asp?frame=1"
ZIP_URL = "https://www.bcb.gov.br/Fis/Consorcios/Port/BD/{yyyymm}Consorcios.zip"
FIRST_MONTH = (2015, 1)
LAST_MONTH = (2026, 5)          # latest month listed on the access date
ACCESS_DATE = "2026-12-30"

# columns of AAAAMMSegmentos_Consolidados.csv, in file order -> short names
FIELDS = {
    "#Nome_da_Administradora": "name",
    "CNPJ_da_Administradora": "cnpj",
    "Data_base": "date",
    "Código_do_segmento": "seg",
    "Taxa_de_administração": "fee",
    "Quantidade_de_grupos_ativos": "groups",
    "Quantidade_de_grupos_constituídos_no_mês": "groups_new",
    "Quantidade_de_grupos_encerrados_no_mês": "groups_closed",
    "Quantidade_de_cotas_comercializadas_no_mês": "sold",
    "Quantidade_de_cotas_excluídas_a_comercializar": "excl_to_sell",
    "Quantidade_acumulada_de_cotas_ativas_contempladas": "contemp",
    "Quantidade_de_cotas_ativas_não_contempladas": "noncontemp",
    "Quantidade_de_cotas_ativas_contempladas_no_mês": "contemp_m",
    "Quantidade_de_cotas_ativas_em_dia": "current",
    "Quantidade_de_cotas_ativas_contempladas_inadimplentes": "contemp_def",
    "Quantidade_de_cotas_ativas_não_contempladas_inadimplentes": "noncontemp_def",
    "Quantidade_de_cotas_excluídas": "excluded",
    "Quantidade_de_cotas_ativas_quitadas": "paid",
    "Quantidade_de_cotas_ativas_com_crédito_pendente_de_utilização": "credit_pending",
}
COUNT_COLS = [v for v in FIELDS.values() if v not in ("name", "cnpj", "date", "seg", "fee")]

SEGMENTS = {
    1: "Real estate",
    2: "Heavy vehicles & machinery",
    3: "Cars & light vehicles",
    4: "Motorcycles",
    5: "Other durable goods",
    6: "Travel services",
}
SEGMENTS_PT = {1: "Imóveis", 2: "Veículos pesados e máquinas", 3: "Automóveis", 4: "Motocicletas",
               5: "Outros bens duráveis", 6: "Serviços turísticos"}

# pre-registered design constants
MIN_CONTEMP = 100
HORIZONS = (1, 4)
TEST_FIRST, TEST_LAST = "2025Q2", "2026Q1"        # target quarters in the test set
CV_YEARS = (2021, 2022, 2023, 2024)               # validation years (target quarters)
FORECAST_FROM = "2026Q1"                          # features for the 2026Q2 ranking
SEED = 0
N_BOOT = 1000

FEATURES = ["dr_c", "dr_c_l1", "dr_c_l4", "dr_nc", "excl_rate", "log_active", "growth_yoy",
            "sales_rate", "contemp_rate_q", "contemp_share", "paid_share", "pending_share", "fee",
            "log_quotas_per_group", "adm_hhi", "mkt_share", "seg_dr_c"]

FEATURE_PT = {
    "dr_c": "Inadimplência contemplados (t)",
    "dr_c_l1": "Inadimplência contemplados (t−1)",
    "dr_c_l4": "Inadimplência contemplados (t−4)",
    "dr_nc": "Inadimplência não contemplados",
    "excl_rate": "Taxa de exclusão",
    "log_active": "Tamanho (log cotas ativas)",
    "growth_yoy": "Crescimento anual das cotas",
    "sales_rate": "Vendas no trimestre / ativas",
    "contemp_rate_q": "Contemplações no trimestre / ativas",
    "contemp_share": "Parcela contemplada",
    "paid_share": "Parcela quitada",
    "pending_share": "Crédito pendente / contempladas",
    "fee": "Taxa de administração",
    "log_quotas_per_group": "Cotas por grupo (log)",
    "adm_hhi": "Concentração da administradora (HHI)",
    "mkt_share": "Participação no segmento",
    "seg_dr_c": "Inadimplência do segmento",
    "seg": "Segmento",
}


def months():
    y, m = FIRST_MONTH
    out = []
    while (y, m) <= LAST_MONTH:
        out.append(f"{y}{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out
