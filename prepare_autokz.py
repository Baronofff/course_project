from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RUSSIAN_MONTHS = {
    "январь": 1, "февраль": 2, "март": 3, "апрель": 4,
    "май": 5, "июнь": 6, "июль": 7, "август": 8,
    "сентябрь": 9, "октябрь": 10, "ноябрь": 11, "декабрь": 12,
}

COUNTRY_MAP = {
    "Республика Казахстан": "KAZ", "Российская Федерация": "RUS",
    "Япония": "JPN", "Турция": "TUR", "Таиланд": "THA",
    "США": "USA", "Германия": "DEU", "UK": "GBR",
    "Китай": "CHN", "Узбекистан": "UZB", "Австрия": "AUT",
    "Швеция": "SWE", "Корея": "KOR", "Нидерланды": "NLD",
    "Испания": "ESP", "Бельгия": "BEL", "Польша": "POL",
    "Венгрия": "HUN", "Белоруссия": "BLR",
}

COMPANY_FIXES = {
    "Mercur Autos": "Mercur Auto",
    "Autokapital": "Автокапитал",
    "MMC RUS": "ММС Рус",
    "Caspian Motors": "Каспиан Моторс",
    "Hino Motors": "Хино Моторс Казахстан",
    "Ravon Motors Kazakstan": "Равон Моторс Казахстан",
}

COLUMNS_TO_DROP = [
    "Модификация", "Сегмент", "Наименование дилерского центра",
    "Тип клиента", "Форма расчета", "Сегментация Eng",
    "Локализация производства",
]

COLUMN_RENAMING = {
    "Год": "sale_year", "Месяц": "sale_month",
    "Компания": "company", "Бренд": "brand", "Модель": "model",
    "Год выпуска": "model_year", "Страна-производитель": "country_code",
    "Вид топлива": "fuel_type", "Объём двиг, л,": "engine_volume_l",
    "Коробка передач": "transmission_type", "Тип привода": "drive_type",
    "Регион": "region", "Количество": "quantity",
    "Цена, USD": "unit_price_usd", "Продажа, USD": "sales_usd",
    "Область": "region_area", "Сегментация 2013": "segment_2013",
    "Класс 2013": "vehicle_class_2013",
}

CATEGORY_FIELDS = [
    "fuel_type", "transmission_type", "drive_type",
    "segment_2013", "vehicle_class_2013",
]

FINAL_COLUMN_ORDER = [
    "sale_date", "company", "dealer_group", "brand", "model",
    "model_year", "country_code", "fuel_type", "engine_volume_l",
    "transmission_type", "drive_type", "region", "region_area",
    "segment_2013", "vehicle_class_2013", "quantity",
    "unit_price_usd", "sales_usd",
]

def normalize_string(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else np.nan


def apply_title_case(series: pd.Series) -> pd.Series:
    out = series.map(lambda x: x.title() if isinstance(x, str) else x)
    return out.str.replace(r"^Г\.", "Г. ", regex=True)


def encode_fuel(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    key = str(value).strip().lower().replace("ё", "е")
    if key in {"бензин", "бензиновый", "бензин аи"}:
        return "F"
    if key in {"дизель", "дизельное топливо", "дизельный"}:
        return "D"
    if key in {"электро", "электричество", "электрический", "electric"}:
        return "E"
    if key in {"гибрид", "hybrid", "гибридный"}:
        return "HYB"
    return np.nan


def encode_drive(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    key = str(value).strip().lower().replace("ё", "е")
    key = re.sub(r"\s+", "", key).replace("х", "x")
    if key in {"4wd", "awd", "полный", "quattro", "4motion", "4x4"}:
        return "4WD"
    if key in {"2wd", "4x2", "4x2.2"}:
        return "2WD"
    if key in {"ff", "fwd", "передний", "передний(ff)"}:
        return "FWD"
    if key in {"rwd", "задний"}:
        return "RWD"
    return np.nan


def encode_transmission(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    raw = str(value).strip().upper().replace("Ё", "Е")
    if "МЕХ" in raw:
        return "Механика"
    if "РЕДУКТОР" in raw:
        return "Автомат"
    compact = re.sub(r"\s+", "", raw)
    compact = compact.translate(str.maketrans(
        {"А": "A", "Т": "T", "М": "M", "К": "K", "П": "P"}
    ))
    auto_markers = (
        "AKP", "CVT", "ВАРИАТОР", "DSG", "DCT", "PDK",
        "TIPTRONIC", "STEPTRONIC", "TRONIC", "REDUKTOR",
        "РЕДУКТОР", "A/T", "AT", "POWERSHIFT",
    )
    if any(m in compact for m in auto_markers) or "АВТОМАТ" in compact:
        return "Автомат"
    if any(m in compact for m in ("МЕХАНИКА", "MT", "M/T")):
        return "Механика"
    return np.nan


def extract_engine_liters(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower().replace(",", ".")
    text = text.replace("л.", "").replace("l.", "").strip()
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return np.nan
    number = float(match.group())
    if number <= 0 or number > 20:
        return np.nan
    return round(number, 1)


def clean_auto_sales_data(input_path: Path) -> tuple[pd.DataFrame, dict]:
    report: dict[str, Any] = {}

    source_df = pd.read_csv(
        input_path,
        sep=";",
        decimal=",",
        low_memory=False,
    )
    report["rows_read"] = int(len(source_df))

    for column in source_df.columns:
        source_df[column] = source_df[column].map(normalize_string)

    empty_rows = int(source_df.isna().all(axis=1).sum())
    source_df = source_df.dropna(how="all").copy()
    report["fully_empty_rows_removed"] = empty_rows

    duplicate_count = int(source_df.duplicated().sum())
    source_df = source_df.drop_duplicates().copy()
    report["exact_duplicate_rows_removed"] = duplicate_count
    report["rows_after_exact_deduplication"] = int(len(source_df))

    dealer_raw = source_df["Наименование дилерского центра"].copy()
    company_norm = source_df["Компания"].replace(COMPANY_FIXES)

    dealer_group = dealer_raw.copy()
    mercur_branch = dealer_raw.astype("string").str.fullmatch(
        r"(?i)(?:Меркур Авто|Mercur Autos?|Mercur Auto (?:Алматы|Астана|Атырау))",
        na=False,
    )
    dealer_group.loc[mercur_branch] = "Mercur Auto"

    porsche_almaty = (
        dealer_raw.astype("string").str.fullmatch(
            r"(?i)Porsche Centre Almaty", na=False
        )
        & company_norm.isin(["Mercur Auto"])
    )
    dealer_group.loc[porsche_almaty] = "Mercur Auto"

    source_df["dealer_group"] = dealer_group
    report["mercur_dealer_rows_mapped"] = int((dealer_group == "Mercur Auto").sum())

    drop_now = [c for c in COLUMNS_TO_DROP if c in source_df.columns]
    source_df = source_df.drop(columns=drop_now)
    report["dropped_columns"] = drop_now

    missing_expected = [c for c in COLUMN_RENAMING if c not in source_df.columns]
    if missing_expected:
        raise ValueError(f"В исходном файле нет ожидаемых столбцов: {missing_expected}")

    df = source_df.rename(columns=COLUMN_RENAMING).copy()
    df["company"] = df["company"].replace(COMPANY_FIXES)

    renault_shifted = (
        df["brand"].eq("Renault")
        & df["model"].isin(["Duster", "Sandero"])
        & df["fuel_type"].astype("string").str.fullmatch(
            r"\s*(?:2|1[,.]6)\s*", na=False
        )
    )
    shifted_liters = df.loc[renault_shifted, "fuel_type"].astype(str).str.replace(
        ",", ".", regex=False
    )
    original_gearbox = df.loc[renault_shifted, "engine_volume_l"].astype("string").copy()

    df.loc[renault_shifted, "engine_volume_l"] = shifted_liters.to_numpy()
    df.loc[renault_shifted, "fuel_type"] = "Бензин"

    gearbox_upper = original_gearbox.str.upper()
    valid_gearbox = gearbox_upper.isin(["AT", "MT", "АT", "МТ"])
    shift_idx = renault_shifted[renault_shifted].index[valid_gearbox]
    if len(shift_idx):
        df.loc[shift_idx, "transmission_type"] = gearbox_upper.loc[shift_idx].to_numpy()

    df["fuel_type"] = df["fuel_type"].map(encode_fuel)

    non_liters = df["engine_volume_l"].astype("string").str.contains(
        r"Л\.С|KWH|КВТ", case=False, na=False
    )
    report["non_displacement_engine_values_set_missing"] = int(non_liters.sum())
    df["engine_volume_l"] = df["engine_volume_l"].map(extract_engine_liters)

    niva_wrong = (
        df["brand"].eq("Chevrolet")
        & df["model"].eq("Niva")
        & df["engine_volume_l"].notna()
        & df["engine_volume_l"].ne(1.7)
    )
    df.loc[niva_wrong, "engine_volume_l"] = 1.7
    report["chevrolet_niva_engine_values_fixed"] = int(niva_wrong.sum())
    report["engine_volume_missing_after_cleaning"] = int(
        df["engine_volume_l"].isna().sum()
    )

    df["transmission_type"] = df["transmission_type"].map(encode_transmission)
    df["drive_type"] = df["drive_type"].map(encode_drive)

    df["country_code"] = df["country_code"].map(COUNTRY_MAP)
    report["unmapped_country_rows"] = int(df["country_code"].isna().sum())

    df["model_year"] = pd.to_numeric(
        df["model_year"].astype("string").str.replace(" ", "", regex=False),
        errors="coerce",
    ).astype("Int64")

    month_num = df["sale_month"].astype("string").str.strip().str.lower().map(
        RUSSIAN_MONTHS
    )
    if month_num.isna().any():
        bad = sorted(df.loc[month_num.isna(), "sale_month"].dropna().unique().tolist())
        raise ValueError(f"Не распознаны месяцы: {bad}")

    year_ser = pd.to_numeric(df["sale_year"], errors="coerce")
    first_day = pd.to_datetime(
        {"year": year_ser, "month": month_num, "day": 1},
        errors="coerce",
    )
    df["sale_date"] = first_day + pd.offsets.MonthEnd(0)
    df = df.drop(columns=["sale_year", "sale_month"])

    df["region"] = apply_title_case(df["region"])
    df["region_area"] = apply_title_case(df["region_area"])

    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    zero_sales_missing_qty = df["quantity"].isna() & df["sales_usd"].eq(0)
    df.loc[zero_sales_missing_qty, "quantity"] = 0
    report["missing_quantity_filled_with_zero"] = int(zero_sales_missing_qty.sum())
    df["quantity"] = df["quantity"].round().astype("Int64")

    df["unit_price_usd"] = pd.to_numeric(df["unit_price_usd"], errors="coerce")
    df["sales_usd"] = pd.to_numeric(df["sales_usd"], errors="coerce")

    for col in CATEGORY_FIELDS:
        df[col] = df[col].astype("category")

    df = df[FINAL_COLUMN_ORDER].reset_index(drop=True)

    assert not df["sale_date"].isna().any(), "В sale_date остались пропуски"
    assert not df["country_code"].isna().any(), "Не все страны получили ALPHA-3"
    assert df["sale_date"].dt.is_month_end.all(), "Дата должна быть последним днём месяца"

    assert set(df["fuel_type"].dropna().astype(str).unique()).issubset(
        {"F", "D", "E", "HYB"}
    ), "Неожиданные категории топлива"
    assert set(df["transmission_type"].dropna().astype(str).unique()).issubset(
        {"Автомат", "Механика"}
    ), "Нецелевые категории трансмиссии"
    assert set(df["drive_type"].dropna().astype(str).unique()).issubset(
        {"4WD", "2WD", "FWD", "RWD"}
    ), "Неунифицированные категории привода"

    price_gap = (
        df["sales_usd"] - df["unit_price_usd"] * df["quantity"].astype(float)
    ).abs()
    report["max_abs_sales_price_quantity_error"] = float(
        price_gap.max(skipna=True)
    )
    assert price_gap.dropna().le(0.011).all(), (
        "Продажа не равна цене × количество"
    )

    report["rows_final"] = int(len(df))
    report["columns_final"] = int(df.shape[1])
    report["missing_values_final"] = {
        col: int(n) for col, n in df.isna().sum().items() if n > 0
    }
    report["quantity_sum_net"] = int(df["quantity"].sum())
    report["sales_usd_net"] = float(df["sales_usd"].sum())

    return df, report


def main() -> None:
    input_path = Path("autokz2019.csv")
    output_path = Path("autokz2019_prepared.csv")
    log_path = Path("cleaning_report.json")

    if not input_path.exists():
        raise FileNotFoundError(
            f"Не найден {input_path.resolve()}. Положите autokz2019.csv рядом со скриптом."
        )

    cleaned, report = clean_auto_sales_data(input_path)

    cleaned.to_csv(
        output_path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d"
    )
    log_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Очищенный CSV: {output_path.resolve()}")
    print(f"Журнал очистки: {log_path.resolve()}")
    print(f"Строк: {report['rows_read']} → {report['rows_final']}")
    print(f"Удалено дубликатов: {report['exact_duplicate_rows_removed']}")
    print(f"Чистый объём продаж, шт.: {report['quantity_sum_net']}")


if __name__ == "__main__":
    main()