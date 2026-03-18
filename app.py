import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from openai import OpenAI

st.set_page_config(
    page_title="글로벌 B2B 제품 소개서 다국어 자동 번역기",
    layout="wide",
)

st.title("글로벌 B2B 제품 소개서 다국어 자동 번역기")
st.caption(
    "CSV 또는 엑셀 파일을 업로드하면 `한국어소개`와 `주요스펙`을 각 행의 **번역필요언어**에 맞춰 현지화합니다."
)


REQUIRED_COLUMNS = ["제품명", "한국어소개", "주요스펙"]

# 번역필요언어 컬럼 값 파싱용: 한글 표기 → JSON 키
LANGUAGE_MAPPING: dict[str, str] = {
    "영어": "english",
    "일어": "japanese",
    "일본어": "japanese",
    "중국어": "chinese",
    "스페인어": "spanish",
    "아랍어": "arabic",
    "프랑스어": "french",
    "독일어": "german",
    "포르투갈어": "portuguese",
    "베트남어": "vietnamese",
    "인도네시아어": "indonesian",
    "태국어": "thai",
    "러시아어": "russian",
    "힌디어": "hindi",
}
LANGUAGE_DISPLAY_NAMES: dict[str, str] = {
    "english": "영어",
    "japanese": "일본어",
    "chinese": "중국어(간체)",
    "spanish": "스페인어",
    "arabic": "아랍어",
    "french": "프랑스어",
    "german": "독일어",
    "portuguese": "포르투갈어",
    "vietnamese": "베트남어",
    "indonesian": "인도네시아어",
    "thai": "태국어",
    "russian": "러시아어",
    "hindi": "힌디어",
}
DEFAULT_TARGET_LANGUAGES = ["english", "chinese", "spanish"]


def parse_required_languages(raw: str) -> list[str]:
    """'번역필요언어' 셀 값(예: 영어+아랍어, 영어+독일어)을 언어 키 리스트로 변환. 정확히 같은 단어만 매칭(부분 문자열 제거)."""
    if not raw or not safe_text(raw):
        return DEFAULT_TARGET_LANGUAGES.copy()
    text = safe_text(raw).replace(" ", "")
    seen: set[str] = set()
    result: list[str] = []
    for part in text.replace("+", ",").split(","):
        part = part.strip()
        if not part:
            continue
        for kor, key in LANGUAGE_MAPPING.items():
            if part == kor:
                if key not in seen:
                    seen.add(key)
                    result.append(key)
                break
    return result if result else DEFAULT_TARGET_LANGUAGES.copy()


def safe_text(value: object) -> str:
    if value is None:
        return ""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return text


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized_df = df.copy()
    normalized_df.columns = [str(column).strip() for column in normalized_df.columns]
    return normalized_df


def find_header_row(raw_df: pd.DataFrame, required_columns: list[str], max_scan_rows: int = 15) -> int | None:
    scan_limit = min(len(raw_df), max_scan_rows)

    for row_index in range(scan_limit):
        row_values = [safe_text(value) for value in raw_df.iloc[row_index].tolist()]
        normalized_values = {value.strip() for value in row_values if value.strip()}

        if all(required_column in normalized_values for required_column in required_columns):
            return row_index

    return None


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    suffix = Path(uploaded_file.name).suffix.lower()
    raw_bytes = uploaded_file.getvalue()

    if suffix == ".csv":
        # 업로드된 CSV는 한국어 인코딩까지 고려해 순차적으로 읽어 봅니다.
        last_error: Exception | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
            try:
                raw_df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, header=None)
                break
            except Exception as exc:  # 인코딩/파싱 실패를 다음 후보로 넘깁니다.
                last_error = exc
        else:
            if last_error is not None:
                raise last_error
            raise ValueError("CSV 파일을 읽을 수 없습니다.")

    elif suffix in {".xlsx", ".xls"}:
        raw_df = pd.read_excel(io.BytesIO(raw_bytes), header=None)
    else:
        raise ValueError("CSV, XLSX, XLS 파일만 업로드할 수 있습니다.")

    header_row = find_header_row(raw_df, REQUIRED_COLUMNS)
    if header_row is None:
        raise ValueError(
            "헤더 행을 찾지 못했습니다. 파일 상단에 `제품명`, `한국어소개`, `주요스펙`이 들어 있는 행이 있는지 확인해 주세요."
        )

    header_values = raw_df.iloc[header_row].tolist()
    data_df = raw_df.iloc[header_row + 1 :].reset_index(drop=True)
    data_df.columns = [
        safe_text(value) if safe_text(value) else f"Unnamed: {column_index}"
        for column_index, value in enumerate(header_values)
    ]
    data_df = data_df.dropna(how="all").reset_index(drop=True)
    return data_df


def extract_json_object(text: str) -> dict[str, object]:
    cleaned = text.strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("모델 응답에서 JSON을 파싱할 수 없습니다.")


def build_user_prompt(product_name: str, intro: str, specs: str) -> str:
    return f"""
제품명: {product_name if product_name else "미입력"}

한국어소개:
{intro if intro else "미입력"}

주요스펙:
{specs if specs else "미입력"}
""".strip()


def build_system_prompt_for_languages(target_languages: list[str]) -> str:
    """요청한 언어만 번역하도록 시스템 프롬프트 생성."""
    lang_names = [LANGUAGE_DISPLAY_NAMES.get(lang, lang) for lang in target_languages]
    lang_list = ", ".join(lang_names)
    keys = ", ".join(f'"{lang}": "해당 언어 번역문"' for lang in target_languages)
    return f"""
당신은 글로벌 B2B 무역 전문가이자 전문 번역가입니다. 아래 한국어 제품 소개 및 스펙 내용을 {lang_list}로만 번역해 주세요.
단순 직역이 아니라, 각 국가의 기업 바이어가 읽었을 때 신뢰감을 주고 소싱하고 싶게 만드는 전문적인 'B2B 비즈니스 어투'로 현지화해야 합니다.

반드시 JSON만 반환하세요. 응답 형식은 아래와 같아야 합니다.
{{{keys}}}

규칙:
- 제품명, 한국어소개, 주요스펙의 맥락을 함께 반영하세요.
- 각 언어별 값은 한국어소개와 주요스펙을 하나의 자연스러운 B2B 소개문으로 통합해서 작성하세요.
- 숫자, 단위, 규격, 소재, 인증 정보는 정확하게 유지하세요.
- 과장된 마케팅 문구는 피하고, 전문적이고 신뢰감 있는 B2B 톤을 유지하세요.
- 설명 없이 JSON만 출력하세요.
""".strip()


def translate_row(
    client: OpenAI,
    model_name: str,
    product_name: str,
    intro: str,
    specs: str,
    target_languages: list[str],
) -> dict[str, str]:
    """지정한 언어로만 번역해 해당 키만 반환."""
    if not intro and not specs:
        return {lang: "" for lang in target_languages}

    system_prompt = build_system_prompt_for_languages(target_languages)
    response = client.chat.completions.create(
        model=model_name,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_user_prompt(product_name, intro, specs)},
        ],
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content or ""
    parsed = extract_json_object(content)
    return {lang: safe_text(parsed.get(lang, "")) for lang in target_languages}


def to_download_bytes(df: pd.DataFrame, output_format: str) -> tuple[bytes, str, str]:
    if output_format == "CSV":
        return df.to_csv(index=False).encode("utf-8-sig"), "text/csv", "translated_products.csv"

    buffer = io.BytesIO()
    df.to_excel(buffer, index=False)
    return (
        buffer.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "translated_products.xlsx",
    )


with st.sidebar:
    st.header("API 설정")
    api_key = st.text_input(
        "OpenAI API 키",
        value="",
        type="password",
        help="현재 세션에서만 사용되며 저장되지 않습니다.",
    )
    model_name = st.text_input("모델명", value="gpt-4o-mini")
    st.caption("API 키를 직접 입력해 사용합니다.")


uploaded_file = st.file_uploader("CSV 또는 엑셀 파일 업로드", type=["csv", "xlsx", "xls"])

if "translated_df" not in st.session_state:
    st.session_state.translated_df = None
if "source_file_name" not in st.session_state:
    st.session_state.source_file_name = ""
if "selection_table" not in st.session_state:
    st.session_state.selection_table = None

if uploaded_file is not None:
    if st.session_state.source_file_name != uploaded_file.name:
        st.session_state.translated_df = None
        st.session_state.source_file_name = uploaded_file.name
        st.session_state.selection_table = None

    try:
        source_df = normalize_columns(read_uploaded_file(uploaded_file))
    except Exception as exc:
        st.error(f"파일을 읽는 중 오류가 발생했습니다: {exc}")
        st.stop()

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in source_df.columns]
    if missing_columns:
        st.error(
            "필수 컬럼이 없습니다: "
            + ", ".join(f"`{column}`" for column in missing_columns)
            + ". 업로드 파일의 헤더를 확인해 주세요."
        )
        st.stop()

    if source_df.empty:
        st.warning("업로드된 파일에 번역할 데이터 행이 없습니다.")
        st.stop()

    if st.session_state.selection_table is None or len(st.session_state.selection_table) != len(source_df):
        selection_table = source_df.copy()
        selection_table.insert(0, "행번호", range(1, len(selection_table) + 1))
        selection_table.insert(1, "번역대상", True)
        st.session_state.selection_table = selection_table

    st.subheader("원본 데이터 전체 보기")
    st.info("아래 표에서 번역에서 제외할 행만 체크를 해제하세요. 체크된 행만 번역됩니다.")

    button_col1, button_col2 = st.columns(2)
    with button_col1:
        if st.button("전체 선택"):
            st.session_state.selection_table["번역대상"] = True
    with button_col2:
        if st.button("전체 해제"):
            st.session_state.selection_table["번역대상"] = False

    edited_selection_df = st.data_editor(
        st.session_state.selection_table,
        use_container_width=True,
        height=650,
        hide_index=True,
        num_rows="fixed",
        disabled=[column for column in st.session_state.selection_table.columns if column != "번역대상"],
        column_config={
            "번역대상": st.column_config.CheckboxColumn(
                "번역대상",
                help="체크된 행만 번역합니다.",
                default=True,
            )
        },
        key="selection_editor",
    )
    st.session_state.selection_table = edited_selection_df.copy()

    selected_row_indices = edited_selection_df.index[edited_selection_df["번역대상"]].tolist()
    st.caption(f"선택된 행 수: {len(selected_row_indices)} / {len(source_df)}개")
    if not selected_row_indices:
        st.warning("번역할 행이 하나도 선택되지 않았습니다. 체크박스를 다시 선택해 주세요.")

    if st.button("다국어 번역 시작", type="primary"):
        if not api_key.strip():
            st.warning("OpenAI API 키가 없습니다. 사이드바에 입력하거나 `.env` 파일에 `OPENAI_API_KEY`를 설정해 주세요.")
            st.stop()

        if not selected_row_indices:
            st.warning("번역할 행이 하나도 선택되지 않았습니다. 체크박스를 선택한 뒤 다시 시도해 주세요.")
            st.stop()

        selected_model = model_name.strip() or "gpt-4o-mini"
        client = OpenAI(api_key=api_key.strip())
        translated_df = source_df.copy()
        total_rows = len(selected_row_indices)
        progress_bar = st.progress(0)
        status_text = st.empty()
        error_messages: list[str] = []
        skipped_count = 0

        # 번역결과 컬럼이 없으면 추가
        if "번역결과" not in translated_df.columns:
            translated_df["번역결과"] = ""

        for selected_position, index in enumerate(selected_row_indices, start=1):
            row = translated_df.iloc[index]
            current_row = index + 1
            product_name = safe_text(row["제품명"])
            intro = safe_text(row["한국어소개"])
            specs = safe_text(row["주요스펙"])
            raw_lang = safe_text(row.get("번역필요언어", "")) if "번역필요언어" in row.index else ""
            target_languages = parse_required_languages(raw_lang)

            status_text.text(
                f"{selected_position}/{total_rows} 선택 행 번역 중... "
                f"(원본 {current_row}행, `{product_name if product_name else '미입력 제품'}` → {', '.join(LANGUAGE_DISPLAY_NAMES.get(l, l) for l in target_languages)})"
            )

            try:
                translation = translate_row(
                    client, selected_model, product_name, intro, specs, target_languages
                )
            except Exception as exc:
                error_messages.append(f"{current_row}행: {exc}")
                translation = {lang: "" for lang in target_languages}

            if not intro and not specs:
                skipped_count += 1

            parts: list[str] = []
            for lang in target_languages:
                name = LANGUAGE_DISPLAY_NAMES.get(lang, lang)
                text = translation.get(lang, "")
                if text:
                    parts.append(f"【{name}】\n{text}")
            translated_df.at[index, "번역결과"] = "\n\n".join(parts) if parts else ""

            progress_bar.progress(min(int(selected_position / total_rows * 100), 100))

        progress_bar.progress(100)

        status_text.success("번역이 완료되었습니다.")
        st.session_state.translated_df = translated_df

        if error_messages:
            with st.expander("번역 실패 상세"):
                st.write("행 단위로 실패한 항목만 표시합니다.")
                for message in error_messages:
                    st.write(f"- {message}")

        if skipped_count > 0:
            st.info(f"내용이 비어 있어 번역을 건너뛴 행 수: {skipped_count}개")

if st.session_state.translated_df is not None:
    st.subheader("번역 결과")
    df = st.session_state.translated_df
    translated_rows = df[df["번역결과"].notna() & (df["번역결과"].str.len() > 0)]

    for idx, row in translated_rows.iterrows():
        row_num = int(idx) + 1
        product_name = safe_text(row.get("제품명", ""))
        intro = safe_text(row.get("한국어소개", ""))
        specs = safe_text(row.get("주요스펙", ""))
        result_text = safe_text(row.get("번역결과", ""))

        with st.container():
            st.markdown(f"**행 {row_num} · {product_name or '(제품명 없음)'}**")
            st.markdown("**원문**")
            st.write(f"한국어소개:\n{intro}\n\n주요스펙:\n{specs}")
            st.markdown("**번역된 내용**")
            st.write(result_text)
            st.divider()

    output_format = st.radio("다운로드 형식", ["CSV", "Excel"], horizontal=True)
    file_bytes, mime_type, file_name = to_download_bytes(st.session_state.translated_df, output_format)

    st.download_button(
        label=f"{output_format}로 다운로드",
        data=file_bytes,
        file_name=file_name,
        mime=mime_type,
    )
else:
    st.info("파일을 업로드한 뒤 `다국어 번역 시작` 버튼을 눌러 주세요.")
