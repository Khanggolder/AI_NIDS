from pathlib import Path

import numpy as np
import pandas as pd


# Đường dẫn tới thư mục chứa các file CSV
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "CICIDS2017"
REPORT_DIR = PROJECT_ROOT / "reports"

# CICIDS2017 thường có khoảng trắng ở tên cột Label
LABEL_COLUMN = "Label"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Xóa khoảng trắng thừa ở đầu và cuối tên cột.
    Ví dụ: ' Label' trở thành 'Label'.
    """
    df.columns = df.columns.str.strip()
    return df


def analyze_csv(csv_path: Path) -> dict:
    """
    Đọc và thống kê một file CSV.
    Không ghép toàn bộ dataset để tránh sử dụng quá nhiều RAM.
    """
    print("\n" + "=" * 90)
    print(f"Đang kiểm tra: {csv_path.name}")

    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin-1", low_memory=False)

    df = normalize_columns(df)

    rows, columns = df.shape
    missing_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    numeric_df = df.select_dtypes(include=[np.number])

    if not numeric_df.empty:
        positive_infinity = int(np.isposinf(numeric_df).sum().sum())
        negative_infinity = int(np.isneginf(numeric_df).sum().sum())
    else:
        positive_infinity = 0
        negative_infinity = 0

    memory_mb = df.memory_usage(deep=True).sum() / (1024**2)

    print(f"Số dòng: {rows:,}")
    print(f"Số cột: {columns}")
    print(f"Giá trị thiếu: {missing_values:,}")
    print(f"Dòng trùng lặp: {duplicate_rows:,}")
    print(f"Giá trị +inf: {positive_infinity:,}")
    print(f"Giá trị -inf: {negative_infinity:,}")
    print(f"RAM sử dụng khi đọc: {memory_mb:.2f} MB")

    labels = {}

    if LABEL_COLUMN in df.columns:
        cleaned_labels = df[LABEL_COLUMN].astype(str).str.strip()
        labels = cleaned_labels.value_counts(dropna=False).to_dict()

        print("\nPhân bố nhãn:")

        for label, count in labels.items():
            percentage = count / rows * 100 if rows > 0 else 0
            print(f"  {label}: {count:,} ({percentage:.2f}%)")
    else:
        print("\nCẢNH BÁO: Không tìm thấy cột Label.")
        print("Các cột cuối của file:")
        print(df.columns[-10:].tolist())

    return {
        "file_name": csv_path.name,
        "rows": rows,
        "columns": columns,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "positive_infinity": positive_infinity,
        "negative_infinity": negative_infinity,
        "memory_mb": round(memory_mb, 2),
        "label_count": len(labels),
        "labels": str(labels),
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục dữ liệu: {DATA_DIR}\n"
            "Hãy tạo thư mục data/raw/CICIDS2017 và chép file CSV vào đó."
        )

    csv_files = sorted(DATA_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"Không tìm thấy file CSV trong thư mục: {DATA_DIR}"
        )

    print(f"Tìm thấy {len(csv_files)} file CSV.")
    print(f"Thư mục dữ liệu: {DATA_DIR}")

    summaries = []

    for csv_path in csv_files:
        try:
            summary = analyze_csv(csv_path)
            summaries.append(summary)
        except Exception as error:
            print(f"\nLỖI khi đọc {csv_path.name}: {error}")

    if not summaries:
        raise RuntimeError("Không có file CSV nào được kiểm tra thành công.")

    summary_df = pd.DataFrame(summaries)

    output_path = REPORT_DIR / "dataset_audit_summary.csv"
    summary_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 90)
    print("TỔNG KẾT")

    print(f"Tổng số file kiểm tra thành công: {len(summary_df)}")
    print(f"Tổng số dòng: {summary_df['rows'].sum():,}")
    print(f"Tổng số giá trị thiếu: {summary_df['missing_values'].sum():,}")
    print(f"Tổng số dòng trùng: {summary_df['duplicate_rows'].sum():,}")
    print(
        "Tổng số giá trị vô hạn: "
        f"{summary_df['positive_infinity'].sum() + summary_df['negative_infinity'].sum():,}"
    )

    print(f"\nĐã lưu báo cáo tại: {output_path}")


if __name__ == "__main__":
    main()