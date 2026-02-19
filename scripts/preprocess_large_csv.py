# scripts/preprocess_large_csv.py
import os
import re
import unicodedata
import argparse
import pandas as pd
from tqdm import tqdm
import csv

# -------------------------
# Tunable
CHUNK = 5000   # lower to 1000 if you experience memory spikes
# -------------------------

# Precompile regexes once for speed
RE_CONTROL = re.compile(r"[\x00-\x1F\x7F]")
RE_GARBAGE = re.compile(r"[•■□▪◆◇◦\*#%&+_=<>/\\\[\]\(\)\{\}@~\|]")
RE_MULTI_SPACE = re.compile(r"\s+")

def preprocess_text_row(text):
    # ensure string
    if not isinstance(text, str):
        text = str(text) if text is not None else ""

    # Unicode normalize
    text = unicodedata.normalize("NFC", text)

    # Remove control chars
    text = RE_CONTROL.sub(" ", text)

    # Strong dewrap: merge lines when appropriate
    lines = text.splitlines()
    if len(lines) > 1:
        merged = []
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if i < len(lines) - 1:
                nxt = lines[i+1].strip()
                # If next starts with lowercase or Sinhala letter, join
                if nxt and (nxt[0].islower() or '\u0D80' <= nxt[0] <= '\u0DFF'):
                    line = line + " " + nxt
                    i += 2
                    merged.append(line)
                    continue
            merged.append(line)
            i += 1
        text = " ".join(merged)
    else:
        text = lines[0].strip() if lines else ""

    # Remove garbage symbols and collapse whitespace
    text = RE_GARBAGE.sub(" ", text)
    text = RE_MULTI_SPACE.sub(" ", text).strip()

    return text

def process_large_csv(input_path, output_path, text_column, chunksize=CHUNK, to_parquet=False):
    # Remove output if already exists (avoid accidental append)
    if os.path.exists(output_path):
        print(f"Removing existing output file: {output_path}")
        os.remove(output_path)

    write_header = True
    total_rows = 0
    # read in chunks
    reader = pd.read_csv(
        input_path,
        chunksize=chunksize,
        encoding='utf-8',
        low_memory=False,
        dtype={text_column: object},
        # errors='replace' is not a parameter for read_csv, handle bad lines instead:
        on_bad_lines='warn'  # 'skip' or 'warn' depending on pandas version
    )

    for chunk in tqdm(reader, desc="Chunks processed"):
        if text_column not in chunk.columns:
            raise ValueError(f"Column '{text_column}' not found in CSV!")

        # Convert column to str and preprocess row-wise.
        # We use .apply on the single column which is faster than applying to whole df.
        chunk[text_column] = chunk[text_column].fillna("").astype(str).apply(preprocess_text_row)

        # Write to CSV (append)
        chunk.to_csv(
            output_path,
            mode='a',
            index=False,
            header=write_header,
            encoding='utf-8',
            quoting=csv.QUOTE_MINIMAL
        )
        write_header = False
        total_rows += len(chunk)

    print(f"\n✔ DONE! Cleaned rows: {total_rows}")
    print("Cleaned CSV saved to:", output_path)

    # Optional: produce parquet version for faster downstream use
    if to_parquet:
        parquet_path = os.path.splitext(output_path)[0] + ".parquet"
        print("Saving Parquet:", parquet_path)
        # read csv back in streaming to save memory (or you can save chunk-by-chunk)
        df = pd.read_csv(output_path, encoding='utf-8', low_memory=False)
        df.to_parquet(parquet_path, index=False)
        print("Parquet saved:", parquet_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output", required=True, help="Path to output CSV")
    parser.add_argument("--text-col", default="text", help="Name of text column")
    parser.add_argument("--chunksize", type=int, default=CHUNK, help="Pandas read_csv chunksize")
    parser.add_argument("--parquet", action="store_true", help="Also save parquet file")
    args = parser.parse_args()

    process_large_csv(args.input, args.output, args.text_col, chunksize=args.chunksize, to_parquet=args.parquet)
