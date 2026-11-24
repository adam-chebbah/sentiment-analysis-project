import csv
import re
import sys
from pathlib import Path

# Build regex pattern to keep Arabic letters (Unicode ranges), Latin letters, numbers and spaces
arabic_range = "\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF\U0001EE00-\U0001EEFF"
keep_pattern = re.compile(fr"[^0-9A-Za-z{arabic_range}\s]", re.UNICODE)

def clean_text(text: str) -> str:
    if text is None:
        return text
    # Remove unwanted characters
    cleaned = keep_pattern.sub('', text)
    # Collapse multiple spaces and strip
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

def main():
    # Resolve paths relative to this script
    script_dir = Path(__file__).resolve().parent
    input_path = script_dir.parent / "Data_annotation" / "comments.csv"
    output_path = script_dir / "preprocessd_comments.csv"

    rows = []
    with open(input_path, newline='', encoding='utf-8') as f_in:
        reader = csv.DictReader(f_in)
        if 'comment_text' not in reader.fieldnames or 'annotation' not in reader.fieldnames:
            print('Error: required columns missing', file=sys.stderr)
            sys.exit(1)
        for row in reader:
            original_comment = row['comment_text']
            row['comment_text'] = clean_text(original_comment)
            rows.append(row)

    # Write output preserving the same column order
    with open(output_path, 'w', newline='', encoding='utf-8') as f_out:
        writer = csv.DictWriter(f_out, fieldnames=['comment_text', 'annotation'])
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    print(f"Rows before: {len(rows)}")
    print(f"Rows after : {len(rows)}")
    # Show five examples (original vs cleaned)
    with open(input_path, newline='', encoding='utf-8') as f_in:
        orig_reader = list(csv.DictReader(f_in))
    print('--- Five examples ---')
    for i in range(min(5, len(rows))):
        orig = orig_reader[i]['comment_text']
        cleaned = rows[i]['comment_text']
        annotation = rows[i]['annotation']
        print(f"Original [{i}]: {orig}")
        print(f"Cleaned  [{i}]: {cleaned}")
        print(f"Annotation: {annotation}\n")

if __name__ == '__main__':
    main()
