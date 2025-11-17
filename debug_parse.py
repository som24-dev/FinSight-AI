from src.pdf_extractor import extract_pdf_text, parse_gpay

txt = extract_pdf_text("temp.pdf")
txns = parse_gpay(txt)

print("Found:", len(txns))
for t in txns[:10]:
    print(t)
