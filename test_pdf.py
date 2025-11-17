import pdfplumber

with pdfplumber.open("temp.pdf") as pdf:
    text = ""
    for i, page in enumerate(pdf.pages):
        page_text = page.extract_text()
        print(f"\n\n--- PAGE {i+1} ---\n")
        print(page_text)
