import os
import fitz
from tqdm import tqdm


datasets = ["vidoseek"]

for dataset in datasets:
    root_path = f"../data/{dataset}"
    pdf_path = os.path.join(root_path, "pdf")
    pdf_files = [file for file in os.listdir(pdf_path) if file.endswith("pdf")]
    img_path = os.path.join(root_path, "img")
    os.makedirs(img_path, exist_ok=True)
    for filename in tqdm(pdf_files):
        filepath = os.path.join(pdf_path, filename)
        imgname = filename.split(".pdf")[0]
        
        pdf_document = fitz.open(filepath)
        for page_num in range(len(pdf_document)):
            page = pdf_document.load_page(page_num)
            mat = fitz.Matrix(2.0, 2.0)
            pix = page.get_pixmap(matrix=mat)
            
            idx = page_num + 1
            img_filepath = os.path.join(root_path, "img", f"{imgname}_{idx}.jpg")
            pix.save(img_filepath)
        
        pdf_document.close()