import os
from datasets import load_dataset
from PIL import Image



finreport_dataset = load_dataset("ibm-research/REAL-MM-RAG_FinReport")
finslides_dataset = load_dataset("ibm-research/REAL-MM-RAG_FinSlides") 
techreport_dataset = load_dataset("ibm-research/REAL-MM-RAG_TechReport")
techslides_dataset = load_dataset("ibm-research/REAL-MM-RAG_TechSlides")


save_dir = "./realmmrag/img"
os.makedirs(save_dir, exist_ok=True)

datasets_dict = {
    'finreport': finreport_dataset,
    'finslides': finslides_dataset, 
    'techreport': techreport_dataset,
    'techslides': techslides_dataset
}


from tqdm import tqdm
for dataset_name, dataset in datasets_dict.items():
    print(f"\n{dataset_name} image saving...")

    for sample in tqdm(dataset['test']):
        image_filename = os.path.splitext(sample['image_filename'])[0] + '.jpg'
        image = sample['image']
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        save_path = os.path.join(save_dir, image_filename)
        
        if os.path.exists(save_path):
            continue
            
        try:
            image.save(save_path, 'JPEG', quality=95)
            
        except Exception as e:
            print(f"error ({image_filename}): {str(e)}")

print("\nall images saved")


formatted_data = []

for dataset_name, dataset in datasets_dict.items():
    print(f"\n{dataset_name} data conversion...")
    
    for sample in tqdm(dataset['test']):
        if sample['query'] is None:
            continue
        image_filename = sample['image_filename'].replace('.png', '.jpg')
        
        formatted_sample = {
            "id": f"{dataset_name}_{len(formatted_data)}",
            "query_0": sample['query'],  # 기본 질문
            "query_1": sample['rephrase_level_1'],
            "query_2": sample['rephrase_level_2'],
            "query_3": sample['rephrase_level_3'],
            "reference_answer": sample['answer'],
            "image_filename": image_filename,
            "query_type": dataset_name
        }
        
        formatted_data.append(formatted_sample)

print(f"\n{len(formatted_data)} data converted")

import json
save_path = os.path.join(save_dir, '..', 'realmmrag.jsonl')
with open(save_path, 'w', encoding='utf-8') as f:
    for item in formatted_data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f"data saved: {save_path}")

print(len(formatted_data))