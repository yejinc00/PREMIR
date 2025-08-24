import os
import sys
import json
from openai import OpenAI
from tqdm import tqdm
from dotenv import load_dotenv
import time
import tyro
from dataclasses import dataclass
import glob
from pathlib import Path
import multiprocessing as mp
from functools import partial
from utils.requests import (
    generate_questions_direct,
    generate_questions_batch,
    encode_image,
    process_batch_pull,
    process_batch_check,
    process_batch_cancel
)
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))



@dataclass
class Config:
    ######### User Settings #########
    request_type: str = "direct_request" # direct_request, batch_request, batch_pull, batch_check, batch_cancel
    batch_request_time: str = "year-month-day_hour-minute-second-randomstring"
    
    dataset_type: str = "vidoseek" # vidoseek, realmmrag
    modality_type: str = "TQ" # TQ, VQ, MQ
    max_preq_num: int = 50
    
    language: str = "en" # en, korean, ch
    is_debug: bool = False
    
    def __post_init__(self):
        self.data_dir: str = f"../data/{self.dataset_type}"
        self.output_path: str = f"../data/{self.dataset_type}/{self.dataset_type}_{self.modality_type}_{self.max_preq_num}.jsonl"
        self.temp_save_dir: str = f"../data/{self.dataset_type}/batch_logs"
        
        if self.modality_type == "MQ" or self.modality_type == "VQ":
            self.llm_model = "gpt-4o-mini"
        elif self.modality_type == "TQ":
            self.llm_model = "gpt-4o-mini"


    
def setting_dataset(cfg):
    data = []
    
    if cfg.modality_type == "TQ" or cfg.modality_type == "MQ":
        image_data_dir = os.path.join(cfg.data_dir, "img")
        image_files = os.listdir(image_data_dir)
        image_paths = [os.path.join(image_data_dir, f) for f in image_files if f.endswith(('.jpg', '.jpeg', '.png'))]

        for path in image_paths:
            path_dict = {}
            path_dict["image_path"] = path
            path_dict["text_path"] = path.replace("img", "parsed").replace(".jpg", ".txt")
            data.append(path_dict)
            
    elif cfg.modality_type == "VQ":
        image_data_dir = os.path.join(cfg.data_dir, "parsed")
        image_paths = glob.glob(os.path.join(image_data_dir, "**/auto/images/*.jpg"), recursive=True)
        
        for path in image_paths:
            path_dict = {}
            path_dict["image_path"] = path
            path_dict["text_path"] = path.split("/auto/images")[0] + ".txt"
            data.append(path_dict)
    else:
        raise ValueError(f"Invalid modality type: {cfg.modality_type}")
    
    # Debug processing
    if cfg.is_debug:
        import random
        random.seed(44)
        data = random.sample(data, 3)
        print(f"Sampled {len(data)} items from the dataset")
        
    return data


def process_single_item(data_item, cfg):
    text_doc_path = data_item["text_path"]
    image_doc_path = data_item["image_path"]
    print(f"\nProcessing file: {os.path.basename(image_doc_path)}")
    
    with open(text_doc_path, 'r', encoding='utf-8') as f:
        doc_text = f.read()
    doc_base64_image = encode_image(image_doc_path)
    
    new_questions = generate_questions_direct(doc_text, doc_base64_image, cfg)
    
    results = []
    for q in new_questions:
        q['source'] = os.path.basename(text_doc_path)
        results.append(q)
    
    return results


def preq_gen_direct_request(cfg):
    """Direct request processing - with multiprocessing"""
    dataset = setting_dataset(cfg)
    print(f"\nTotal {len(dataset)} files to process")
    
    # Set process pool size based on CPU cores (too many processes can burden API calls)
    num_processes = min(mp.cpu_count(), len(dataset), 8)
    print(f"Process pool size: {num_processes}")
    
    # Parallel processing using process pool
    process_fn = partial(
        process_single_item, 
        cfg=cfg,
    )
    
    with mp.Pool(num_processes) as pool:
        all_results = []
        with tqdm(total=len(dataset), desc="Overall progress") as pbar:
            for result in pool.imap_unordered(process_fn, dataset):
                all_results.extend(result)
                pbar.update(1)
    
    # Save results
    with open(cfg.output_path, 'a', encoding='utf-8') as f_out:
        for q in all_results:
            f_out.write(json.dumps(q, ensure_ascii=False) + "\n")
    
    print("\nAll files processed successfully")
    print(f"Generated questions saved to {cfg.output_path}")


def preq_gen_batch_request(cfg):
    """Batch request processing"""
    dataset = setting_dataset(cfg)
    print(f"Total files to process: {len(dataset)}")
    
    batch_jobs, batch_time_string = generate_questions_batch(cfg, dataset)
    
    # Display batch_time_string in a properly aligned box format
    box_width = 60
    inner_width = box_width - 2  # Excluding both border lines
    
    # Pre-calculate content for each line
    title_line = "🕐 ⚠️  CRITICAL IMPORTANT BATCH TIME STRING ⚠️  🕐"
    value_line = f"📋: {batch_time_string}"
    info_line = "💡 Please save this time string for batch operations!"
    
    print("\n" + "=" * box_width)
    print("=" * box_width)
    print("┌" + "─" * inner_width + "┐")
    print("│" + " " * inner_width + "│")
    print(f"│ {title_line:<{inner_width-1}} │")
    print("│" + " " * inner_width + "│")
    print(f"│ {value_line:<{inner_width-1}} │")
    print("│" + " " * inner_width + "│")
    print(f"│ {info_line:<{inner_width-1}} │")
    print("│" + " " * inner_width + "│")
    print("└" + "─" * inner_width + "┘")
    print("=" * box_width)
    print("=" * box_width + "\n")


def preq_gen_batch_pull(cfg):
    """Retrieve batch results"""
    result = process_batch_pull(cfg, cfg.batch_request_time)
    if result:
        print("Questions generated and saved to", cfg.output_path)


def preq_gen_batch_check(cfg):
    """Check batch status"""
    process_batch_check(cfg, cfg.batch_request_time)


def preq_gen_batch_cancel(cfg):
    """Cancel batch jobs"""
    process_batch_cancel(cfg, cfg.batch_request_time)


def main(cfg):
    if cfg.request_type == "direct_request":
        preq_gen_direct_request(cfg)
    elif cfg.request_type == "batch_request":
        preq_gen_batch_request(cfg)
    elif cfg.request_type == "batch_pull":
        preq_gen_batch_pull(cfg)
    elif cfg.request_type == "batch_check":
        preq_gen_batch_check(cfg)
    elif cfg.request_type == "batch_cancel":
        preq_gen_batch_cancel(cfg)
    else:
        raise ValueError(f"Invalid request type: {cfg.request_type}")



if __name__ == "__main__":
    cfg = tyro.cli(Config)
    main(cfg)