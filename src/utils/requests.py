import json
import time
import os
import random
from copy import deepcopy
from datetime import datetime
from tqdm import tqdm
import base64
import io
import sys

from openai import RateLimitError, NotFoundError
from openai import OpenAI
from .prompts import get_prompt
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))



def encode_image(image_path):
    """Encode image to base64"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def create_openai_message(base64_image, prompt, cfg):
    if cfg.modality_type == "TQ":
        return [{
        "role": "user",
            "content": [
                {"type": "text", "text": prompt},
            ]
        }]        
    elif cfg.modality_type == "VQ" or cfg.modality_type == "MQ":
        return [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
        ]
    }]        


def make_openai_request(base64_image, prompt, cfg, retries=3, delay=20):
    for attempt in range(retries):
        try:
            messages = create_openai_message(base64_image, prompt, cfg)
            response = client.chat.completions.create(
                model=cfg.llm_model,
                messages=messages,
                max_tokens=10000
            )
            return response
        except RateLimitError as e:
            if attempt == retries - 1:
                raise e
            print(f"Rate limit reached. Waiting {delay} seconds...")
            time.sleep(delay)
            continue


def fix_json_format(content, error_msg, cfg):
    prompt = f"""
Please fix the JSON formatting error in the following response and convert it into a valid JSON array of questions.
The output must strictly follow this format:
[
  {{"question": "Question 1"}},
  {{"question": "Question 2"}},
  ...
]

Error message: {error_msg}

Previous response:
{content}

Requirements:
- Output must be a valid JSON array
- Each object must have exactly one key "question" with a string value
- No additional text, comments, or formatting
"""
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10000
    )
    return response.choices[0].message.content.strip()


def parse_and_validate_questions(content, cfg):
    max_retries = 3
    current_content = content
    
    for attempt in range(max_retries + 1):
        try:
            if '```' in current_content:
                lines = current_content.split('\n')
                current_content = '\n'.join(line for line in lines 
                                if not line.strip().startswith('```') 
                                and not line.strip().endswith('```'))
            current_content = current_content.strip()
            
            q_list = json.loads(current_content)
            if isinstance(q_list, dict):
                q_list = [q_list]
            
            filtered = []
            for q_obj in q_list:
                if cfg.modality_type == "image2":
                    if "type" in q_obj and isinstance(q_obj["type"], str):
                        filtered.append({"question": q_obj["question"].strip(), "type": q_obj["type"].strip()})
                elif "question" in q_obj and isinstance(q_obj["question"], str):
                    filtered.append({"question": q_obj["question"].strip()})
            
            if filtered:
                return filtered
            elif q_list == []:
                return []
                
            if attempt < max_retries:
                print(f"Attempt {attempt + 1}: No valid questions found. Retrying...")
                current_content = fix_json_format(current_content, "No valid questions found in the response", cfg)
                continue
                
        except json.JSONDecodeError as e:
            if attempt < max_retries:
                print(f"Attempt {attempt + 1}: JSON parsing error: {e}")
                print("Requesting fixed format...")
                current_content = fix_json_format(current_content, str(e), cfg)
                continue
            print(f"Failed to parse JSON after {max_retries + 1} attempts")
        except Exception as e:
            if attempt < max_retries:
                print(f"Attempt {attempt + 1}: Unexpected error: {e}")
                current_content = fix_json_format(current_content, str(e), cfg)
                continue
            print(f"Failed after {max_retries + 1} attempts due to: {e}")
            
    return []


def generate_questions_direct(document_text, base64_image, cfg):
    prompt = get_prompt(document_text, cfg)
    response = make_openai_request(base64_image, prompt, cfg)
    content = response.choices[0].message.content.strip()
    filtered = parse_and_validate_questions(content, cfg)
    return filtered


def generate_questions_batch(cfg, dataset):
    messages = []
    for data in dataset:
        text_doc_path = data["text_path"]
        image_doc_path = data["image_path"]
        
        with open(text_doc_path, 'r', encoding='utf-8') as f:
            document_text = f.read()
        doc_base64_image = encode_image(image_doc_path)
        
        prompt = get_prompt(document_text, cfg)
        messages.append(create_openai_message(doc_base64_image, prompt, cfg))

    batches = []
    template = {
        "custom_id": None,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": cfg.llm_model,
            "messages": None,
            "max_tokens": 4096
        }
    }
    
    for i, message in enumerate(messages):
        batch = deepcopy(template)
        batch['custom_id'] = f'{dataset[i]["image_path"]}_request'
        batch['body']['messages'] = message
        batches.append(batch)
    
    # Create time-based directory
    now_time = datetime.now().strftime("%y-%m-%d-%H-%M-%S")
    random_string = ''.join(random.choices('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', k=4))
    batch_time_string = f'{now_time}-{random_string}'
    cfg.temp_save_dir = os.path.join(cfg.temp_save_dir, batch_time_string)
    batch_input_dir = os.path.join(cfg.temp_save_dir, 'batch_inputs')
    os.makedirs(batch_input_dir, exist_ok=True)
    
    # Save config information
    config_path = os.path.join(cfg.temp_save_dir, 'config.json')
    with open(config_path, 'w') as f:
        cfg_dict = {key: getattr(cfg, key) for key in dir(cfg) 
                   if not key.startswith('_') and not callable(getattr(cfg, key))}
        json.dump(cfg_dict, f)
    
    # 80MB file size limit (in bytes)
    max_file_size_mb = 80
    max_file_size_bytes = max_file_size_mb * 1024 * 1024  # 80MB in bytes
    
    batch_jobs = []
    job_ids_path = os.path.join(cfg.temp_save_dir, 'batch_job_ids.txt')

    # Create and submit batch files (based on file size)
    file_count = 0
    current_batch = []
    current_size = 0
    
    for i, batch in enumerate(batches):
        # Calculate JSON size of current batch request
        batch_json = json.dumps(batch, ensure_ascii=False)
        batch_size = len(batch_json.encode('utf-8')) + 1  # +1 for newline
        
        # Check if adding to current file would exceed 80MB
        if current_size + batch_size > max_file_size_bytes and current_batch:
            # Save current batch to file and start new batch
            file_count += 1
            chunk_file_path = os.path.join(batch_input_dir, f'batchinput_{file_count:04d}.jsonl')
            
            with open(chunk_file_path, 'w', encoding='utf-8') as f:
                for batch_item in current_batch:
                    f.write(json.dumps(batch_item, ensure_ascii=False) + '\n')
            
            # Check file size
            actual_size = os.path.getsize(chunk_file_path)
            actual_size_mb = actual_size / (1024 * 1024)
            
            print(f"Batch input file {file_count} created ({len(current_batch)} requests, {actual_size_mb:.2f}MB): {chunk_file_path}")
            
            # Submit batch job
            with open(chunk_file_path, "rb") as f:
                batch_input_file = client.files.create(file=f, purpose="batch")
            
            batch_job = client.batches.create(
                input_file_id=batch_input_file.id,
                endpoint="/v1/chat/completions", 
                completion_window="24h",
                metadata={"description": f"batch file {file_count} ({len(current_batch)} requests, {actual_size_mb:.2f}MB)"}
            )
            batch_jobs.append(batch_job.id)
            
            # Save job ID
            with open(job_ids_path, 'a') as f:
                f.write(f"{batch_job.id}\n")
            
            # Start new batch
            current_batch = [batch]
            current_size = batch_size
        else:
            # Add to current batch
            current_batch.append(batch)
            current_size += batch_size
    
    # Process last batch
    if current_batch:
        file_count += 1
        chunk_file_path = os.path.join(batch_input_dir, f'batchinput_{file_count:04d}.jsonl')
        
        with open(chunk_file_path, 'w', encoding='utf-8') as f:
            for batch_item in current_batch:
                f.write(json.dumps(batch_item, ensure_ascii=False) + '\n')
        
        # Check file size
        actual_size = os.path.getsize(chunk_file_path)
        actual_size_mb = actual_size / (1024 * 1024)
        
        print(f"Batch input file {file_count} created ({len(current_batch)} requests, {actual_size_mb:.2f}MB): {chunk_file_path}")
        
        # Submit batch job
        with open(chunk_file_path, "rb") as f:
            batch_input_file = client.files.create(file=f, purpose="batch")
        
        batch_job = client.batches.create(
            input_file_id=batch_input_file.id,
            endpoint="/v1/chat/completions", 
            completion_window="24h",
            metadata={"description": f"batch file {file_count} ({len(current_batch)} requests, {actual_size_mb:.2f}MB)"}
        )
        batch_jobs.append(batch_job.id)
        
        # Save job ID
        with open(job_ids_path, 'a') as f:
            f.write(f"{batch_job.id}\n")
            
    print(f"Total {file_count} batch files split (each max 80MB)")
    print(f"Batch job time: {batch_time_string}")
    return batch_jobs, batch_time_string


def process_batch_pull(cfg, request_time):
    """Retrieve batch results"""
    cfg.temp_save_dir = os.path.join(cfg.temp_save_dir, f'{request_time}')
    
    # Load saved config information
    config_path = os.path.join(cfg.temp_save_dir, 'config.json')
    with open(config_path, 'r') as f:
        saved_cfg_dict = json.load(f)
    
    # Get output_path separately, set the rest to cfg
    output_path = saved_cfg_dict.pop('_output_path', None)
    if output_path is None:
        output_path = getattr(cfg, 'output_path', None)
    
    for key, value in saved_cfg_dict.items():
        try:
            setattr(cfg, key, value)
        except:
            pass  # Ignore attributes that cannot be set
    
    batch_id_txt_path = os.path.join(cfg.temp_save_dir, f'batch_job_ids.txt')
    batch_result_dir = os.path.join(cfg.temp_save_dir, f'batch_results')
    os.makedirs(batch_result_dir, exist_ok=True)

    with open(batch_id_txt_path, 'r') as f:
        temp_batch_ids = f.readlines()
    batch_ids = [temp_batch_id.strip() for temp_batch_id in temp_batch_ids]
    
    # Check if all batch jobs are completed
    print(f"Checking batch job status...")
    for batch_id in tqdm(batch_ids, total=len(batch_ids)):
        if client.batches.retrieve(batch_id).status != "completed":
            raise Exception(f"Batch job not yet completed. batch_id: {batch_id}")

    # Download result files
    print(f"Downloading batch result files...")
    result_paths = []
    for batch_id in tqdm(batch_ids, total=len(batch_ids)):
        output_file_id = client.batches.retrieve(batch_id).output_file_id
        result = client.files.content(output_file_id).content
        
        result_path = os.path.join(batch_result_dir, f'result_{batch_id}.jsonl')
        with open(result_path, 'wb') as f:
            f.write(result)
        result_paths.append(result_path)
    
    # Parse results
    print(f"Parsing batch result files...")
    response_dict = {}
    for result_path in tqdm(result_paths, total=len(result_paths)):
        with open(result_path, 'r') as f:
            for line in f:
                try:
                    resp = json.loads(line.strip())
                    custom_id = resp["custom_id"]
                    content = resp["response"]["body"]["choices"][0]["message"]["content"]
                    response_dict[custom_id] = content
                except json.JSONDecodeError as e:
                    print(f"JSON parsing error: {e}")
                    continue
    
    # Save results
    with open(output_path, 'a', encoding='utf-8') as f_out:
        for custom_id, content in response_dict.items():
            questions = parse_and_validate_questions(content, cfg)
            for q in questions:
                # Extract image path from custom_id
                image_path = custom_id.replace('_request', '')
                if not cfg.modality_type == "image_each":
                    q['source'] = os.path.basename(image_path).replace('.jpg', '.txt')
                else:
                    q['image_id'] = os.path.basename(image_path)
                    q['source'] = image_path.split("mineru_result/")[1].split("/auto/images")[0] + ".txt"
                f_out.write(json.dumps(q, ensure_ascii=False) + "\n")
    
    return True


def process_batch_check(cfg, request_time):
    """Check batch status"""
    cfg.temp_save_dir = os.path.join(cfg.temp_save_dir, f'{request_time}')
    batch_id_txt_path = os.path.join(cfg.temp_save_dir, f'batch_job_ids.txt')
    with open(batch_id_txt_path, 'r') as f:
        batch_ids = f.readlines()
    batch_ids = [batch_id.strip() for batch_id in batch_ids]
    
    all_completed = True
    status_results = []
    
    for batch_id in tqdm(batch_ids, total=len(batch_ids)):
        batch_info = client.batches.retrieve(batch_id)
        batch_status = batch_info.status
        status_results.append((batch_id, batch_status))
        
        if batch_status != "completed":
            print(f"Batch job status ({batch_id}): {batch_status}")
            all_completed = False
    
    if all_completed:
        print("All batch jobs completed successfully!")
    else:
        print("\nBatch job status summary:")
        for batch_id, status in status_results:
            if status != "completed":
                print(f"  - {batch_id}: {status}")
            
            
def process_batch_cancel(cfg, request_time):
    """Cancel batch jobs"""
    cfg.temp_save_dir = os.path.join(cfg.temp_save_dir, f'{request_time}')
    batch_id_txt_path = os.path.join(cfg.temp_save_dir, f'batch_job_ids.txt')
    with open(batch_id_txt_path, 'r') as f:
        batch_ids = f.readlines()
    batch_ids = [batch_id.strip() for batch_id in batch_ids]
    
    for batch_id in tqdm(batch_ids, total=len(batch_ids)):
        try:
            result = client.batches.cancel(batch_id)
            print(f'Batch job canceled: {result}')
        except Exception as e:
            print(f'Batch job cancel failed: {e}')