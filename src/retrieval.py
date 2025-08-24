import json
import openai
import numpy as np
import faiss
import os
from dotenv import load_dotenv
from tqdm import tqdm
import pandas as pd
import tyro
from dataclasses import dataclass
import concurrent.futures
from functools import partial
import time
import torch


import traceback

openai.api_key = os.getenv('OPENAI_API_KEY')
gemini_api_key = os.getenv("GOOGLE_API_KEY")



@dataclass
class Config:
    is_generate_answer:bool = False
    dataset_type: str = "vidoseek" # "realmmrag"
    preq_type: str = "VQTQMQ"
    embedding_model: str = "text-embedding-3-large"
    ablation: bool = False
    other_embedding_model: str = None
    
    gpu_ids: str = "0,1,2,3" 
    
    @property
    def questions_file(self) -> str:
        return f"../data/{self.dataset_type}/{self.dataset_type}_{self.preq_type}.jsonl"
    
    @property
    def faiss_index_file(self) -> str:
        return f"../logs/{self.dataset_type}/{self.dataset_type}_{self.preq_type}_{self.ablation}_{self.other_embedding_model}.faiss"
        
    @property
    def embeddings_npy(self) -> str:
        return f"../logs/{self.dataset_type}/{self.dataset_type}_{self.preq_type}_{self.ablation}_{self.other_embedding_model}_embeddings.npy"
        
    @property
    def metadata_json(self) -> str:
        return f"../logs/{self.dataset_type}/{self.dataset_type}_{self.preq_type}_{self.ablation}_{self.other_embedding_model}_metadata.json"
        
    @property
    def output_file(self) -> str:
        return f"../result/{self.dataset_type}/{self.dataset_type}_{self.preq_type}_{self.ablation}_{self.other_embedding_model}_retrieval_result.csv"


def get_embedding(text, cfg):
    if cfg.ablation:

        if cfg.other_embedding_model == "bge":
            from sentence_transformers import SentenceTransformer
            import torch
            import os
            
            if not hasattr(get_embedding, "model"):
                gpu_ids = [int(gpu_id.strip()) for gpu_id in cfg.gpu_ids.split(',') if gpu_id.strip()]
                
                if not gpu_ids:
                    device = 'cpu'
                    get_embedding.model = SentenceTransformer('BAAI/bge-large-en-v1.5', device=device)
                    print(f"Model loaded on CPU.")
                else:
                    pid = os.getpid()
                    gpu_idx = pid % len(gpu_ids)
                    gpu_id = gpu_ids[gpu_idx]
                    
                    try:
                        torch.cuda.set_device(gpu_id)
                        torch.cuda.empty_cache()
                        
                        device = f'cuda:{gpu_id}'
                        get_embedding.model = SentenceTransformer('BAAI/bge-large-en-v1.5', device=device)
                        print(f"Process {pid}: Model loaded on GPU {gpu_id}.")
                    except Exception as e:
                        print(f"Failed to load model on GPU {gpu_id}: {e}, using CPU instead.")
                        device = 'cpu'
                        get_embedding.model = SentenceTransformer('BAAI/bge-large-en-v1.5', device=device)
            
            embedding = get_embedding.model.encode(text)
            return embedding.tolist()
        
        elif cfg.other_embedding_model == "qwen7b":
            from sentence_transformers import SentenceTransformer
            import torch
            import os
            
            if not hasattr(get_embedding, "model"):
                gpu_ids = [int(gpu_id.strip()) for gpu_id in cfg.gpu_ids.split(',') if gpu_id.strip()]
                
                device = 'cpu'
                
                if gpu_ids:
                    pid = os.getpid()
                    gpu_idx = pid % len(gpu_ids)
                    gpu_id = gpu_ids[gpu_idx]
                    
                    try:
                        torch.cuda.set_device(gpu_id)
                        free_memory = torch.cuda.get_device_properties(gpu_id).total_memory - torch.cuda.memory_allocated(gpu_id)
                        free_memory_gb = free_memory / (1024**3)
                        
                        if free_memory_gb > 12:
                            torch.cuda.empty_cache()
                            device = f'cuda:{gpu_id}'
                            print(f"Process {pid}: Using GPU {gpu_id} with {free_memory_gb:.2f}GB free memory")
                        else:
                            print(f"Process {pid}: Not enough memory on GPU {gpu_id} ({free_memory_gb:.2f}GB free), using CPU")
                            device = 'cpu'
                    except Exception as e:
                        print(f"Error checking GPU memory: {e}, using CPU")
                        device = 'cpu'
                
                try:
                    get_embedding.model = SentenceTransformer("Alibaba-NLP/gte-Qwen2-7B-instruct", 
                                                             trust_remote_code=True, 
                                                             device=device)
                    get_embedding.model.max_seq_length = 2048
                    print(f"Process {pid}: Qwen model loaded on {device}")
                except Exception as e:
                    print(f"Failed to load Qwen model: {e}, falling back to smaller model")
                    get_embedding.model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device='cpu')
            
            try:
                embedding = get_embedding.model.encode(text)
                return embedding.tolist()
            except Exception as e:
                print(f"Error encoding with Qwen: {e}")
                embedding = get_embedding.model.encode(text)
                return embedding.tolist()
        
        

        else:
            raise ValueError(f"Unknown other_embedding_model: {cfg.other_embedding_model}")

    else:
        try:
            client = openai.OpenAI()
            resp = client.embeddings.create(
                input=text,
                model=cfg.embedding_model
            )
            embedding = resp.data[0].embedding
            return embedding
        except Exception as e:
            print(f"Error generating OpenAI embedding: {e}")
            raise


def get_embedding_with_retry(text, cfg, max_retries=3, retry_delay=1):
    for attempt in range(max_retries):
        try:
            return get_embedding(text, cfg)
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Error generating embedding, retrying... ({attempt+1}/{max_retries}): {e}")
                time.sleep(retry_delay)
            else:
                print(f"Maximum retry attempts reached: {e}")
                raise


def process_batch(batch_questions, cfg):
    results = []
    
    if not cfg.ablation:
        try:
            client = openai.OpenAI()
            resp = client.embeddings.create(
                input=batch_questions,
                model=cfg.embedding_model
            )
            for data in resp.data:
                results.append(data.embedding)
            return results
        except Exception as e:
            print(f"Error generating batch embedding: {e}")
            print("Falling back to individual embedding processing.")
    
    for q in batch_questions:
        try:
            emb = get_embedding_with_retry(q, cfg)
            results.append(emb)
        except Exception as e:
            print(f"Error generating individual embedding: {e}")
            if cfg.ablation:
                if cfg.other_embedding_model == "bge":
                    dim = 1024  # BGE model dimension
                elif cfg.other_embedding_model == "qwen7b":
                    dim = 3584  # Qwen model dimension
                elif cfg.other_embedding_model == "gemini":
                    dim = 3072  # Gemini model dimension
            else:
                dim = 3072  # OpenAI embedding dimension
            results.append([0.0] * dim)
    
    return results


def build_index(cfg: Config):
    print("1. Loading question data...")
    question_data = []
    with open(cfg.questions_file, 'r', encoding='utf-8') as f:
        for line in f:
            q = json.loads(line.strip())
            question_data.append(q)
    questions = [q['question'] for q in question_data]
    
    print(f"2. Generating embeddings for {len(questions)} questions...")
    
    cache_file = f"../logs/{cfg.dataset_type}/{cfg.dataset_type}_{cfg.preq_type}_{cfg.ablation}_{cfg.other_embedding_model}_embeddings_cache.npy"
    
    if os.path.exists(cache_file):
        print(f"Loading cached embeddings file: {cache_file}")
        embeddings = np.load(cache_file)
        print(f"Loaded {len(embeddings)} embeddings from cache.")
    else:
        if cfg.ablation:
            max_workers = min(os.cpu_count() * 2, 10) 
            batch_size = 10
            if cfg.other_embedding_model == "gemini":
                max_workers = 1

            if cfg.other_embedding_model == "qwen7b":
                max_workers = 1
        else:
            max_workers = 60  
            batch_size = 200
        
        batches = [questions[i:i+batch_size] for i in range(0, len(questions), batch_size)]
        
        embeddings = []
        
        if not cfg.ablation:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                process_func = partial(process_batch, cfg=cfg)
                results = list(tqdm(executor.map(process_func, batches), 
                                   total=len(batches), 
                                   desc="Processing batches"))
                
                for batch_result in results:
                    embeddings.extend(batch_result)
        else:
            # multi-processing optimization
            torch.multiprocessing.set_start_method('spawn', force=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
                process_func = partial(process_batch, cfg=cfg)
                results = list(tqdm(executor.map(process_func, batches), 
                                   total=len(batches), 
                                   desc="Processing batches"))
                
                for batch_result in results:
                    embeddings.extend(batch_result)
        
        embeddings = np.array(embeddings, dtype=np.float32)
        
        np.save(cache_file, embeddings)
        print(f"Saved embeddings to cache: {cache_file}")
    
    print(f"Completed embedding generation: {len(embeddings)} embeddings")
    print(f"Embedding dimension: {embeddings.shape[1]}")

    print("3. Building FAISS index...")
    embedding_dim = embeddings.shape[1] if len(embeddings) > 0 else 3072
    
    if embeddings.shape[0] > 1000000:
        print("Using IVF index for large dataset.")
        nlist = min(4096, int(np.sqrt(embeddings.shape[0])))
        quantizer = faiss.IndexFlatL2(embedding_dim)
        index = faiss.IndexIVFFlat(quantizer, embedding_dim, nlist)
        print("Training IVF index...")
        index.train(embeddings)
    else:
        index = faiss.IndexFlatL2(embedding_dim)
    
    try:
        gpu_resources = []
        for i in range(torch.cuda.device_count()):
            res = faiss.StandardGpuResources()
            gpu_resources.append(res)
        
        if gpu_resources:
            print(f"{len(gpu_resources)} GPUs for FAISS index acceleration")
            co = faiss.GpuMultipleClonerOptions()
            co.shard = True
            gpu_index = faiss.index_cpu_to_gpu_multiple_py(gpu_resources, index, co)
            gpu_index.add(embeddings)
            index = gpu_index
        else:
            index.add(embeddings)
    except Exception as e:
        print(f"Failed to use GPU acceleration, using CPU index: {e}")
        index.add(embeddings)
    
    print("4. Saving index and data...")
    faiss.write_index(index, cfg.faiss_index_file)
    with open(cfg.metadata_json, 'w', encoding='utf-8') as f:
        json.dump(question_data, f, ensure_ascii=False)
    np.save(cfg.embeddings_npy, embeddings)
    
    print("Index build completed!")

_index_cache = {}
_metadata_cache = {}

def load_index(cfg):
    cache_key = f"{cfg.dataset_type}_{cfg.preq_type}_{cfg.ablation}_{cfg.other_embedding_model}"
    if cache_key in _index_cache and cache_key in _metadata_cache:
        return _index_cache[cache_key], _metadata_cache[cache_key]
    
    index = faiss.read_index(cfg.faiss_index_file)
    with open(cfg.metadata_json, 'r', encoding='utf-8') as f:
        question_data = json.load(f)
    
    try:
        gpu_resources = []
        for i in range(torch.cuda.device_count()):
            res = faiss.StandardGpuResources()
            gpu_resources.append(res)
        
        if gpu_resources:
            co = faiss.GpuMultipleClonerOptions()
            co.shard = True 
            gpu_index = faiss.index_cpu_to_gpu_multiple_py(gpu_resources, index, co)
            index = gpu_index
    except Exception as e:
        pass  
    
    _index_cache[cache_key] = index
    _metadata_cache[cache_key] = question_data
    
    return index, question_data

_content_cache = {}

def get_document_content(source_path):
    if source_path in _content_cache:
        return _content_cache[source_path]
    
    try:
        with open(source_path, 'r', encoding='utf-8') as f:
            content = f.read()
            _content_cache[source_path] = content
            return content
    except FileNotFoundError:
        print(f"Warning: File not found - {source_path}")
        return ""


def rag_query(query: str, cfg, top_k=100):
    index, question_data = load_index(cfg)
    
    query_cache_key = f"{query}_{cfg.embedding_model}_{cfg.ablation}_{cfg.other_embedding_model}"
    query_cache_file = f"../logs/{cfg.dataset_type}/query_embeddings_{cfg.ablation}_{cfg.other_embedding_model}_cache.json"
    
    query_cache = {}
    if os.path.exists(query_cache_file):
        try:
            with open(query_cache_file, 'r', encoding='utf-8') as f:
                query_cache = json.load(f)
        except:
            query_cache = {}
    
    if query_cache_key in query_cache:
        q_emb = query_cache[query_cache_key]
    else:
        q_emb = get_embedding(query, cfg)
        if len(query_cache) < 10000:
            query_cache[query_cache_key] = q_emb
            try:
                with open(query_cache_file, 'w', encoding='utf-8') as f:
                    json.dump(query_cache, f)
            except:
                pass
    
    q_emb_np = np.array([q_emb], dtype=np.float32)
    
    D, I = index.search(q_emb_np, top_k)
    
    if len(I[0]) == 0:
        return "No similar questions found.", [], []
    
    retrieved_questions = []
    
    for idx, (distance, doc_idx) in enumerate(zip(D[0], I[0])):
        retrieved_question = question_data[doc_idx]
        source = retrieved_question['source']
        
        retrieved_questions.append({
            "question": retrieved_question['question'],
            "source": source,
            "score": float(1 / (1 + distance)),
        })
    
    doc_paths = [rq['source'] for rq in retrieved_questions]
    
    retrieved_question_info = [{k: v for k, v in rq.items()} for rq in retrieved_questions]
    
    return doc_paths, retrieved_question_info


def index_exists(cfg):
    return os.path.exists(cfg.faiss_index_file) and \
           os.path.exists(cfg.metadata_json) and \
           os.path.exists(cfg.embeddings_npy)


def load_dataset(cfg):
    if cfg.dataset_type == "vidoseek":
        try:
            with open("../data/vidoseek/test_vidoseek.json", 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            records = []
            for example in data['examples']:
                records.append({
                    'question': example['query'],
                    'answer': example['reference_answer'],
                    'source_title': [example['meta_info']['file_name'].split('.pdf')[0] + '_' + str(p) for p in example['meta_info']['reference_page']],
                    'source_doc_type': example['meta_info']['source_type'],
                    "uid": example['uid'],
                    "query_type": example['meta_info']['query_type'],
                })
            return pd.DataFrame(records)
        except Exception as e:
            print(f"Error loading Vidoseek file: {e}")
            return None
            
    elif cfg.dataset_type == "realmmrag":
        try:
            records = []
            with open("../data/realmmrag/test_realmmrag.jsonl", 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        example = json.loads(line.strip())
                        records.append({
                            'question': example['query_3'],
                            'answer': example['reference_answer'],
                            'source_title': example['image_filename'].replace(".jpg", ".txt"),
                            "query_type": example['query_type'],
                        })
            
            if not records:
                print("Warning: No records found in real_mm_rag.jsonl")
                return None
            
            return pd.DataFrame(records)
        except Exception as e:
            print(f"Error loading RealMMRAG file: {e}")
            
            traceback.print_exc()
            return None
        
    elif cfg.dataset_type == "allganize":
        try:
            records = []
            with open("../data/allganize/test_allganize.jsonl", 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        example = json.loads(line.strip())
                        records.append({
                            'question': example['query'],
                            'answer': example['reference_answer'],
                            'source_title': example['image_filename'].replace(".jpg", ".txt"),
                            "query_type": example['query_type'],
                        })
            
            if not records:
                print("Warning: No records found in allganize.jsonl")
                return None
            
            return pd.DataFrame(records)
        except Exception as e:
            print(f"Error loading Allganize file: {e}")
            import traceback
            traceback.print_exc()
            return None

    elif cfg.dataset_type == "ct2c":
        try:
            records = []
            with open("../data/ct2c/test_ct2c.jsonl", 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        example = json.loads(line.strip())
                        records.append({
                            'question': example['query'],
                            'answer': example['reference_answer'],
                            'source_title': example['image_filename'].replace(".jpg", ".txt"),
                        })
            
            if not records:
                print("Warning: No records found in ct2c.jsonl")
                return None
            
            return pd.DataFrame(records)
        except Exception as e:
            print(f"Error loading ct2c file: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    else:
        raise ValueError(f"Unknown dataset type: {cfg.dataset_type}")


def process_single_question(question_data, cfg):
    question = question_data['question']
    try:
        doc_paths, retrieved_questions = rag_query(question, cfg)
        question_data['references'] = doc_paths
        question_data['retrieved_questions'] = retrieved_questions
        return question_data
    except Exception as e:
        error_trace = traceback.format_exc()
        print(f"Error processing question: {e}")
        print(f"Error trace: {error_trace}")
        question_data['references'] = []
        question_data['retrieved_questions'] = []
        return question_data

def process_eval_data(cfg):
    if not index_exists(cfg):
        print("Index file not found. Building index...")
        build_index(cfg)
    else:
        print("Using existing index.")

    filtered_df = load_dataset(cfg)
    if filtered_df is None:
        return
    
    if os.path.exists(cfg.output_file):
        print(f"Result file already exists: {cfg.output_file}")
        existing_df = pd.read_csv(cfg.output_file)
        
        processed_questions = set(existing_df['question'].tolist())
        filtered_df = filtered_df[~filtered_df['question'].isin(processed_questions)]
        
        if len(filtered_df) == 0:
            print("All questions have been processed.")
            return
        
        print(f"Processing {len(filtered_df)} remaining questions.")
    
    filtered_df.to_csv(f"../result/{cfg.dataset_type}/{cfg.dataset_type}_{cfg.preq_type}_{cfg.ablation}_{cfg.other_embedding_model}_qa_result_test.csv", index=False)
    print(f"{cfg.dataset_type} dataset loaded {len(filtered_df)} questions")

    questions_data = filtered_df.to_dict('records')
    
    num_processes = max(1, min(os.cpu_count(), 100))
    if cfg.ablation:
        if cfg.other_embedding_model == "qwen7b":
            num_processes = 1
        else:
            num_processes = 10
    print(f"Using {num_processes} processes for parallel processing")
    
    _ = load_index(cfg)
    
    chunk_size = max(1, min(200, len(questions_data) // num_processes)) 
    chunks = [questions_data[i:i+chunk_size] for i in range(0, len(questions_data), chunk_size)]
    
    all_results = []
    
    if os.path.exists(cfg.output_file):
        existing_results = pd.read_csv(cfg.output_file).to_dict('records')
        all_results.extend(existing_results)
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
        process_func = partial(process_single_question, cfg=cfg)
        
        for i, chunk in enumerate(tqdm(chunks, desc="Processing chunks")):
            chunk_results = list(executor.map(process_func, chunk))
            all_results.extend(chunk_results)
            
            if (i + 1) % 10 == 0 or i == len(chunks) - 1:
                temp_df = pd.DataFrame(all_results)
                temp_df.to_csv(cfg.output_file, index=False)
                print(f"Intermediate results saved: {len(all_results)} questions processed")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(cfg.output_file, index=False)
    
    if os.path.exists(f"{cfg.output_file}.temp"):
        os.remove(f"{cfg.output_file}.temp")
        
    print(f"\nResults saved to {cfg.output_file}")

if __name__ == "__main__":
    cfg = tyro.cli(Config)
    process_eval_data(cfg)
    