import pandas as pd
import os
import ast
import json
from collections import defaultdict
import openai
import requests
from dotenv import load_dotenv
import concurrent.futures
import tqdm
import argparse
import sys

# from vllm import LLM, SamplingParams
import requests
import torch
from PIL import Image
from transformers import AutoProcessor
import re


load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

parser = argparse.ArgumentParser(description='Q-clustering')
parser.add_argument('--file_path', type=str, required=True, help='csv file path')
parser.add_argument('--top_k', type=int, default=10, help='top k (default: 10)')
parser.add_argument('--dataset', type=str, default="realmmrag", help='dataset name (default: realmmrag)')
parser.add_argument('--before_eval', action='store_true', help='before eval (default: False)')
parser.add_argument('--qclusterer', type=str, default="gpt-4o", help='qclusterer name (default: gpt-4o)')
args = parser.parse_args()


file_path = args.file_path
top_k = args.top_k
dataset = args.dataset


total_queries = 0
total_hits_at_1 = 0
total_hits_at_3 = 0
total_hits_at_5 = 0
total_hits_at_10 = 0
total_reciprocal_rank = 0  # MRR
total_parsing_errors = 0 

qwen_model = None

def gpt4o(prompt):
    response = openai.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a helpful assistant that ranks groups of questions by relevance to a user query."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0
    )
    
    ranked_groups = response.choices[0].message.content.strip()
    return ranked_groups


def deepseek(prompt):
    url = "https://api.deepseek.com/v1/chat/completions"  
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {deepseek_api_key}"
    }
    data = {
        "model": "deepseek-chat",   
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that ranks groups of questions by relevance to a user query."},
            {"role": "user", "content": prompt}
        ]
    }
    
    try:
        response = requests.post(url, headers=headers, json=data)
        response_json = response.json()
        
        if response.status_code != 200:
            raise Exception(f"DeepSeek API error: {response_json}")
        
        ranked_groups = response_json["choices"][0]["message"]["content"].strip()
        return ranked_groups
    except Exception as e:
        print(f"API call error: {str(e)}")
        print(f"response: {response.text if 'response' in locals() else 'No response'}")
        return None

class Llama3_3_70B:
    def __init__(self, model_name="meta-llama/Llama-3.3-70B-Instruct", gpu_memory_utilization=0.9, max_model_len=50000, gpu_ids=[0, 1, 2, 3]):
        self.model_name = model_name
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        
        self.llm = LLM(
            model=model_name, 
            tensor_parallel_size=len(gpu_ids),
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=True,
            dtype="bfloat16",
        )
        self.sampling_params = SamplingParams(
            temperature=0.0,
            top_p=0.9,
            max_tokens=1024
        )
        
    def generate(self, prompt):
        outputs = self.llm.generate([prompt], self.sampling_params)
        return outputs[0].outputs[0].text
    
    def chat(self, messages):
        prompt = ""
        for message in messages:
            role = message["role"]
            content = message["content"]
            
            if role == "system":
                prompt += f"<|system|>\n{content}\n"
            elif role == "user":
                prompt += f"<|user|>\n{content}\n"
            elif role == "assistant":
                prompt += f"<|assistant|>\n{content}\n"
        
        prompt += "<|assistant|>\n"
        
        return self.generate(prompt)

    def extract_ranking(self, result):
        ranking_pattern = re.search(r'(\d+(?:,\s*\d+)+)', result)
        if ranking_pattern:
            return ranking_pattern.group(1)
        return None


llama_model = None

def llama70b(prompt):
    global llama_model
    
    if llama_model is None:
        llama_model = Llama3_3_70B(
            gpu_memory_utilization=0.9,
            max_model_len=50000,
            gpu_ids=[0, 1, 2, 3]
        )
        print("Llama 3.3 70B model initialized.")

    chat_messages = [
        {"role": "system", "content": "You are a helpful assistant that ranks groups of questions by relevance to a user query."},
        {"role": "user", "content": prompt}
    ]
    
    chat_result = llama_model.chat(chat_messages)
    ranked_groups = llama_model.extract_ranking(chat_result)
    if ranked_groups:
        print("\nranking:")
        print(ranked_groups)

    return ranked_groups



class Llama3_8B:
    def __init__(self, model_name="meta-llama/Meta-Llama-3-8B-Instruct", gpu_memory_utilization=0.9, max_model_len=8192, gpu_ids=[0, 2, 3, 4]):
        self.model_name = model_name
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        
        self.llm = LLM(
            model=model_name, 
            tensor_parallel_size=len(gpu_ids),
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=True,
            dtype="bfloat16",
            enforce_eager=True,  
            disable_custom_all_reduce=True  
        )
        self.sampling_params = SamplingParams(
            temperature=0.0,
            top_p=0.9,
            max_tokens=1024
        )
        
    def generate(self, prompt):
        outputs = self.llm.generate([prompt], self.sampling_params)
        return outputs[0].outputs[0].text
    
    def chat(self, messages):
        prompt = ""
        for message in messages:
            role = message["role"]
            content = message["content"]
            
            if role == "system":
                prompt += f"<|system|>\n{content}\n"
            elif role == "user":
                prompt += f"<|user|>\n{content}\n"
            elif role == "assistant":
                prompt += f"<|assistant|>\n{content}\n"
        
        prompt += "<|assistant|>\n"
        
        return self.generate(prompt)

    def extract_ranking(self, result):
        ranking_pattern = re.search(r'(\d+(?:,\s*\d+)+)', result)
        if ranking_pattern:
            return ranking_pattern.group(1)
        return None

def llama8b(prompt):
    global llama_model
    
    if llama_model is None:
        llama_model = Llama3_8B(
            gpu_memory_utilization=0.9,
            max_model_len=8192,
            gpu_ids=[0, 2, 3, 4]
        )
        print("Llama 3.8B model initialized.")

    chat_messages = [
        {"role": "system", "content": "You are a helpful assistant that ranks groups of questions by relevance to a user query."},
        {"role": "user", "content": prompt}
    ]
    
    chat_result = llama_model.chat(chat_messages)
    ranked_groups = llama_model.extract_ranking(chat_result)
    if ranked_groups:
        print("\nranking:")
        print(ranked_groups)

    return ranked_groups

class Qwen2_5_72B:
    def __init__(self, model_name="Qwen/Qwen2.5-72B-Instruct", gpu_memory_utilization=0.9, max_model_len=32768, gpu_ids=[0, 1, 2, 3]):
        self.model_name = model_name
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        
        self.llm = LLM(
            model=model_name, 
            tensor_parallel_size=len(gpu_ids), 
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=True,
            dtype="bfloat16",
            enforce_eager=True,  
            disable_custom_all_reduce=True  
        )
        self.sampling_params = SamplingParams(
            temperature=0.0,
            top_p=0.9,
            max_tokens=1024
        )
        
    def generate(self, prompt):
        outputs = self.llm.generate([prompt], self.sampling_params)
        return outputs[0].outputs[0].text
    
    def chat(self, messages):
        prompt = ""
        for message in messages:
            role = message["role"]
            content = message["content"]
            
            if role == "system":
                prompt += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                prompt += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                prompt += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        
        prompt += "<|im_start|>assistant\n"
        
        return self.generate(prompt)

    def extract_ranking(self, result):
        ranking_pattern = re.search(r'(\d+(?:,\s*\d+)+)', result)
        if ranking_pattern:
            return ranking_pattern.group(1)
        return None

def qwen72b(prompt):
    global qwen_model
    
    if qwen_model is None:
        qwen_model = Qwen2_5_72B(
            gpu_memory_utilization=0.9,
            max_model_len=32768,
            gpu_ids=[0, 1, 2, 3]
        )
        print("Qwen 72B model initialized.")
    
    chat_messages = [
        {"role": "system", "content": "You are a helpful assistant that ranks groups of questions by relevance to a user query."},
        {"role": "user", "content": prompt}
    ]
    
    chat_result = qwen_model.chat(chat_messages)
    ranked_groups = qwen_model.extract_ranking(chat_result)
    if ranked_groups:
        print("\nranking:")
        print(ranked_groups)

    return ranked_groups


class Qwen7B:
    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct", gpu_memory_utilization=0.9, max_model_len=32768, gpu_ids=[0, 1, 2, 3]):
        self.model_name = model_name
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
        
        self.llm = LLM(
            model=model_name, 
            tensor_parallel_size=len(gpu_ids), 
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=True,
            dtype="bfloat16",
            enforce_eager=True,  
            disable_custom_all_reduce=True  
        )
        self.sampling_params = SamplingParams(
            temperature=0.0,
            top_p=0.9,
            max_tokens=1024
        )
        
    def generate(self, prompt):
        outputs = self.llm.generate([prompt], self.sampling_params)
        return outputs[0].outputs[0].text
    
    def chat(self, messages):
        prompt = ""
        for message in messages:
            role = message["role"]
            content = message["content"]
            
            if role == "system":
                prompt += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                prompt += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                prompt += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        
        prompt += "<|im_start|>assistant\n"
        
        return self.generate(prompt)

    def extract_ranking(self, result):
        ranking_pattern = re.search(r'(\d+(?:,\s*\d+)+)', result)
        if ranking_pattern:
            return ranking_pattern.group(1)
        return None


def qwen7b(prompt):
    global qwen_model
    
    if qwen_model is None:
        qwen_model = Qwen7B(
            gpu_memory_utilization=0.9,
            max_model_len=32768,
            gpu_ids=[0, 2, 3, 4]
        )
        print("Qwen 7B model initialized.")
    
    chat_messages = [
        {"role": "system", "content": "You are a helpful assistant that ranks groups of questions by relevance to a user query."},
        {"role": "user", "content": prompt}
    ]
    
    chat_result = qwen_model.chat(chat_messages)
    ranked_groups = qwen_model.extract_ranking(chat_result)
    if ranked_groups:
        print("\nranking:")
        print(ranked_groups)

    return ranked_groups



def process_query(row_data, before_eval=False):
    idx, row = row_data
    query = row['question']
    gt_source = row['source_title'] 
    
    if gt_source and isinstance(gt_source, str):
        if gt_source.startswith('[') and gt_source.endswith(']'):
            try:
                gt_source_list = ast.literal_eval(gt_source)
                if isinstance(gt_source_list, list) and len(gt_source_list) > 0:
                    gt_source = gt_source_list[0] 
            except (SyntaxError, ValueError):
                pass
    
    if gt_source and not gt_source.endswith('.txt'):
        gt_source = f"{gt_source}.txt"
    
    result = {
        "idx": idx,
        "query": query,
        "gt_source": gt_source,
        "hit_at_1": False,
        "hit_at_3": False,
        "hit_at_5": False,
        "hit_at_10": False,
        "reciprocal_rank": 0
    }
    
    retrieved = ast.literal_eval(row['retrieved_questions'])
    retrieved = retrieved[:top_k]
    
    if before_eval:
        ranked_sources = []
        seen_sources = set()
        
        for item in retrieved:
            source = item['source']
            if source not in seen_sources:
                seen_sources.add(source)
                ranked_sources.append(source)
        
        gt_found = False
        for rank, source in enumerate(ranked_sources, 1):
            if source == gt_source and not gt_found:
                gt_found = True
                result["reciprocal_rank"] = 1.0 / rank
                
                if rank <= 1:
                    result["hit_at_1"] = True
                    result["hit_at_3"] = True
                    result["hit_at_5"] = True
                    result["hit_at_10"] = True
                elif rank <= 3:
                    result["hit_at_3"] = True
                    result["hit_at_5"] = True
                    result["hit_at_10"] = True
                elif rank <= 5:
                    result["hit_at_5"] = True
                    result["hit_at_10"] = True
                elif rank <= 10:
                    result["hit_at_10"] = True
        
        result["ranked_sources"] = [(i+1, i+1, source) for i, source in enumerate(ranked_sources)]
        result["ranked_groups"] = ",".join(str(i+1) for i in range(len(ranked_sources)))
        
        return result
    
    source_groups = defaultdict(list)
    for item in retrieved:
        source_groups[item['source']].append(item)
    
    group_mapping = {}
    questions_text = ""
    
    for i, (source, items) in enumerate(source_groups.items(), 1):
        group_mapping[i] = source
        questions_text += f"\nGroup {i}:\n"
        
        for j, item in enumerate(items):
            questions_text += f"- {item['question']} (cos score: {item['score']})\n"


    prompt = f"""
            User query: "{query}"

            Retrieved questions (grouped by source):
            {questions_text}

            Each question belongs to a source group (e.g., same document or generator). Some questions may be semantically similar because they come from the same source.

            Please rank the TOP 5 source groups by how relevant and helpful their associated questions are for answering the user's query. Within each group, consider the best representative question to assess relevance.

            Your goal is to select and rank the top 5 most useful groups such that the most useful ones are listed first, based on semantic similarity to the user's query.

            IMPORTANT: Only include the 5 MOST RELEVANT group numbers in your ranking. If there are fewer than 5 groups total, include all of them.

            Output only the group numbers in ranked order, separated by commas.
            Example output: 2,1,4,3,5
            """


    try:
        if args.qclusterer == "gpt-4o":
            ranked_groups = gpt4o(prompt)
        elif args.qclusterer == "deepseek":
            ranked_groups = deepseek(prompt)
        elif args.qclusterer == "llama70b":
            try:
                ranked_groups = llama70b(prompt)
            except Exception as e:
                result["error"] = f"Llama70b error: {str(e)}"
                return result
        elif args.qclusterer == "qwen72b":
            try:
                ranked_groups = qwen72b(prompt)
            except Exception as e:
                result["error"] = f"Qwen72b error: {str(e)}"
                return result
        elif args.qclusterer == "qwen7b":
            try:
                ranked_groups = qwen7b(prompt)
            except Exception as e:
                result["error"] = f"Qwen7b error: {str(e)}"
                return result
        elif args.qclusterer == "llama8b":
            try:
                ranked_groups = llama8b(prompt)
            except Exception as e:
                result["error"] = f"Llama8b error: {str(e)}"
                return result
                
        result["ranked_groups"] = ranked_groups
        
        print(f"prompt: {prompt}")
        print(f"ranked_groups: {ranked_groups}")

        try:
            ranked_group_numbers = [int(g.strip()) for g in ranked_groups.split(',')]
            result["ranked_sources"] = []
            
            gt_found = False
            for rank, group_num in enumerate(ranked_group_numbers, 1):
                if group_num in group_mapping:
                    source = group_mapping[group_num]
                    result["ranked_sources"].append((rank, group_num, source))


                    if source == gt_source and not gt_found:
                        gt_found = True
                        result["reciprocal_rank"] = 1.0 / rank
                        
                        if rank <= 1:
                            result["hit_at_1"] = True
                            result["hit_at_3"] = True
                            result["hit_at_5"] = True
                            result["hit_at_10"] = True
                        elif rank <= 3:
                            result["hit_at_3"] = True
                            result["hit_at_5"] = True
                            result["hit_at_10"] = True
                        elif rank <= 5:
                            result["hit_at_5"] = True
                            result["hit_at_10"] = True
                        elif rank <= 10:
                            result["hit_at_10"] = True
                else:
                    result["ranked_sources"].append((rank, group_num, "wrong group number"))
            
        except Exception as e:
            result["error"] = f"ranking result parsing error: {str(e)}"
            result["parsing_error"] = True  # 파싱 에러 플래그 추가
            
    except Exception as e:
        result["error"] = f"OpenAI API call error: {str(e)}"
    
    return result

if not os.path.exists(file_path):
    print(f"file does not exist: {file_path}")
    sys.exit(1)
else:
    df = pd.read_csv(file_path)
    
    max_workers = 100
    
    results = []
    
    # llama70b -> multi-processing X
    if args.qclusterer == "llama70b" or args.qclusterer == "qwen72b" or args.qclusterer == "qwen7b" or args.qclusterer == "llama8b":
        for row_data in tqdm.tqdm(df.iterrows(), total=len(df), desc="query processing"):
            result = process_query(row_data, args.before_eval)
            results.append(result)
            
            idx = result["idx"]
            query = result["query"]
            gt_source = result["gt_source"]
            
            print(f"\noriginal question {idx+1}: {query}")
            print(f"Ground Truth source: {gt_source}")
            
            if "error" in result:
                print(f"error: {result['error']}")
                if "parsing_error" in result and result["parsing_error"]:
                    total_parsing_errors += 1
            else:
                print(f"\ngroup ranking result: {result['ranked_groups']}")
                print("\nranked source groups:")
                
                for rank, group_num, source in result["ranked_sources"]:
                    print(f"{rank}th: Group {group_num} (Source: {source})")
                
                if result["hit_at_1"]:
                    total_hits_at_1 += 1
                    print(f"✓ Ground Truth source '{gt_source}' is in the top 1 result.")
                if result["hit_at_3"]:
                    total_hits_at_3 += 1
                    print(f"✓ Ground Truth source '{gt_source}' is in the top 3 results.")
                if result["hit_at_5"]:
                    total_hits_at_5 += 1
                    print(f"✓ Ground Truth source '{gt_source}' is in the top 5 results.")
                if result["hit_at_10"]:
                    total_hits_at_10 += 1
                    print(f"✓ Ground Truth source '{gt_source}' is in the top 10 results.")
                else:
                    print(f"✗ Ground Truth source '{gt_source}' is not in the top 10 results.")
                
                if result["reciprocal_rank"] > 0:
                    rank = int(1.0 / result["reciprocal_rank"])
                    print(f"Ground Truth source '{gt_source}' rank: {rank} (reciprocal rank: {result['reciprocal_rank']:.4f})")
                else:
                    print(f"Ground Truth source '{gt_source}' is not in the results.")
                
                total_reciprocal_rank += result["reciprocal_rank"]
            
            total_queries += 1
    else:
        # other models -> multi-processing
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_row = {executor.submit(process_query, row_data, args.before_eval): row_data for row_data in df.iterrows()}
            
            for future in tqdm.tqdm(concurrent.futures.as_completed(future_to_row), total=len(future_to_row), desc="query processing"):
                row_data = future_to_row[future]
                try:
                    result = future.result()
                    results.append(result)
                    
                    idx = result["idx"]
                    query = result["query"]
                    gt_source = result["gt_source"]
                    
                    print(f"\noriginal question {idx+1}: {query}")
                    print(f"Ground Truth source: {gt_source}")
                    
                    if "error" in result:
                        print(f"error: {result['error']}")
                        if "parsing_error" in result and result["parsing_error"]:
                            total_parsing_errors += 1
                    else:
                        print(f"\ngroup ranking result: {result['ranked_groups']}")
                        print("\nranked source groups:")
                        
                        for rank, group_num, source in result["ranked_sources"]:
                            print(f"{rank}th: Group {group_num} (Source: {source})")
                        
                        if result["hit_at_1"]:
                            total_hits_at_1 += 1
                            print(f"✓ Ground Truth source '{gt_source}' is in the top 1 result.")
                        if result["hit_at_3"]:
                            total_hits_at_3 += 1
                            print(f"✓ Ground Truth source '{gt_source}' is in the top 3 results.")
                        if result["hit_at_5"]:
                            total_hits_at_5 += 1
                            print(f"✓ Ground Truth source '{gt_source}' is in the top 5 results.")
                        if result["hit_at_10"]:
                            total_hits_at_10 += 1
                            print(f"✓ Ground Truth source '{gt_source}' is in the top 10 results.")
                        else:
                            print(f"✗ Ground Truth source '{gt_source}' is not in the top 10 results.")
                        
                        if result["reciprocal_rank"] > 0:
                            rank = int(1.0 / result["reciprocal_rank"])
                            print(f"Ground Truth source '{gt_source}' rank: {rank} (reciprocal rank: {result['reciprocal_rank']:.4f})")
                        else:
                            print(f"Ground Truth source '{gt_source}' is not in the results.")
                        
                        total_reciprocal_rank += result["reciprocal_rank"]
                    
                    total_queries += 1
                    
                except Exception as exc:
                    print(f"error occurred during processing: {exc}")
    
    if total_queries > 0:
        recall_at_1 = total_hits_at_1 / total_queries
        recall_at_3 = total_hits_at_3 / total_queries
        recall_at_5 = total_hits_at_5 / total_queries
        recall_at_10 = total_hits_at_10 / total_queries
        mrr = total_reciprocal_rank / total_queries
        mrr_at_5 = sum(min(r["reciprocal_rank"], 1.0 if r["hit_at_5"] else 0.0) for r in results) / total_queries
        parsing_error_rate = total_parsing_errors / total_queries if total_queries > 0 else 0  
        
        print("\n=== final evaluation results ===")
        print(f"Recall@1: {recall_at_1:.4f} ({total_hits_at_1}/{total_queries})")
        print(f"Recall@3: {recall_at_3:.4f} ({total_hits_at_3}/{total_queries})")
        print(f"Recall@5: {recall_at_5:.4f} ({total_hits_at_5}/{total_queries})")
        print(f"Recall@10: {recall_at_10:.4f} ({total_hits_at_10}/{total_queries})")
        print(f"MRR: {mrr:.4f}")
        print(f"MRR@5: {mrr_at_5:.4f}")
        print(f"Parsing Errors: {total_parsing_errors}/{total_queries} ({parsing_error_rate:.4f})")  
    else:
        print("\n=== no processed queries, so evaluation metrics cannot be calculated ===")
    
    qclustered_sources = []
    reciprocal_ranks = []
    for result in results:
        if "ranked_sources" in result:
            sources = [source for _, _, source in result["ranked_sources"] if source != "wrong group number"]
            qclustered_sources.append(sources)
            reciprocal_ranks.append(result["reciprocal_rank"])
        else:
            qclustered_sources.append([])
            reciprocal_ranks.append(0)
    
    sorted_results = sorted(results, key=lambda x: x["idx"])
    sorted_qclustered_sources = [qclustered_sources[result["idx"]] for result in sorted_results]
    sorted_reciprocal_ranks = [reciprocal_ranks[result["idx"]] for result in sorted_results]
    
    df['qclustered_sources'] = sorted_qclustered_sources
    df['reciprocal_rank'] = sorted_reciprocal_ranks
    
    output_file = os.path.splitext(file_path)[0] + "_qcluster.csv"
    df.to_csv(output_file, index=False)
    print(f"\nreordered results saved: {output_file}")
    
    