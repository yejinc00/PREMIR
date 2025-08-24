from dataclasses import dataclass
import tyro
import os
import json
import base64
import time
import re
from openai import OpenAI
from openai import RateLimitError
from dotenv import load_dotenv
import glob
from pathlib import Path
from typing import Dict
import numpy as np
import datetime
from tqdm import tqdm
import multiprocessing as mp
from functools import partial
from concurrent.futures import ThreadPoolExecutor, as_completed

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

@dataclass
class Config:
    dataset_type: str = "vidoseek" # vidoseek, realmmrag
    llm_model: str = "gpt-4o-mini"
    lang: str = "en" # en, korean, ch
    is_debug: bool = True

    def __post_init__(self):
        self.parsed_dir = f"../data/{self.dataset_type}/parsed" 


def get_prompt(cfg):
    return """
You are given an image that represents part of a document, such as a figure, table, chart, or diagram.

Your task is to generate a clear, informative, and self-contained caption that describes:
1. What kind of image this is (e.g., chart, table, photograph, infographic) — provide a high-level description.
2. The detailed content within the image, including specific values, trends, comparisons, categories, or key insights, if applicable.

If the image contains a data visualization (e.g., a chart or table), describe the type of data, major trends, significant differences, or any notable patterns.

Avoid referring to the image as "this image" or using phrases like "shown here." Just write the caption as if it were placed directly below the image.
"""

def get_prompt_korean(cfg):
    return """
당신에게는 문서의 일부를 나타내는 이미지(예: 도표, 표, 차트, 다이어그램 등)가 주어집니다.

당신의 임무는 다음을 명확하고, 정보가 풍부하며, 독립적인 캡션으로 작성하는 것입니다:
1. 이 이미지가 어떤 종류의 이미지인지(예: 차트, 표, 사진, 인포그래픽 등) — 상위 수준에서 설명해 주세요.
2. 이미지 내에 포함된 구체적인 내용(특정 값, 경향, 비교, 범주, 주요 인사이트 등)을 자세히 설명해 주세요.

만약 이미지가 데이터 시각화(예: 차트나 표)라면, 데이터의 유형, 주요 경향, 의미 있는 차이, 주목할 만한 패턴 등을 설명해 주세요.

"이 이미지" 또는 "여기에 나타난"과 같은 표현은 사용하지 말고, 캡션이 이미지 바로 아래에 위치한다고 가정하고 자연스럽게 작성해 주세요.
"""

def get_prompt_chinese(cfg):
    return """
你将获得一张代表文档部分内容的图片，例如图表、表格、图示或示意图。

你的任务是生成一个清晰、信息丰富且自洽的图片说明，内容包括：
1. 这是一种什么类型的图片（例如：图表、表格、照片、信息图等）——请给出高层次的描述。
2. 图片中的详细内容，包括具体数值、趋势、对比、类别或主要见解（如适用）。

如果图片包含数据可视化（如图表或表格），请描述数据类型、主要趋势、显著差异或任何值得注意的模式。

请避免使用"该图片"或"如图所示"等表达方式。直接撰写说明，仿佛该说明就放在图片正下方一样。
"""


def encode_image(image_path):
    """Encode image to base64"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def create_gpt_message(base64_image, prompt, cfg):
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
            messages = create_gpt_message(base64_image, prompt, cfg)
            response = client.chat.completions.create(
                model=cfg.llm_model,
                messages=messages,
                max_tokens=4096
            )
            return response
        except RateLimitError as e:
            if attempt == retries - 1:
                raise e
            print(f"Rate limit reached. Waiting {delay} seconds...")
            time.sleep(delay)
            continue

def generate_text_from_image(image_path, cfg):
    base64_image = encode_image(image_path)
    if cfg.lang == "korean":
        prompt = get_prompt_korean(cfg)
    elif cfg.lang == "cn":
        prompt = get_prompt_chinese(cfg)
    else:
        prompt = get_prompt(cfg)
    response = make_openai_request(base64_image, prompt, cfg)
    content = response.choices[0].message.content.strip()
    return content


def process_single_image(img_info, cfg):
    full_img_path, match_text = img_info
    caption = generate_text_from_image(full_img_path, cfg)
    return f"[Multi-modal Caption]: {caption}"


def process_markdown_file(md_path: str, cfg: Config):
    output_path = os.path.join(cfg.parsed_dir, os.path.basename(md_path).replace(".md", ".txt"))
    print(f"\nProcessing file: {os.path.basename(md_path)}")
    
    # Read markdown file
    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find image tags
    img_pattern = r'!\[.*?\]\(images/[^)]+\)'
    matches = list(re.finditer(img_pattern, content))
    
    if not matches:
        print("  - No images found")
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return
    print(f"  - Number of images found: {len(matches)}")
    
    # Collect image information
    image_infos = []
    for match in matches:
        img_tag = match.group(0)
        img_path = re.search(r'\(images/([^)]+)\)', img_tag).group(1)
        full_img_path = os.path.join(os.path.dirname(md_path), 'images', img_path)
        if os.path.exists(full_img_path):
            image_infos.append((full_img_path, img_tag))
    
    if not image_infos:
        print("  - No processable images found")
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return
    print(f"  - Number of processable images: {len(image_infos)}")
    
    # Parallel processing
    process_func = partial(process_single_image, cfg=cfg)
    captions = []
    
    with ThreadPoolExecutor(max_workers=60) as executor:
        futures = {executor.submit(process_func, img_info): img_info for img_info in image_infos}
        for i, future in enumerate(as_completed(futures), 1):
            img_info = futures[future]
            caption = future.result()
            captions.append((img_info[1], caption))
            print(f"    ✓ Image processing completed ({i}/{len(image_infos)}): {os.path.basename(img_info[0])}")
    
    # Apply results
    new_content = content
    for original_tag, caption in captions:
        new_content = new_content.replace(original_tag, caption)
    
    # Save results
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print(f"  - File processing completed: {os.path.basename(output_path)}")


def main(cfg: Config):
    # Create output directory
    os.makedirs(cfg.parsed_dir, exist_ok=True)
    
    # Find all .md files
    md_files = glob.glob(os.path.join(cfg.parsed_dir, "**/*.md"), recursive=True)
    
    if cfg.is_debug:
        md_files = md_files[:500]
    
    if not md_files:
        print(f"\nNo markdown files found: {cfg.parsed_dir}")
        return
    
    print(f"\nTotal {len(md_files)} markdown files found")
    
    # Set process pool size based on CPU core count
    num_processes = mp.cpu_count()
    print(f"Process pool size: {num_processes}")
    
    # Parallel processing using process pool
    with mp.Pool(num_processes) as pool:
        process_func = partial(process_markdown_file, cfg=cfg)
        list(tqdm(pool.imap(process_func, md_files), total=len(md_files), desc="Overall progress"))
    
    print("\nAll files processing completed")



if __name__ == "__main__":
    try:
        cfg = tyro.cli(Config)
        start_time = time.time()  # Record start time
        main(cfg)
        end_time = time.time()    # Record end time
        elapsed = end_time - start_time
        print(f"\n{'='*80}\n[Execution Time] {elapsed:.3f} seconds ({elapsed * 1000:.0f} ms)\n{'='*80}")

    except Exception as e:
        print(f"\n{'='*80}\n[Configuration Initialization Error]\n{str(e)}\n{'='*80}")