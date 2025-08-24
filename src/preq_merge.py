import json
import os
import tyro
from dataclasses import dataclass



@dataclass
class Config:
    dataset_type: str = "vidoseek"
    max_preq_num: int = 50

    def __post_init__(self):
        self.dataset_dir: str = f"../data/{self.dataset_type}"
        



def main(cfg: Config) -> str:
    merged_data = []
    
    # Generate file paths
    file_types = ["MQ", "TQ", "VQ"]
    
    for file_type in file_types:
        file_path = os.path.join(cfg.dataset_dir, f"{cfg.dataset_type}_{file_type}_{cfg.max_preq_num}.jsonl")
        
        if not os.path.exists(file_path):
            print(f"Warning: {file_path} does not exist. Skipping.")
            continue
            
        print(f"Processing: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip(): 
                    data = json.loads(line)
                    if 'question' in data and 'source' in data:
                        merged_data.append({
                            'question': data['question'],
                            'source': data['source']
                        })
    
    # Generate output file path
    output_path = os.path.join(cfg.dataset_dir, f"{cfg.dataset_type}_VQTQMQ_{cfg.max_preq_num}.jsonl")
    
    # Save merged data to file
    with open(output_path, 'w', encoding='utf-8') as out_file:
        for item in merged_data:
            out_file.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"Merge completed: {len(merged_data)} items saved to {output_path}")



if __name__ == "__main__":
    cfg = tyro.cli(Config)
    main(cfg)