import sys
import os

# 获取当前文件的绝对路径，然后找到它的父级目录（即项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.model.rerank_model import CustomReranker

def test_rerank():
    reranker = CustomReranker()
    query = "What is the capital of France?"
    passages = ["Paris is the capital of France.", "Berlin is the capital of Germany."]
    
    # Method 0: Calculate scores of sentence pairs
    sentence_pairs = [[query, passage] for passage in passages]
    scores = reranker.compute_score(sentence_pairs)
    print("Scores:", scores)
    
    # Method 1: Rerank passages
    rerank_results = reranker.rerank(query, passages)
    print("Rerank Results:", rerank_results)

if __name__ == '__main__':
    test_rerank()