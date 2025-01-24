import sys
import os

# 获取当前文件的绝对路径，然后找到它的父级目录（即项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.agent.rag.mixrag.manager import VectorDatabaseManager

admission_scores_database = VectorDatabaseManager.get_database("admission_scores_cn")
query = "清华大学在哪里"

retriever_result_list, metadata = admission_scores_database.search(query=query)
print('======retriever_result_list========')
print(retriever_result_list)