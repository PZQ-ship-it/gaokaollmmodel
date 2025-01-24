import sys
import os
# 获取当前文件的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 计算父目录的路径
parent_dir = os.path.dirname(current_dir)
# 将父目录添加到模块搜索路径中
sys.path.insert(0, parent_dir)

# 现在可以使用 from model.embedding_model import CustomEmbeddings
# from model.embedding_model import CustomEmbeddings

import numpy as np
# from vector.database_langchain import DatabaseManager, DatabaseConfig, Database
from src.gaokaollm.utils.tools import read_csv_and_store_document

if __name__ == '__main__':
    dim = 1024
    data_list = read_csv_and_store_document(r'/home/ubuntu/code/gaokaollmmodel/data/admission_scores_data.csv')
    
    print(len(data_list))

    # database_config = DatabaseConfig(
    #     text_information_list=data_list,
    #     vector_size= dim,
    # )
    # DatabaseManager.create_database("test", database_config)
    # database_test: Database = DatabaseManager.get_database("test")
    # res_dict = database_test.customSearch("你好", 5)

    # print(res_dict)

