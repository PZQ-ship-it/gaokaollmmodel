import argparse
import os
import sys

current_path = os.path.dirname(os.path.abspath(__file__))
# 获取上级文件的路径
parent_path = os.path.dirname(current_path)
# 获取上上级目录的路径
grandparent_path = os.path.dirname(os.path.dirname(current_path))
# 将上上级目录添加到sys.path
sys.path.insert(0, parent_path)
sys.path.insert(1, grandparent_path)
sys.path.insert(2, current_path)


from src.gaokaollm.utils.tools import read_csv_and_store_document
from src.gaokaollm.agent.rag.mixrag.database_faiss import VectorDatabaseConfig
from src.gaokaollm.agent.rag.mixrag.manager import VectorDatabaseManager
from src.gaokaollm.agent.rag.mixrag.vector_database_base import VectorDatabaseTypeEnum


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, help='分数线csv数据路径')

    args = parser.parse_args()

    dim = 1024
    data_list = read_csv_and_store_document(args.data_path)
    # data_list = data_list[0: 10]
    # print(len(data_list))

    # database_config = VectorDatabaseConfig(
    #     text_information_list=data_list,
    #     vector_size=dim,
    # )

    database_config = VectorDatabaseConfig(
        database_name="admission_scores_cn",  # 数据库名称
        vector_size=dim,  # 向量维度
        k=5,  # 检索的k值
        vector_database_type=VectorDatabaseTypeEnum.IMMUTABLE_FAISS  # 数据库类型
    )

    VectorDatabaseManager.create_database(database_config, data_list)
    admission_scores_cn = VectorDatabaseManager.get_database("admission_scores_cn")
    content, metadata = admission_scores_cn.search("清华大学")

    for i in range(len(content)):
        print(f'--------------{i}----------')
        print(content[i], '---', metadata[i])
