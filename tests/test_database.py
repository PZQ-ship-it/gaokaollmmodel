import sys
import os
# 获取当前文件的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 计算父目录的路径
parent_dir = os.path.dirname(current_dir)
# 将父目录添加到模块搜索路径中
sys.path.insert(0, parent_dir)
import psycopg2
import json

# from src.gaokaollm.model.embedding_model import CustomEmbeddings
from src.gaokaollm.agent.rag.mixrag.postgresManager import DatabaseManager


def test_query():
    # 数据库连接信息
    dbname = "gaokaodb"
    user = "postgres"
    password = "AIIA2024!"
    host = "localhost"

    # 创建 DatabaseManager 实例
    db_manager = DatabaseManager(dbname, user, password, host)

    # 测试查询
    year = 2022
    province = 1  # 假设 1 是某个省份的 ID
    score = 600
    query_text = "对计算机和半导体感兴趣"

    # 执行带过滤条件的查询
    results = db_manager.search_with_filters(year, province, score, query_text, top_k=10)
    print("带过滤条件的查询结果:")
    for result in results:
        print(result)

    # 执行普通查询
    results = db_manager.search(f"分数600，录取省份为北京市，年份为2022{query_text}", top_k=10)
    print("普通查询结果:")
    for result in results:
        print(result)

    # 关闭数据库连接
    db_manager.close()


def test_search_university_scores():
    dbname = "gaokaodb"
    user = "postgres"
    password = "AIIA2024!"
    host = "localhost"
    db_manager = DatabaseManager(dbname, user, password, host)

    year = "2020"
    university = "清华大学"
    major = "语文教育"
    other_info = "对计算机和半导体感兴趣"

    results = db_manager.search_university_scores(year, university, major, other_info, top_k=10)
    print("大学分数线查询结果:")
    for result in results:
        print(result)

    db_manager.close()

if __name__ == '__main__':
    # test_query()
    test_search_university_scores()