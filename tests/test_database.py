import sys
import os
import psycopg2
import pymysql
import json

# 获取当前文件的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 计算父目录的路径
parent_dir = os.path.dirname(current_dir)
# 将父目录添加到模块搜索路径中
sys.path.insert(0, parent_dir)

# from src.gaokaollm.model.embedding_model import CustomEmbeddings
from src.gaokaollm.agent.rag.mixrag.postgresManager import DatabaseManager
from src.gaokaollm.agent.config.settings import MYSQL_DB, MYSQL_HOST, MYSQL_PASSWORD, MYSQL_PORT, MYSQL_USER, POSTGRES_PASSWORD, POSTGRES_HOST, POSTGRES_DB, POSTGRES_USER
from src.gaokaollm.agent.rag.sqlrag.sqlManager import SqlManager
from src.gaokaollm.utils.Logger import logger

def get_data_count(db_manager):
    query = "SELECT COUNT(*) FROM admission_scores;"
    db_manager.cur.execute(query)
    count = db_manager.cur.fetchone()[0]
    return count

def get_admission_province_id_range_mysql():
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DB,
        port=MYSQL_PORT
    )
    cursor = connection.cursor()
    query = "SELECT MIN(admission_province_id), MAX(admission_province_id) FROM admission_scores;"
    cursor.execute(query)
    min_id, max_id = cursor.fetchone()
    cursor.close()
    connection.close()
    return min_id, max_id

def get_all_tables_mysql():
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DB,
        port=MYSQL_PORT
    )
    cursor = connection.cursor()
    query = "SHOW TABLES;"
    cursor.execute(query)
    tables = cursor.fetchall()
    cursor.close()
    connection.close()
    return tables

def get_table_columns(table_name):
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DB,
        port=MYSQL_PORT
    )
    cursor = connection.cursor()
    query = f"SHOW COLUMNS FROM {table_name};"
    cursor.execute(query)
    columns = cursor.fetchall()
    cursor.close()
    connection.close()
    return [column[0] for column in columns]

def get_score_range_for_year_and_province(year, admission_province_id):
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DB,
        port=MYSQL_PORT
    )
    cursor = connection.cursor()
    query = f"SELECT MIN(min_score), MAX(min_score) FROM admission_scores WHERE year = {year} AND min_score <= 700 AND admission_province_id = {admission_province_id};"
    cursor.execute(query)
    min_score, max_score = cursor.fetchone()
    cursor.close()
    connection.close()
    return min_score, max_score

def get_university_admission_count(year, university_code, admission_province_id):
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DB,
        port=MYSQL_PORT
    )
    cursor = connection.cursor()
    query = f"SELECT COUNT(*) FROM admission_scores WHERE year = {year} AND university_code = {university_code} AND admission_province_id = {admission_province_id};"
    cursor.execute(query)
    count = cursor.fetchone()[0]
    cursor.close()
    connection.close()
    return count

def test_query():
    with open("log.txt", "w") as log_file:
        # # 获取 admission_scores 表的表头
        # columns = get_table_columns('admission_scores')
        # log_file.write(f"admission_scores 表的表头: {', '.join(columns)}\n")

        # 遍历 year 从 2021 到 2024 和 admission_province_id 从 1 到 11，获取每个省份每年的分数范围
        for year in range(2021, 2025):
            for province_id in range(1, 12):
                min_score, max_score = get_score_range_for_year_and_province(year, province_id)
                log_file.write(f"年份 {year} 省份编码 {province_id} 的数据的分数范围: {min_score} - {max_score}\n")
        
        # 获取 2021 到 2024 年北大和清华在省份 1、2、10 的招生表项数目
        university_codes = {'北京大学': 10001, '清华大学': 10003}
        provinces = [1, 2, 10]
        for year in range(2021, 2025):
            for university_name, university_code in university_codes.items():
                for province_id in provinces:
                    count = get_university_admission_count(year, university_code, province_id)
                    log_file.write(f'{university_name} 在年份 {year} 省份编码 {province_id} 的招生表项数目: {count}\n')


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