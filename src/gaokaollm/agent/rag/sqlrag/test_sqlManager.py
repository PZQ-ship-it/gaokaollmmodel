import re
import pandas as pd
import pymysql
import os, csv
from datetime import datetime
import threading
from src.gaokaollm.agent.config.settings import (
    TRACKING_FILE_PATH,
    TEST_MYSQL_HOST, TEST_MYSQL_PORT, TEST_MYSQL_USER, 
    TEST_MYSQL_PASSWORD, TEST_MYSQL_DB
)
from src.gaokaollm.agent.rag.sqlrag.sqlManager import SqlManager, column_en_zh_mapping

class TestSqlManager:
    """测试环境的SQL管理器，连接到测试数据库"""

    @staticmethod
    def extract_sql_code(input_string:str)-> str:
        """提取SQL代码的方法，与生产环境相同"""
        return SqlManager.extract_sql_code(input_string)
    
    @staticmethod
    def execute_sql_query_to_str(
            host: str = TEST_MYSQL_HOST,
            port: int = TEST_MYSQL_PORT,
            user: str = TEST_MYSQL_USER,
            password: str = TEST_MYSQL_PASSWORD,
            database: str = TEST_MYSQL_DB,
            query: str = ""
    ):
        """执行SQL查询，默认使用测试环境配置"""
        # 连接到测试MySQL数据库
        conn = pymysql.connect(host=host, port=port, user=user, password=password, database=database)
        cursor = conn.cursor()

        # 执行 SQL 查询
        cursor.execute(query)

        # 获取查询结果
        results = cursor.fetchall()

        # 获取列名
        column_names = [desc[0] for desc in cursor.description]

        # 将结果转换为 DataFrame
        df = pd.DataFrame(results, columns=column_names)

        conn.close()

        return df
    
    @staticmethod
    def execute_pd_to_list(df: pd.DataFrame):
        """转换DataFrame到列表的方法，与生产环境相同"""
        return SqlManager.execute_pd_to_list(df)

    @staticmethod
    def save_user_query_data(question, sql) -> None:
        """保存用户查询数据到测试专用目录"""
        def exec_task():
            date: str = str(datetime.now().date()).replace('-', '').replace("\n", "")
            filename = f"test_user_query_data_{date}.csv"  # 添加test_前缀

            # 创建测试专用目录
            user_query_data_dir = os.path.join(TRACKING_FILE_PATH, 'test_user_query_data')
            os.makedirs(user_query_data_dir, exist_ok=True)
            
            # 打开 CSV 文件并设置为追加模式 ('a')
            with open(os.path.join(user_query_data_dir, filename), mode='a', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow([question, sql])
        
        threading.Thread(target=exec_task).start()

    @staticmethod
    def execute_query_with_defaults(query: str) -> pd.DataFrame:
        """使用测试环境默认参数执行查询的便捷方法"""
        return TestSqlManager.execute_sql_query_to_str(
            host=TEST_MYSQL_HOST,
            port=TEST_MYSQL_PORT,
            user=TEST_MYSQL_USER,
            password=TEST_MYSQL_PASSWORD,
            database=TEST_MYSQL_DB,
            query=query
        )