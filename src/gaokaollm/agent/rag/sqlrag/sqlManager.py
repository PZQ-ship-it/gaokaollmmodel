import re
import pandas as pd
import pymysql
import os, csv
from datetime import datetime
import threading
from src.gaokaollm.agent.config.settings import TRACKING_FILE_PATH

class SqlManager:

    @staticmethod
    def extract_sql_code(input_string:str)-> str:
        match = re.search(r'```sql(.*?)```', input_string, re.DOTALL)
        if match:
            # 如果找到匹配项，返回提取的 SQL 代码
            return match.group(1).strip()
        else:
            # 如果没有找到 SQL 代码块，直接返回原始输入
            return input_string
    
    @staticmethod
    def execute_sql_query_to_str(
            host: str,
            port: int,
            user: str,
            password: str,
            database: str,
            query: str
    ):
        # 连接到 MySQL 数据库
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
        # 通过列名动态生成列表
        df_list = [','.join([f"{column_en_zh_mapping[col]}:{row[col]}" for col in df.columns]) for _, row in df.iterrows()]
        return df_list

    @staticmethod
    def save_user_query_data(question, sql) -> None:
        def exec_task():
            date: str = str(datetime.now().date()).replace('-', '').replace("\n", "")
            filename = f"user_query_data_{date}.csv"

            user_query_data_dir = os.path.join(TRACKING_FILE_PATH, 'user_query_data')
            os.makedirs(user_query_data_dir, exist_ok=True)
            # 打开 CSV 文件并设置为追加模式 ('a')
            with open(os.path.join(user_query_data_dir, filename), mode='a', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                # print(question)
                writer.writerow([question, sql])
        threading.Thread(target=exec_task).start()


column_en_zh_mapping = {
    'province_id': '省份ID',
    'province_name': '省份名称',
    'created_at': '创建时间',
    'updated_at': '更新时间',
    
    'id': '录取主键',
    'year': '年份',
    'university_code': '院校代码',
    'major_id': '专业ID',
    'min_score': '最低分',
    'min_rank': '最低位次',
    'subject_requirements': '选科要求',
    'admission_batch': '录取批次',
    'admission_province_id': '录取线所在省份ID',
    
    'major_name': '专业名称',
    
    'university_name': '院校名称',
    'subjection': '隶属',
    'level': '办学层次',
    'university_type': '办学类型',
    'nature': '学校性质',
    'double_first_class': '是否为双一流',
    'college985': '是否为 985 工程院校',
    'college211': '是否为 211 工程院校',
    'website': '官方网站',
    'city_id': '院校所在的城市ID',
    
    'city_name': '城市名称',
    
    'ethnicity_id': '民族ID',
    'ethnicity_name': '民族名称',
}

