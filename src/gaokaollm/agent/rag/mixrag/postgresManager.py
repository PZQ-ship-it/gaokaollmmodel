import sys
import os
import psycopg2
import json
from src.gaokaollm.model.embedding_model import CustomEmbeddings
from src.gaokaollm.utils.tools import postgres_column_translation 
import traceback
import logging
import re
logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, dbname, user, password, host):
        self.conn = psycopg2.connect(
            dbname=dbname,
            user=user,
            password=password,
            host=host
        )
        self.cur = self.conn.cursor()
        self.embeddings = CustomEmbeddings()

    def search_with_filters(self, year, province, score, query_text, top_k=10):
        # 将输入文本转换为向量
        query_vector = self.embeddings.embed_query(query_text)

        # 先用关键词过滤一遍
        query = """
        SELECT id, year, province_id, university_code, university_name, major_name, min_score, min_rank, subject_requirements, admission_batch, subjection, level, university_type, nature, double_first_class, college985, college211, city_name, website, admission_province_id, vector_vector
        FROM documents_new
        WHERE year = %s AND admission_province_id = %s AND min_score >= %s;
        """
        self.cur.execute(query, (year, province, score))
        results = self.cur.fetchall()

        # 确保 vector_vector 是浮点数列表
        results = [(result[:-1], json.loads(result[-1])) for result in results]

        # 按相似度排序
        results = sorted(results, key=lambda x: self._cosine_similarity(query_vector, x[1]), reverse=True)

        # 返回前 top_k 个结果
        return self._format_results(results[:top_k])

    def search(self, query_text, top_k=10):
        # 将输入文本转换为向量
        query_vector = self.embeddings.embed_query(query_text)

        # 使用 pgvector 进行向量相似性搜索
        query = """
        SELECT id, year, province_id, university_code, university_name, major_name, min_score, min_rank, subject_requirements, admission_batch, subjection, level, university_type, nature, double_first_class, college985, college211, city_name, website, admission_province_id, vector_vector
        FROM documents_new
        ORDER BY vector_vector <-> %s::vector
        LIMIT %s;
        """
        self.cur.execute(query, (query_vector, top_k))
        results = self.cur.fetchall()

        # 确保 vector_vector 是浮点数列表
        results = [(result[:-1], json.loads(result[-1])) for result in results]

        return self._format_results(results)

    def _cosine_similarity(self, vec1, vec2):
        dot_product = sum(p*q for p, q in zip(vec1, vec2))
        magnitude = (sum([val**2 for val in vec1]) * sum([val**2 for val in vec2])) ** 0.5
        if not magnitude:
            return 0
        return dot_product / magnitude

    def _format_results(self, results):
        formatted_results = []
        for result in results:
            formatted_result = {
                "year": result[0][1],
                "province_id": result[0][2],
                "university_code": result[0][3],
                "university_name": result[0][4],
                "major_name": result[0][5],
                "min_score": result[0][6],
                "min_rank": result[0][7],
                "subject_requirements": result[0][8],
                "admission_batch": result[0][9],
                "subjection": result[0][10],
                "level": result[0][11],
                "university_type": result[0][12],
                "nature": result[0][13],
                "double_first_class": "是" if result[0][14] else "否",
                "college985": "是" if result[0][15] else "否",
                "college211": "是" if result[0][16] else "否",
                "city_name": result[0][17],
                "website": result[0][18],
                "admission_province_id": result[0][19]
            }
            formatted_results.append(formatted_result)
        return [self._format_result_string(result) for result in formatted_results]

    def _format_result_string(self, result):
        return ', '.join([f"{postgres_column_translation[key]}:{value}" for key, value in result.items()])

    def close(self):
        self.cur.close()
        self.conn.close()

    def search_university_scores(self, year: str, university: str, major: str = None, other_info: str = None, top_k: int = 10) -> list:
        """
        查询大学分数线信息，结合向量相似度搜索
        
        Args:
            year: 年份
            university: 大学名称
            major: 专业名称，可选
            other_info: 其他信息（用于向量相似度匹配），可选
            top_k: 返回结果数量
            
        Returns:
            list: 分数线信息列表
        """
        try:
            # 基础查询条件
            conditions = ["1=1"]
            params = []
            
            # 添加过滤条件
            if year and "无信息" not in year:
                # 需要考虑 year 中可能带有其他汉字，提取数字出来
                year_num = re.findall(r'\d+', year)
                if year_num:
                    conditions.append("year = %s")
                    params.append(f"{year_num[0]}")
            
            if university:
                conditions.append("university_name LIKE %s")
                params.append(f"%{university}%")
                
            if major and "无信息" not in major:
                conditions.append("major_name LIKE %s")
                params.append(f"%{major}%")

            # 构建基础查询
            query = """
                SELECT 
                    university_name,
                    major_name,
                    year,
                    province_id,
                    min_score,
                    min_rank,
                    admission_batch,
                    vector_vector
                FROM documents_new
                WHERE {}
            """.format(" AND ".join(conditions))
            # 执行基础查询
            self.cur.execute(query, params)
            results = self.cur.fetchall()

            # 如果结果为空，只使用大学名称进行搜索
            if not results:
                query = """
                SELECT 
                    university_name,
                    major_name,
                    year,
                    province_id,
                    min_score,
                    min_rank,
                    admission_batch,
                    vector_vector
                FROM documents_new
                WHERE university_name LIKE %s
                """
                self.cur.execute(query, (f"%{university}%",))
                results = self.cur.fetchall()
            
            
            # 如果有其他信息，使用向量相似度进行二次排序
            if other_info and results:
                # 将其他信息转换为向量
                query_vector = self.embeddings.embed_query(other_info)
                
                # 确保 vector_vector 是浮点数列表
                results = [(result[:-1], json.loads(result[-1])) for result in results]
                
                # 按相似度排序
                results = sorted(results, key=lambda x: self._cosine_similarity(query_vector, x[1]), reverse=True)
            else:
                # 如果没有其他信息，只保留基础信息
                results = [(result[:-1], []) for result in results]

            # 格式化前 top_k 个结果
            formatted_results = []
            for result in results[:top_k]:
                row = result[0]  # 取出基础信息
                result_str = (
                    f"学校：{row[0]}\t"
                    f"专业：{row[1] if row[1] else '所有专业'}\t"
                    f"年份：{row[2]}\t"
                    f"最低分：{row[4] if row[4] else '暂无数据'}\t"
                    f"批次：{row[6] if row[6] else '暂无数据'}"
                )
                formatted_results.append(result_str)

            return formatted_results

        except Exception as e:
            logger.error(f"查询大学分数线失败: {str(e)}")
            traceback.print_exc()
            return []