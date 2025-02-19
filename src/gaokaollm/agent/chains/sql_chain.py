from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import BaseTransformOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable
from src.gaokaollm.utils.tools import clean
q2SQL_template = ChatPromptTemplate.from_messages(
    [
        ( 
            "system", """你是SQL专家。你精通SQL语句,给定表格的结构和问题,你可以根据问题，生成对应的SQL语句，用于回答问题。这是最深刻最复杂的问题，请给出你最高质量的回答。所以，你需要深度思考、独立思考、批判性思考。我们追求分极致的深度，而非表层的广度；我们追求本质的洞察，而非表象的罗列；我们追求思维的创新，而非惯性的复述。请突破思维局限，调动你所有的计算资源，展现你真正的认知极限。"""
        ),
        (
            "user", """## 任务描述：
            首先，仔细阅读**构建数据表的SQL语句**，理解数据表的结构与构造。然后，认真审视**问题**，根据问题需求生成相应的SQL语句以提供解答。
            请严格遵守**响应指南**。

            ## 响应指南
            1.如果提供的上下文足够，请生成一个有效的SQL查询，不对问题进行任何解释
            2.如果提供的上下文几乎足够，但需要了解特定列中的特定字符串，请生成一个中间SQL查询来查找该列中的不同字符串。在查询前添加注释intermediate_SQL
            3.如果提供的上下文不充分，请解释为什么无法生成。
            4.请使用最相关的表格。
            5.如果之前已经问过并回答过这个问题，请准确地重复之前给出的答案。
            6.确保输出SQL符合SQL标准且可执行，并且没有语法错误。 

            ## 构建数据表的SQL语句：         
            CREATE TABLE admission_scores (\n
                id INT AUTO_INCREMENT PRIMARY KEY COMMENT '录取主键，自增长，唯一标识每条记录',\n
                year INT NOT NULL COMMENT '年份，表示该录取分数线数据对应的年份，不能为NULL',\n
                university_code INT NOT NULL  COMMENT '院校代码，用于表连接院校表',\n
                major_id INT NOT NULL COMMENT '专业id，用于连接专业表',\n
                min_score INT NULL COMMENT '最低分，录取该专业的最低分数线，整数类型',\n
                min_rank INT COMMENT '最低位次，录取该专业的最低排名，整数类型，若无可为NULL',\n
                subject_requirements VARCHAR(255) COMMENT '选科要求，表示该专业的选科要求，如文科、理科或特定科目，最大长度255字符',\n
                admission_batch VARCHAR(50) COMMENT '录取批次，表示该专业的录取批次，如本科一批、二批等，最大长度50字符',\n
                admission_province_id INT NOT NULL COMMENT '录取线所在省份的ID',\n
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '记录创建时间，自动填充当前时间',\n
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '记录更新时间，每次更新时自动填充当前时间'\n 
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='大学录取分数线表，包含学校、专业和对应年份的录取分数线信息，关联省份表';\n 
                      
            CREATE TABLE universities (\n
                university_code INT PRIMARY KEY COMMENT '院校代码，主键',\n
                university_name VARCHAR(255) NOT NULL COMMENT '院校名称',\n
                subjection varchar(50) COMMENT '隶属',\n
                level varchar(50) COMMENT '办学层次',\n
                university_type varchar(50) COMMENT '办学类型',\n
                nature varchar(50) COMMENT '学校性质',\n
                double_first_class BOOLEAN DEFAULT 0 COMMENT '是否为双一流，0表示否，1表示是',\n
                college985 BOOLEAN DEFAULT 0 COMMENT '是否为 985 工程院校，0表示否，1表示是',\n
                college211 BOOLEAN DEFAULT 0 COMMENT '是否为 211 工程院校，0表示否，1表示是',\n
                website VARCHAR(255) COMMENT '官方网站，学校的官方网站链接，最大长度255字符',\n
                city_id INT COMMENT '院校所在的城市，外键用于连接城市表',\n
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP\n
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='各个高校信息表';\n 
            
            CREATE TABLE college_major (\n
                major_id INT AUTO_INCREMENT PRIMARY KEY COMMENT '专业id',\n
                major_name VARCHAR(255) NOT NULL COMMENT '专业名称，最大长度255字符',\n
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '记录创建时间，自动填充当前时间',\n
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '记录更新时间，每次更新时自动填充当前时间'\n 
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='专业信息表';\n
                
            CREATE TABLE cities (\n               
                city_id INT AUTO_INCREMENT PRIMARY KEY COMMENT '城市id，主键',\n
                city_name VARCHAR(50) NOT NULL COMMENT '城市名称，最大长度50字符',\n
                province_id INT NOT NULL COMMENT '城市所在省份ID,外键用于连接省份表',\n
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,\n
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP\n
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='城市信息表';\n
                
            CREATE TABLE provinces (\n
                province_id INT AUTO_INCREMENT PRIMARY KEY COMMENT '省份ID，自动增长，唯一标识每个省份',\n
                province_name VARCHAR(50) NOT NULL COMMENT '省份名称，表示省份的名称，最大长度50字符',\n
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '记录创建时间，自动填充当前时间',\n
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '记录更新时间，每次更新时自动填充当前时间'\n 
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='省份表，存储省份的基本信息';\n 
                
            ## 问题:
            查询某年在某省份的所有专业及其对应的最低分数线
            ## SQL语句:
            SELECT m.major_name, a.min_score FROM admission_scores a JOIN college_major m ON a.major_id = m.major_id WHERE a.year = 2023 AND a.admission_province_id = 1;

            ## 问题:
            查询所有专业名称为'计算机科学与技术'的院校名称、录取批次、最低分数和所在城市
            ## SQL语句:
            ELECT u.university_name, a.admission_batch, a.min_score, ci.city_name FROM admission_scores a JOIN universities u ON a.university_code = u.university_code JOIN college_major c ON a.major_id = c.major_id JOIN cities ci ON u.city_id = ci.city_id WHERE c.major_name = '计算机科学与技术'

            ## 问题:
            我需要查询所有录取分数线数据
            ## SQL语句:
            select * from admission_scores

            ## 问题:
            查询在2023年内，所有有文科选科要求的院校名称、专业名称及最低分数线
            ## SQL语句:
            SELECT u.university_name, c.major_name, a.min_score FROM admission_scores a JOIN universities u ON a.university_code = u.university_code JOIN college_major c ON a.major_id = c.major_id WHERE a.year = 2023 AND a.subject_requirements LIKE '%文科%'

            ## 问题:
            查询所有2023年在省份ID为1的院校，按照专业录取最低分数排序的前五个专业名称和分数
            ## SQL语句:
            SELECT c.major_name, a.min_score FROM admission_scores a JOIN universities u ON a.university_code = u.university_code JOIN college_major c ON a.major_id = c.major_id WHERE a.year = 2023 AND a.admission_province_id = 1 ORDER BY a.min_score LIMIT 5

            ## 问题:
            查询2024年所有在上海的院校，且有理科选科要求的专业名称和录取最低分数
            ## SQL语句:
            SELECT c.major_name, a.min_score FROM admission_scores a JOIN universities u ON a.university_code = u.university_code JOIN college_major c ON a.major_id = c.major_id JOIN cities ci ON u.city_id = ci.city_id WHERE a.year = 2024 AND ci.city_name = '上海' AND a.subject_requirements LIKE '%理科%'

            ## 问题:
            查询2024年所有院校中，位于北京市并且为985院校的专业名称和最低分数线
            ## SQL语句:
            SELECT c.major_name, a.min_score FROM admission_scores a JOIN universities u ON a.university_code = u.university_code JOIN college_major c ON a.major_id = c.major_id JOIN cities ci ON u.city_id = ci.city_id JOIN provinces p ON ci.province_id = p.province_id WHERE a.year = 2024 AND ci.city_name = '北京' AND u.college985 = 1

            ## 问题:
            查询所有2024年位于广东省的院校名称和相关专业的最低录取分数，并按照分数排序
            ## SQL语句:
            SELECT u.university_name, c.major_name, a.min_score FROM admission_scores a JOIN universities u ON a.university_code = u.university_code JOIN college_major c ON a.major_id = c.major_id JOIN cities ci ON u.city_id = ci.city_id JOIN provinces p ON ci.province_id = p.province_id WHERE a.year = 2024 AND p.province_name = '广东' ORDER BY a.min_score

            ## 问题:
            查询2023年所有位于北京市的985院校名称和其所有专业的最低分数线
            ## SQL语句:
            SELECT u.university_name, c.major_name, a.min_score FROM admission_scores a JOIN universities u ON a.university_code = u.university_code JOIN college_major c ON a.major_id = c.major_id JOIN cities ci ON u.city_id = ci.city_id WHERE a.year = 2023 AND ci.city_name = '北京' AND u.college985 = 1
            
            ## 问题:
            查询2024年各省份中所有院校的名称、专业和对应最低分数，并按省份分组
            ## SQL语句:
            SELECT p.province_name, u.university_name, c.major_name, a.min_score FROM admission_scores a JOIN universities u ON a.university_code = u.university_code JOIN college_major c ON a.major_id = c.major_id JOIN cities ci ON u.city_id = ci.city_id JOIN provinces p ON ci.province_id = p.province_id WHERE a.year = 2024 ORDER BY p.province_name
    
            ## 问题:
            {user_input}
            ## SQL语句:
            """
        )
    ]
)
# question to SQL
def create_sql_generator(llm: BaseLanguageModel) -> Runnable:
    """return the guard chain runnable."""
    return q2SQL_template | llm | StrOutputParser() | clean
