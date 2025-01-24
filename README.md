# 高考大模型模型端

### python版本
3.10.15

### 数据库
```sql
-- 省份表
CREATE TABLE provinces (
    province_id INT AUTO_INCREMENT PRIMARY KEY COMMENT '省份ID，自动增长，唯一标识每个省份',
    province_name VARCHAR(50) NOT NULL COMMENT '省份名称，表示省份的名称，最大长度50字符',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '记录创建时间，自动填充当前时间',
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '记录更新时间，每次更新时自动填充当前时间'
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='省份表，存储省份的基本信息';

-- 高校招生表
CREATE TABLE admission_scores (
    id INT AUTO_INCREMENT PRIMARY KEY COMMENT '主键，自增长，唯一标识每条记录',
    year INT NOT NULL COMMENT '年份，表示该录取分数线数据对应的年份，不能为NULL',
    university_province INT NOT NULL COMMENT '大学所在省份的ID',
    university_code VARCHAR(20) NOT NULL COMMENT '院校代码，学校的唯一标识代码，最大长度20字符',
    university_name VARCHAR(255) NOT NULL COMMENT '学校名称，表示招生的学校名称，最大长度255字符',
    major_name VARCHAR(255) NOT NULL COMMENT '专业名称，表示该招生计划对应的专业，最大长度255字符',
    min_score INT NOT NULL COMMENT '最低分，录取该专业的最低分数线，整数类型',
    min_rank INT COMMENT '最低位次，录取该专业的最低排名，整数类型，若无可为NULL',
    subject_requirements VARCHAR(255) COMMENT '选科要求，表示该专业的选科要求，如文科、理科或特定科目，最大长度255字符',
    admission_batch VARCHAR(50) COMMENT '录取批次，表示该专业的录取批次，如本科一批、二批等，最大长度50字符',
    subjection varchar(50) COMMENT '隶属',
    level varchar(50) COMMENT '办学层次',
    type varchar(50) COMMENT '办学类型',
    nature varchar(50) COMMENT '学校性质',
    is_double_first_class BOOLEAN DEFAULT 0 COMMENT '是否为双一流，0表示否，1表示是',
    is_985 BOOLEAN DEFAULT 0 COMMENT '是否为 985 工程院校，0表示否，1表示是',
    is_211 BOOLEAN DEFAULT 0 COMMENT '是否为 211 工程院校，0表示否，1表示是',
    city VARCHAR(100) COMMENT '城市，表示学校所在的城市，最大长度100字符',
    website VARCHAR(255) COMMENT '官方网站，学校的官方网站链接，最大长度255字符',
    admission_province_id INT NOT NULL COMMENT '录取线所在省份的ID',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '记录创建时间，自动填充当前时间',
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '记录更新时间，每次更新时自动填充当前时间'
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='大学录取分数线表，包含学校、专业和对应年份的录取分数线信息，关联省份表';
```