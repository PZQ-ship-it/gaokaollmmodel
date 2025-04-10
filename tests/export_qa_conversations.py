#!/usr/bin/env python3
# filepath: /home/ubuntu/code/pzq/gaokaollmmodel/tests/export_qa_conversations.py
import os
import sys
import pymysql
import datetime
import argparse
from collections import defaultdict
from rich.console import Console
from rich.progress import Progress
from rich.prompt import Prompt, IntPrompt
from rich.table import Table

# 获取当前文件的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 计算父目录的路径
parent_dir = os.path.dirname(current_dir)
# 将父目录添加到模块搜索路径中
sys.path.insert(0, parent_dir)

# 导入MySQL连接配置
from src.gaokaollm.agent.config.settings import MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_PORT

# 创建控制台对象
console = Console()

def export_qa_conversations(database_name="gaokao_llm", table_name="llm_contents", 
                           export_mode="qa_pairs", month_filter=None):
    """
    按conversation_id聚类，按question_and_answer_id配对导出问答数据
    
    参数:
    - database_name: 数据库名称
    - table_name: 表名称
    - export_mode: 导出模式，可选值：
        - "qa_pairs": 导出完整问答对
        - "questions_only": 只导出问题
    - month_filter: 月份过滤，格式为(年, 月)的元组，例如(2025, 4)
    """
    try:
        # 创建进度条
        with Progress() as progress:
            task = progress.add_task("[cyan]导出问答对话...", total=100)
            
            # 连接数据库
            progress.update(task, advance=10, description="[cyan]连接数据库...")
            connection = pymysql.connect(
                host=MYSQL_HOST,
                user=MYSQL_USER,
                password=MYSQL_PASSWORD,
                database=database_name,
                port=MYSQL_PORT
            )
            cursor = connection.cursor(pymysql.cursors.DictCursor)
            
            # 查询所有记录
            progress.update(task, advance=10, description="[cyan]查询数据...")
            
            # 构建查询条件
            where_clause = []
            params = []
            
            # 内容类型过滤
            if export_mode == "questions_only":
                where_clause.append("content_type = 1")
            
            # 月份过滤
            if month_filter:
                year, month = month_filter
                where_clause.append("YEAR(created_at) = %s AND MONTH(created_at) = %s")
                params.extend([year, month])
            
            # 组合WHERE子句
            sql_where = " WHERE " + " AND ".join(where_clause) if where_clause else ""
            
            # 执行查询
            query = f"""
                SELECT * FROM {table_name} 
                {sql_where}
                ORDER BY conversation_id, question_and_answer_id, content_type
            """
            
            cursor.execute(query, params)
            records = cursor.fetchall()
            
            # 查询记录总数
            if month_filter:
                count_query = f"""
                    SELECT COUNT(DISTINCT conversation_id) as count FROM {table_name}
                    WHERE YEAR(created_at) = %s AND MONTH(created_at) = %s
                """
                cursor.execute(count_query, [year, month])
                total_conversations = cursor.fetchone()['count']
            else:
                count_query = f"SELECT COUNT(DISTINCT conversation_id) as count FROM {table_name}"
                cursor.execute(count_query)
                total_conversations = cursor.fetchone()['count']
            
            # 生成文件名
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            month_suffix = f"_{year}_{month:02d}" if month_filter else ""
            
            if export_mode == "questions_only":
                filename = f"conversation_questions{month_suffix}_{timestamp}.txt"
            else:
                filename = f"conversation_qa_pairs{month_suffix}_{timestamp}.txt"
                
            filepath = os.path.join(current_dir, filename)
            
            # 处理数据
            progress.update(task, advance=20, description="[cyan]组织数据...")
            
            # 使用嵌套defaultdict组织数据
            if export_mode == "questions_only":
                # 结构: conversations[conversation_id][question_and_answer_id] = {"question": "", "created_at": None}
                conversations = defaultdict(lambda: defaultdict(lambda: {"question": "", "created_at": None}))
            else:
                # 结构: conversations[conversation_id][question_and_answer_id] = {"question": "", "answer": "", "created_at": None}
                conversations = defaultdict(lambda: defaultdict(lambda: {"question": "", "answer": "", "created_at": None}))
            
            # 对每条记录进行处理
            for record in records:
                conv_id = record["conversation_id"]
                qa_id = record["question_and_answer_id"]
                content = record["content"]
                content_type = record["content_type"]
                
                # 记录最早的创建时间作为问答对的时间
                if conversations[conv_id][qa_id]["created_at"] is None or record["created_at"] < conversations[conv_id][qa_id]["created_at"]:
                    conversations[conv_id][qa_id]["created_at"] = record["created_at"]
                
                # 按content_type分类
                if content_type == 1:
                    conversations[conv_id][qa_id]["question"] = content
                elif content_type == 2 and export_mode == "qa_pairs":
                    conversations[conv_id][qa_id]["answer"] = content
            
            # 写入文件
            progress.update(task, advance=30, description="[cyan]写入文件...")
            with open(filepath, "w", encoding="utf-8") as file:
                # 写入标题和元数据
                file.write(f"# 数据库: {database_name}, 表: {table_name}\n")
                file.write(f"# 导出时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                
                if month_filter:
                    file.write(f"# 过滤月份: {year}年{month}月\n")
                
                if export_mode == "questions_only":
                    file.write(f"# 数据格式: 按conversation_id聚类，只包含问题\n")
                else:
                    file.write(f"# 数据格式: 按conversation_id聚类, 按question_and_answer_id配对\n")
                    
                file.write(f"# 总对话数: {len(conversations)} (数据库中共{total_conversations}个对话)\n")
                file.write("#" + "=" * 80 + "\n\n")
                
                # 遍历每个对话
                for i, (conv_id, qa_pairs) in enumerate(conversations.items(), 1):
                    # 对话头部
                    file.write(f"{'='*40} 对话 {i} (ID: {conv_id}) {'='*40}\n\n")
                    
                    # 按创建时间排序问答对
                    sorted_qa_pairs = sorted(qa_pairs.items(), key=lambda x: x[1]["created_at"] or datetime.datetime.min)
                    
                    # 写入问答对
                    for j, (qa_id, pair) in enumerate(sorted_qa_pairs, 1):
                        if export_mode == "questions_only":
                            # 只导出问题模式
                            if pair["question"]:  # 确保有问题
                                # 时间信息
                                timestamp_str = ""
                                if pair["created_at"]:
                                    timestamp_str = f" - {pair['created_at'].strftime('%Y-%m-%d %H:%M:%S')}"
                                    
                                file.write(f"--- 问题 {j} (ID: {qa_id}){timestamp_str} ---\n\n")
                                file.write(f"{pair['question']}\n\n")
                        else:
                            # 导出完整问答对模式
                            if pair["question"] or pair["answer"]:  # 确保至少有问题或回答
                                # 问答对时间信息
                                timestamp_str = ""
                                if pair["created_at"]:
                                    timestamp_str = f" - {pair['created_at'].strftime('%Y-%m-%d %H:%M:%S')}"
                                    
                                file.write(f"--- 问答 {j} (ID: {qa_id}){timestamp_str} ---\n\n")
                                
                                # 问题
                                if pair["question"]:
                                    file.write(f"问题: {pair['question']}\n\n")
                                else:
                                    file.write("问题: [无]\n\n")
                                    
                                # 回答
                                if pair["answer"]:
                                    file.write(f"回答: {pair['answer']}\n\n")
                                else:
                                    file.write("回答: [无]\n\n")
                    
                    file.write("\n\n")
                
            cursor.close()
            connection.close()
            
            progress.update(task, completed=100, description="[green]导出完成!")
            
            # 打印结果
            month_text = f"{year}年{month}月" if month_filter else "全部时间"
            console.print(f"[bold green]成功导出 {len(conversations)} 个对话! ({month_text})[/bold green]")
            console.print(f"[green]文件已保存为: [/green][yellow]{filename}[/yellow]")
            
            # 打印一些统计信息
            total_items = sum(len(pairs) for pairs in conversations.values())
            
            if export_mode == "questions_only":
                # 有效问题数量
                valid_items = sum(1 for c in conversations.values() for p in c.values() if p["question"])
                console.print(f"[green]总问题数: {total_items}[/green]")
                console.print(f"[green]有效问题数: {valid_items}[/green]")
            else:
                # 完整问答对数量
                complete_pairs = sum(1 for c in conversations.values() for p in c.values() 
                                    if p["question"] and p["answer"])
                console.print(f"[green]总问答对数: {total_items}[/green]")
                console.print(f"[green]完整问答对数: {complete_pairs}[/green]")
            
            return filepath
            
    except Exception as e:
        console.print(f"[bold red]导出数据时出错: {str(e)}[/bold red]")
        return None

def get_available_months(database_name="gaokao_llm", table_name="llm_contents"):
    """获取数据库中有数据的月份列表"""
    try:
        connection = pymysql.connect(
            host=MYSQL_HOST,
            user=MYSQL_USER,
            password=MYSQL_PASSWORD,
            database=database_name,
            port=MYSQL_PORT
        )
        cursor = connection.cursor(pymysql.cursors.DictCursor)
        
        # 查询所有不同的年月组合
        query = f"""
            SELECT 
                YEAR(created_at) as year, 
                MONTH(created_at) as month, 
                COUNT(DISTINCT conversation_id) as conversation_count
            FROM {table_name}
            GROUP BY YEAR(created_at), MONTH(created_at)
            ORDER BY YEAR(created_at) DESC, MONTH(created_at) DESC
        """
        cursor.execute(query)
        months = cursor.fetchall()
        
        cursor.close()
        connection.close()
        
        return months
    except Exception as e:
        console.print(f"[bold red]获取可用月份时出错: {str(e)}[/bold red]")
        return []

def select_month():
    """让用户选择要过滤的月份"""
    # 获取可用月份
    available_months = get_available_months()
    
    if not available_months:
        console.print("[bold yellow]无法获取可用月份数据，将不应用月份过滤[/bold yellow]")
        return None
    
    console.print("\n[bold cyan]月份选择[/bold cyan]")
    console.print("0. 不限制月份（导出所有数据）")
    
    # 创建月份表格
    table = Table(title="可用月份列表")
    table.add_column("序号", style="cyan")
    table.add_column("年份", style="green")
    table.add_column("月份", style="green")
    table.add_column("对话数量", style="yellow")
    
    for i, month_data in enumerate(available_months, 1):
        table.add_row(
            str(i),
            str(month_data['year']),
            str(month_data['month']),
            str(month_data['conversation_count'])
        )
    
    console.print(table)
    
    # 获取用户选择
    max_choice = len(available_months)
    choice = IntPrompt.ask("请选择月份", default=0)
    
    if choice == 0:
        return None
    elif 1 <= choice <= max_choice:
        selected = available_months[choice - 1]
        year = selected['year']
        month = selected['month']
        console.print(f"[green]已选择: {year}年{month}月[/green]")
        return (year, month)
    else:
        console.print("[bold red]无效的选择，将不应用月份过滤[/bold red]")
        return None

def select_export_mode():
    """让用户选择导出模式"""
    console.print("\n[bold cyan]导出模式选择[/bold cyan]")
    console.print("1. 导出完整问答对（包含问题和回答）")
    console.print("2. 只导出问题")
    
    choice = Prompt.ask("请选择导出模式", choices=["1", "2"], default="1")
    
    if choice == "1":
        return "qa_pairs"
    else:
        return "questions_only"

if __name__ == "__main__":
    try:
        # 解析命令行参数
        parser = argparse.ArgumentParser(description="导出数据库问答对话")
        parser.add_argument('--mode', choices=['qa_pairs', 'questions_only'], 
                           help='导出模式: qa_pairs (问答对) 或 questions_only (仅问题)')
        parser.add_argument('--year', type=int, help='过滤特定年份')
        parser.add_argument('--month', type=int, help='过滤特定月份')
        args = parser.parse_args()
        
        # 处理月份过滤
        month_filter = None
        if args.year and args.month:
            # 命令行中指定了年和月
            month_filter = (args.year, args.month)
        elif not (args.year or args.month):
            # 没有在命令行中指定月份，通过交互选择
            month_filter = select_month()
        else:
            # 只指定了年或者月，提示错误
            if args.year:
                console.print("[bold red]错误: 指定了年份但未指定月份[/bold red]")
            else:
                console.print("[bold red]错误: 指定了月份但未指定年份[/bold red]")
            sys.exit(1)
        
        # 处理导出模式
        if args.mode:
            export_mode = args.mode
        else:
            export_mode = select_export_mode()
            
        # 执行导出
        export_qa_conversations(export_mode=export_mode, month_filter=month_filter)
        
    except KeyboardInterrupt:
        console.print("\n[bold yellow]程序已被用户中断[/bold yellow]")
    except Exception as e:
        console.print(f"[bold red]程序执行出错: {str(e)}[/bold red]")