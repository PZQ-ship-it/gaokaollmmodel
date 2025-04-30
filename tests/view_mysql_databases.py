#!/usr/bin/env python3
# filepath: /home/ubuntu/code/pzq/gaokaollmmodel/tests/view_mysql_databases.py
import sys
import os
import pymysql
import datetime
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.prompt import Prompt, Confirm, IntPrompt
from rich.progress import Progress
from rich import box  # 添加missing导入

# 获取当前文件的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
# 计算父目录的路径
parent_dir = os.path.dirname(current_dir)
# 将父目录添加到模块搜索路径中
sys.path.insert(0, parent_dir)

# 导入MySQL连接配置
from src.gaokaollm.agent.config.settings import MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD, MYSQL_PORT

# 创建Rich控制台
console = Console()

def get_all_databases():
    """获取MySQL服务器上的所有数据库"""
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        port=MYSQL_PORT
    )
    cursor = connection.cursor()
    cursor.execute("SHOW DATABASES;")
    databases = cursor.fetchall()
    cursor.close()
    connection.close()
    return [db[0] for db in databases]

def get_all_tables(database_name):
    """获取指定数据库中的所有表"""
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=database_name,
        port=MYSQL_PORT
    )
    cursor = connection.cursor()
    cursor.execute("SHOW TABLES;")
    tables = cursor.fetchall()
    cursor.close()
    connection.close()
    return [table[0] for table in tables]

def get_table_schema(database_name, table_name):
    """获取指定表的表头信息（列名、数据类型等）"""
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=database_name,
        port=MYSQL_PORT
    )
    cursor = connection.cursor()
    cursor.execute(f"DESCRIBE {table_name};")
    columns = cursor.fetchall()
    cursor.close()
    connection.close()
    return columns

def get_table_data(database_name, table_name, limit=1000):
    """获取表中的数据，默认限制1000行"""
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=database_name,
        port=MYSQL_PORT
    )
    cursor = connection.cursor(pymysql.cursors.DictCursor)  # 使用字典游标
    
    # 获取总行数
    cursor.execute(f"SELECT COUNT(*) as count FROM {table_name}")
    total_rows = cursor.fetchone()['count']
    
    # 如果行数过多，提示用户是否继续
    if total_rows > limit:
        cursor.execute(f"SELECT * FROM {table_name} LIMIT {limit}")
        data = cursor.fetchall()
        truncated = True
    else:
        cursor.execute(f"SELECT * FROM {table_name}")
        data = cursor.fetchall()
        truncated = False
    
    # 获取列名
    cursor.execute(f"SHOW COLUMNS FROM {table_name}")
    columns = [column['Field'] for column in cursor.fetchall()]
    
    cursor.close()
    connection.close()
    return data, columns, total_rows, truncated

def preview_table_data(database_name, table_name, limit=10):
    """获取表中的前几行数据用于预览"""
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=database_name,
        port=MYSQL_PORT
    )
    cursor = connection.cursor(pymysql.cursors.DictCursor)  # 使用字典游标
    
    # 获取总行数
    cursor.execute(f"SELECT COUNT(*) as count FROM {table_name}")
    total_rows = cursor.fetchone()['count']
    
    # 获取前limit行数据
    cursor.execute(f"SELECT * FROM {table_name} LIMIT {limit}")
    data = cursor.fetchall()
    
    # 获取列名
    cursor.execute(f"SHOW COLUMNS FROM {table_name}")
    columns = [column['Field'] for column in cursor.fetchall()]
    
    cursor.close()
    connection.close()
    return data, columns, total_rows

def get_specific_row(database_name, table_name, row_number):
    """获取表中的特定行"""
    connection = pymysql.connect(
        host=MYSQL_HOST,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=database_name,
        port=MYSQL_PORT
    )
    cursor = connection.cursor(pymysql.cursors.DictCursor)
    
    # 获取特定行
    cursor.execute(f"SELECT * FROM {table_name} LIMIT 1 OFFSET {row_number-1}")
    row = cursor.fetchone()
    
    # 获取列名
    cursor.execute(f"SHOW COLUMNS FROM {table_name}")
    columns = [column['Field'] for column in cursor.fetchall()]
    
    cursor.close()
    connection.close()
    return row, columns

def select_row_for_preview(database_name, table_name, preview_data, columns, total_rows):
    """显示表数据预览并选择行"""
    try:
        # 创建预览表格
        preview_table = Table(title=f"表 '{table_name}' 数据预览 (前10行，总行数: {total_rows})")
        preview_table.add_column("行号", style="cyan", justify="right")
        
        # 添加列名（最多显示8列，避免表格过宽）
        display_columns = columns[:8]
        for col in display_columns:
            preview_table.add_column(col, style="green", overflow="crop")
            
        if len(columns) > 8:
            preview_table.add_column("...", style="yellow")
        
        # 添加行数据
        for i, row in enumerate(preview_data, 1):
            row_data = [str(i)]
            for col in display_columns:
                cell_value = str(row.get(col, ''))
                # 截断过长的值
                if len(cell_value) > 20:
                    cell_value = cell_value[:17] + "..."
                row_data.append(cell_value)
                
            if len(columns) > 8:
                row_data.append("...")
                
            preview_table.add_row(*row_data)
        
        console.clear()
        console.print(Panel.fit(f"数据库: {database_name} / 表: {table_name}", border_style="blue"))
        console.print(preview_table)
        
        console.print(f"[yellow]表中共有 {total_rows} 行数据[/yellow]")
        row_number = IntPrompt.ask("请输入要导出的行号 (1到" + str(total_rows) + ")", default=1)
        
        if 1 <= row_number <= total_rows:
            return row_number
        else:
            console.print("[bold red]无效的行号![/bold red]")
            return -1
            
    except Exception as e:
        console.print(f"[bold red]选择行时出错: {e}[/bold red]")
        return -1

def select_columns(database_name, table_name):
    """允许用户选择要导出的列"""
    try:
        # 获取表结构
        columns_info = get_table_schema(database_name, table_name)
        columns = [col[0] for col in columns_info]
        
        # 创建列选择界面
        console.clear()
        console.print(Panel.fit(f"数据库: {database_name} / 表: {table_name}", border_style="blue"))
        console.print("[bold]请选择要导出的列[/bold]")
        
        # 显示所有列和序号
        table = Table(title="可用列")  # 移除了box.ROUNDED，改用默认样式
        table.add_column("序号", style="cyan")
        table.add_column("列名", style="green")
        table.add_column("数据类型", style="yellow")
        
        for i, col in enumerate(columns_info, 1):
            table.add_row(str(i), col[0], col[1])
        
        console.print(table)
        
        # 提示用户输入
        console.print("[yellow]输入要导出的列序号，用逗号分隔（例如: 1,3,5-7）。输入'all'选择全部[/yellow]")
        selection = Prompt.ask("请选择").strip().lower()
        
        if selection == 'all':
            return columns
        
        # 解析用户输入
        selected_columns = []
        parts = selection.split(',')
        
        for part in parts:
            if '-' in part:
                # 处理范围，如 5-7
                try:
                    start, end = map(int, part.split('-'))
                    if 1 <= start <= len(columns) and 1 <= end <= len(columns):
                        for i in range(start, end + 1):
                            col_name = columns[i-1]
                            if col_name not in selected_columns:
                                selected_columns.append(col_name)
                except ValueError:
                    console.print(f"[bold red]无效的范围: {part}[/bold red]")
            else:
                # 处理单个数字
                try:
                    i = int(part)
                    if 1 <= i <= len(columns):
                        col_name = columns[i-1]
                        if col_name not in selected_columns:
                            selected_columns.append(col_name)
                    else:
                        console.print(f"[bold red]无效的列序号: {i}[/bold red]")
                except ValueError:
                    # 可能是直接输入了列名
                    if part in columns:
                        if part not in selected_columns:
                            selected_columns.append(part)
                    else:
                        console.print(f"[bold red]无效的输入: {part}[/bold red]")
        
        if not selected_columns:
            console.print("[bold yellow]未选择任何列，将导出全部列[/bold yellow]")
            return columns
        
        # 显示选择的列
        console.print("\n[bold]您选择了以下列:[/bold]")
        for col in selected_columns:
            console.print(f"  [green]•[/green] {col}")
        
        if Confirm.ask("确认选择?"):
            return selected_columns
        else:
            # 用户不确认，重新选择
            return select_columns(database_name, table_name)
            
    except Exception as e:
        console.print(f"[bold red]选择列时出错: {e}[/bold red]")
        Prompt.ask("按Enter继续")
        return None

def export_table_data(database_name, table_name, single_row=None, selected_columns=None):
    """
    导出表数据到文本文件
    
    参数:
    - database_name: 数据库名
    - table_name: 表名
    - single_row: 单行数据 (可选)
    - selected_columns: 选定的列列表 (可选)
    """
    try:
        # 生成唯一的文件名，包含时间戳
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if single_row and selected_columns:
            filename = f"{database_name}_{table_name}_row_columns_{timestamp}.txt"
        elif single_row:
            filename = f"{database_name}_{table_name}_row_{single_row.get('id', 'single')}_{timestamp}.txt"
        elif selected_columns:
            filename = f"{database_name}_{table_name}_columns_{timestamp}.txt"
        else:
            filename = f"{database_name}_{table_name}_all_{timestamp}.txt"
            
        filepath = os.path.join(current_dir, filename)
        
        with Progress() as progress:
            # 获取列名
            connection = pymysql.connect(
                host=MYSQL_HOST,
                user=MYSQL_USER,
                password=MYSQL_PASSWORD,
                database=database_name,
                port=MYSQL_PORT
            )
            cursor = connection.cursor()
            cursor.execute(f"SHOW COLUMNS FROM {table_name}")
            all_columns = [column[0] for column in cursor.fetchall()]
            
            # 确定要导出的列
            if selected_columns:
                columns = [col for col in all_columns if col in selected_columns]
            else:
                columns = all_columns
                
            if single_row:
                # 导出单行数据
                task = progress.add_task("[cyan]导出单行特定列数据...", total=100)
                progress.update(task, advance=50)
                
                # 写入文件
                with open(filepath, "w", encoding="utf-8") as file:
                    # 写入标题行
                    file.write(f"# 数据库: {database_name}, 表: {table_name}\n")
                    file.write(f"# 导出时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    file.write(f"# 导出类型: 单行数据, 选定列: {', '.join(columns)}\n")
                    file.write("#" + "=" * 80 + "\n\n")
                    
                    # 写入列名
                    file.write("\t".join(columns) + "\n")
                    file.write("-" * 100 + "\n")
                    
                    # 写入单行数据
                    row_values = [str(single_row.get(col, '')) for col in columns]
                    file.write("\t".join(row_values) + "\n")
                
                progress.update(task, completed=100, description="[green]导出完成!")
                export_type = "单行选定列" if selected_columns else "单行"
                console.print(f"[bold green]{export_type}数据已成功导出到文件: [/bold green][yellow]{filename}[/yellow]")
                
            else:
                # 导出全部数据（可能只选择了部分列）
                task = progress.add_task("[cyan]导出数据中...", total=100)
                
                # 获取数据 - 只选择特定列
                progress.update(task, advance=10, description="[cyan]查询数据中...")
                
                column_str = "`" + "`, `".join(columns) + "`"  # 添加反引号防止SQL注入和保留字冲突
                cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
                total_rows = cursor.fetchone()[0]
                
                # 限制行数
                limit = 100000
                if total_rows > limit:
                    truncated = True
                    cursor.execute(f"SELECT {column_str} FROM {table_name} LIMIT {limit}")
                else:
                    truncated = False
                    cursor.execute(f"SELECT {column_str} FROM {table_name}")
                
                data = cursor.fetchall()
                cursor.close()
                connection.close()
                
                progress.update(task, advance=40, description="[cyan]处理数据中...")
                
                # 写入文件
                with open(filepath, "w", encoding="utf-8") as file:
                    # 写入标题行
                    file.write(f"# 数据库: {database_name}, 表: {table_name}\n")
                    file.write(f"# 导出时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    file.write(f"# 总行数: {total_rows}\n")
                    if selected_columns:
                        file.write(f"# 选定列: {', '.join(columns)}\n")
                    if truncated:
                        file.write(f"# 注意: 数据过多，仅导出前{limit}行\n")
                    file.write("#" + "=" * 80 + "\n\n")
                    
                    # 写入列名
                    file.write("\t".join(columns) + "\n")
                    file.write("-" * 100 + "\n")
                    
                    # 写入数据
                    row_count = 0
                    for row in data:
                        row_count += 1
                        if isinstance(row, dict):
                            row_values = [str(row.get(col, '')) for col in columns]
                        else:
                            # 如果不是字典格式，假设是元组，按顺序处理
                            row_values = [str(value) for value in row]
                        file.write("\t".join(row_values) + "\n")
                        
                        # 更新进度
                        if row_count % 1000 == 0:
                            progress_percent = min(50 + int(row_count / len(data) * 40), 90)
                            progress.update(task, completed=progress_percent, 
                                            description=f"[cyan]写入数据中... ({row_count}/{len(data)})")
                
                progress.update(task, completed=100, description="[green]导出完成!")
                export_type = "选定列" if selected_columns else "全部"
                console.print(f"[bold green]{export_type}数据已成功导出到文件: [/bold green][yellow]{filename}[/yellow]")
                console.print(f"[green]共导出 {len(data)} 行数据，{len(columns)} 列[/green]")
        
        return filename
        
    except Exception as e:
        console.print(f"[bold red]导出数据时出错: {e}[/bold red]")
        return None

def select_and_export_columns(database_name, table_name):
    """选择并导出特定列"""
    try:
        # 让用户选择列
        selected_columns = select_columns(database_name, table_name)
        
        if selected_columns:
            if Confirm.ask(f"确定要导出表 [cyan]{table_name}[/cyan] 的选定列数据吗?"):
                export_table_data(database_name, table_name, selected_columns=selected_columns)
        
        Prompt.ask("[yellow]按Enter返回[/yellow]")
            
    except Exception as e:
        console.print(f"[bold red]导出列时出错: {e}[/bold red]")
        Prompt.ask("按Enter继续")

def select_and_export_single_row(database_name, table_name):
    """显示表数据预览并选择单行导出"""
    try:
        # 获取表预览数据
        preview_data, columns, total_rows = preview_table_data(database_name, table_name, limit=10)
        
        if total_rows == 0:
            console.print("[yellow]表中没有数据[/yellow]")
            Prompt.ask("按Enter返回")
            return
            
        # 显示预览并获取用户选择的行号
        row_number = select_row_for_preview(database_name, table_name, preview_data, columns, total_rows)
        
        if row_number <= 0:
            Prompt.ask("按Enter返回")
            return
            
        # 获取特定行
        row, _ = get_specific_row(database_name, table_name, row_number)
        
        # 显示所选行
        console.print(f"\n[bold]您选择的第 {row_number} 行数据:[/bold]")
        selected_row_table = Table(show_header=True)
        selected_row_table.add_column("字段", style="cyan")
        selected_row_table.add_column("值", style="green")
        
        for col in columns:
            cell_value = str(row.get(col, ''))
            # 截断显示过长的值
            if len(cell_value) > 50:
                display_value = cell_value[:47] + "..."
            else:
                display_value = cell_value
            selected_row_table.add_row(col, display_value)
            
        console.print(selected_row_table)
        
        # 确认导出
        if Confirm.ask(f"确定要导出第 {row_number} 行数据吗?"):
            export_table_data(database_name, table_name, single_row=row)
            
        Prompt.ask("按Enter返回")
            
    except Exception as e:
        console.print(f"[bold red]选择行时出错: {e}[/bold red]")
        Prompt.ask("按Enter继续")

def show_table_schema(database_name, table_name):
    """显示表结构"""
    try:
        # 获取表结构
        columns = get_table_schema(database_name, table_name)
        
        # 创建表格
        schema_table = Table(title=f"表 '{table_name}' 的结构")
        schema_table.add_column("字段名", style="cyan")
        schema_table.add_column("类型", style="green")
        schema_table.add_column("Null", style="yellow")
        schema_table.add_column("Key", style="magenta")
        schema_table.add_column("Default", style="blue")
        schema_table.add_column("Extra", style="red")
        
        for col in columns:
            schema_table.add_row(
                str(col[0]), str(col[1]), str(col[2]), 
                str(col[3]), str(col[4] or ""), str(col[5] or "")
            )
        
        console.clear()
        console.print(Panel.fit(f"数据库: {database_name} / 表: {table_name}", border_style="blue"))
        console.print(schema_table)
        
        # 添加导出选项
        console.print("\n[yellow]选项:[/yellow]")
        console.print("  [cyan]1.[/cyan] 返回表列表")
        console.print("  [cyan]2.[/cyan] 导出表全部数据")
        console.print("  [cyan]3.[/cyan] 导出表单行数据")
        console.print("  [cyan]4.[/cyan] 导出表特定列数据")
        console.print("  [cyan]5.[/cyan] 导出单行特定列数据")
        
        action = Prompt.ask("请选择操作", choices=["1", "2", "3", "4", "5"], default="1")
        
        if action == "2":
            if Confirm.ask(f"确定要导出表 [cyan]{table_name}[/cyan] 的所有数据吗?"):
                export_table_data(database_name, table_name)
                Prompt.ask("[yellow]按Enter返回表列表[/yellow]")
        elif action == "3":
            select_and_export_single_row(database_name, table_name)
        elif action == "4":
            select_and_export_columns(database_name, table_name)
        elif action == "5":
            # 先选择行，再选择列
            try:
                # 获取表预览数据
                preview_data, all_columns, total_rows = preview_table_data(database_name, table_name, limit=10)
                
                if total_rows == 0:
                    console.print("[yellow]表中没有数据[/yellow]")
                    Prompt.ask("按Enter返回")
                    return
                
                # 显示预览和选择行
                row_number = select_row_for_preview(database_name, table_name, preview_data, all_columns, total_rows)
                
                if row_number > 0:
                    # 获取特定行
                    row, _ = get_specific_row(database_name, table_name, row_number)
                    
                    # 选择列
                    selected_columns = select_columns(database_name, table_name)
                    
                    if selected_columns:
                        # 显示选定的行和列
                        console.clear()
                        console.print(Panel.fit(f"数据库: {database_name} / 表: {table_name}", border_style="blue"))
                        console.print(f"[bold]您选择了第 {row_number} 行的以下列:[/bold]")
                        
                        preview_table = Table(show_header=True)
                        preview_table.add_column("列名", style="cyan")
                        preview_table.add_column("值", style="green")
                        
                        for col in selected_columns:
                            value = str(row.get(col, ''))
                            if len(value) > 50:
                                display_value = value[:47] + "..."
                            else:
                                display_value = value
                            preview_table.add_row(col, display_value)
                        
                        console.print(preview_table)
                        
                        if Confirm.ask("确定要导出这些数据吗?"):
                            export_table_data(database_name, table_name, 
                                             single_row=row, 
                                             selected_columns=selected_columns)
            except Exception as e:
                console.print(f"[bold red]导出单行特定列时出错: {e}[/bold red]")
            
            Prompt.ask("[yellow]按Enter返回[/yellow]")
        
    except Exception as e:
        console.print(f"[bold red]发生错误: {e}[/bold red]")
        Prompt.ask("按Enter继续")

def show_tables(database_name):
    """显示指定数据库中的所有表并允许用户选择"""
    while True:
        try:
            # 获取该数据库中的所有表
            tables = get_all_tables(database_name)
            
            # 创建表格
            table = Table(title=f"数据库 '{database_name}' 中的表")
            table.add_column("序号", style="cyan")
            table.add_column("表名", style="green")
            
            for i, tbl in enumerate(tables, 1):
                table.add_row(str(i), tbl)
            
            console.clear()
            console.print(Panel.fit(f"数据库: {database_name}", border_style="blue"))
            console.print(table)
            
            # 提示用户选择
            console.print("[yellow]输入表序号或名称查看结构，输入'b'返回数据库列表，输入'q'退出[/yellow]")
            choice = Prompt.ask("请选择")
            
            if choice.lower() == 'q':
                return "exit"
            
            if choice.lower() == 'b':
                return
            
            # 确定选择的表
            selected_table = None
            if choice.isdigit() and 1 <= int(choice) <= len(tables):
                selected_table = tables[int(choice) - 1]
            elif choice in tables:
                selected_table = choice
            
            if not selected_table:
                console.print("[bold red]无效的表选择![/bold red]")
                continue
            
            # 查看表结构
            show_table_schema(database_name, selected_table)
                
        except Exception as e:
            console.print(f"[bold red]发生错误: {e}[/bold red]")
            if not Confirm.ask("是否继续?"):
                return "exit"

def show_databases():
    """显示所有数据库并允许用户选择"""
    while True:
        try:
            # 获取所有数据库
            databases = get_all_databases()
            
            # 使用Rich创建漂亮的数据库列表表格
            table = Table(title="MySQL服务器数据库列表")
            table.add_column("序号", style="cyan")
            table.add_column("数据库名称", style="green")
            
            for i, db in enumerate(databases, 1):
                table.add_row(str(i), db)
            
            console.clear()
            console.print(Panel.fit("MySQL数据库和表结构查看工具", border_style="blue"))
            console.print(table)
            
            # 提示用户选择
            console.print("[yellow]输入数据库序号或名称查看详情，输入'q'退出[/yellow]")
            choice = Prompt.ask("请选择")
            
            if choice.lower() == 'q':
                return
            
            # 确定选择的数据库
            selected_db = None
            if choice.isdigit() and 1 <= int(choice) <= len(databases):
                selected_db = databases[int(choice) - 1]
            elif choice in databases:
                selected_db = choice
            
            if not selected_db:
                console.print("[bold red]无效的数据库选择![/bold red]")
                continue
            
            # 查看选中的数据库
            if show_tables(selected_db) == "exit":
                return
                
        except Exception as e:
            console.print(f"[bold red]发生错误: {e}[/bold red]")
            if not Confirm.ask("是否继续?"):
                return

def main():
    try:
        show_databases()
    except KeyboardInterrupt:
        console.print("\n[bold yellow]程序已被用户中断[/bold yellow]")
    finally:
        console.print("[bold green]感谢使用MySQL数据库查看工具![/bold green]")

if __name__ == "__main__":
    main()