from flask import Flask
import argparse

from web.routes.llm_route import llm_route_bp
from web.routes.test_route import test_route_bp
from src.gaokaollm.agent.rag.test_env_switching import switch_to_test_environment, get_current_environment

app = Flask(__name__)

# 注册蓝图
app.register_blueprint(test_route_bp, url_prefix='/test')
app.register_blueprint(llm_route_bp, url_prefix='/llm')

if __name__ == '__main__':
    # 命令行参数解析
    parser = argparse.ArgumentParser(description='启动高考大模型服务')
    parser.add_argument('--port', type=int, default=5000, help='服务端口号')
    parser.add_argument('--test', action='store_true', help='使用测试环境')
    
    args = parser.parse_args()
    
    # 如果指定了测试环境，则切换到测试环境
    if args.test:
        switch_to_test_environment()
        
    print(f"当前运行环境: {get_current_environment()}")
    print(f"服务运行在端口: {args.port}")
    
    app.run(host='0.0.0.0', port=args.port)