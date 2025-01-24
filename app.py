from flask import Flask

from web.routes.llm_route import llm_route_bp
from web.routes.test_route import test_route_bp

app = Flask(__name__)

# 注册蓝图
app.register_blueprint(test_route_bp, url_prefix='/test')
app.register_blueprint(llm_route_bp, url_prefix='/llm')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)