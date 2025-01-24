from flask import Blueprint

from web.dto import api_result



test_route_bp = Blueprint('communication_route', __name__)


@test_route_bp.route("/online", methods=['GET'])
def check_online():
    return api_result.success()