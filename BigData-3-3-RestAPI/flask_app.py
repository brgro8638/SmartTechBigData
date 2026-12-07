from flask import Flask, jsonify, request, g, url_for
#from flask_cors import CORS
from flask_jwt_extended import (
    JWTManager, create_access_token, jwt_required, get_jwt_identity, get_jwt,
    verify_jwt_in_request,
)
from flask_bcrypt import Bcrypt
from database import Database
import re
import time
from datetime import timedelta

app = Flask(__name__)

app.config["JWT_SECRET_KEY"] = "denne er selvsagt hemmelig"
app.config["JWT_ACCESS_TOKEN_EXPIRES"] = timedelta(hours=1)
jwt = JWTManager(app)
bcrypt = Bcrypt(app)
#CORS(app, origins=)

EMAIL_REGEX = r"^[^\s@]+@[^\s@]+\.[^\s@]+$"

# ---------- home ----------

@app.route('/')
def index():
    return app.send_static_file('index.html')

# ---------- helpers ----------

def current_user():
    return int(get_jwt_identity()), get_jwt().get("role")

def is_admin():
    return get_jwt().get("role") == "admin"

def link(endpoint, method="GET", **values):
    return {"href": url_for(endpoint, **values), "method": method}

def user_links(user_id):
    return {
        "self": link("user_detail", user_id=user_id),
        "collection": link("list_users"),
        "update": link("user_detail", "PUT", user_id=user_id),
        "delete": link("user_detail", "DELETE", user_id=user_id),
    }

def report_links(report_id):
    return {
        "self": link("report_detail", report_id=report_id),
        "collection": link("reports"),
        "update": link("report_detail", "PUT", report_id=report_id),
        "delete": link("report_detail", "DELETE", report_id=report_id),
    }

def with_user_links(user):
    user["_links"] = user_links(user["id"])
    return user

def with_report_links(report):
    report["_links"] = report_links(report["id"])
    return report

# ---------- tracking: log every request ----------

@app.before_request
def start_timer():
    g.start = time.perf_counter()

@app.after_request
def log_request(response):
    if request.method == "OPTIONS":
        return response
    try:
        try:
            verify_jwt_in_request(optional=True)
            identity = get_jwt_identity()
            user_id = int(identity) if identity else None
        except Exception:
            user_id = None

        duration_ms = int((time.perf_counter() - g.start) * 1000)
        endpoint = request.url_rule.rule if request.url_rule else request.path
        with Database() as db:
            db.log_request(user_id, request.method, endpoint, request.path,
                           response.status_code, duration_ms)
    except Exception:
        pass  # logging must never break a response
    return response

# ---------- entry point (HATEOAS) ----------

@app.route('/api/', methods=['GET'])
def api_root():
    return jsonify({
        "name": "Symptom tracker API",
        "_links": {
            "self": link("api_root"),
            "register": link("register", "POST"),
            "login": link("login", "POST"),
            "me": link("me"),
            "users": link("list_users"),
            "reports": link("reports"),
            "symptoms": link("get_symptoms"),
            "activity": link("activity"),
            "usage": link("usage_stats"),
            "segments": link("segments"),
            "patterns": link("patterns"),
        }
    }), 200

# ---------- auth ----------

@app.route('/api/auth/register', methods=['POST'])
def register():
    data = request.get_json(silent=True) or {}
    try:
        email = (data.get('email') or '').strip()
        username = (data.get('username') or '').strip()
        password = data.get('password') or ''
        country = (data.get('country') or '').strip() or None

        if not username:
            return {"error": "Not a valid username"}, 400
        if re.match(EMAIL_REGEX, email) is None:
            return {"error": "Not a valid email"}, 400
        if len(password) < 8:
            return {"error": "Password must be at least 8 characters"}, 400

        with Database() as db:
            if db.email_exists(email):
                return jsonify({
                    "error": "Account with this email already exists",
                    "code": "EMAIL_EXISTS"
                }), 409
            if db.username_exists(username):
                return jsonify({
                    "error": "Account with this username already exists",
                    "code": "USERNAME_EXISTS"
                }), 409

            pw_hash = bcrypt.generate_password_hash(password).decode('utf-8')
            user_id = db.register_user(email, username, pw_hash, country)
            return jsonify({
                "id": user_id,
                "_links": {"self": link("user_detail", user_id=user_id),
                           "login": link("login", "POST")}
            }), 201

    except Exception as e:
        return str(e), 500

@app.route('/api/auth/login', methods=['POST'])
def login():
    data = request.get_json(silent=True) or {}
    try:
        with Database() as db:
            result = db.get_user_hashed(data.get('email'))

        if result is None:
            return "Unauthorized", 401

        user_id, pw_hash, role = result

        if bcrypt.check_password_hash(pw_hash, data.get('password') or ''):
            access_token = create_access_token(
                identity=str(user_id), additional_claims={"role": role}
            )
            return {
                "token": access_token,
                "_links": {"me": link("me"), "root": link("api_root")}
            }, 200

        return "Unauthorized", 401
    except Exception:
        return "Unauthorized", 401

# ---------- users ----------

@app.route('/api/users/me', methods=['GET'])
@jwt_required()
def me():
    try:
        user_id, _ = current_user()
        with Database() as db:
            user = db.get_user(user_id)
        if not user:
            return jsonify({"error": "User not found"}), 404
        return jsonify(with_user_links(user)), 200
    except Exception as e:
        return str(e), 400

@app.route('/api/users', methods=['GET'])
@jwt_required()
def list_users():
    if not is_admin():
        return jsonify({"error": "Admin only"}), 403
    try:
        with Database() as db:
            users = db.get_users(request.args.get('role'), request.args.get('country'))
        return jsonify({
            "users": [with_user_links(u) for u in users],
            "_links": {"self": link("list_users")}
        }), 200
    except Exception as e:
        return str(e), 500

@app.route('/api/users/<int:user_id>', methods=['GET', 'PUT', 'DELETE'])
@jwt_required()
def user_detail(user_id):
    try:
        caller_id, role = current_user()
        if caller_id != user_id and role != "admin":
            return jsonify({"error": "Forbidden"}), 403

        with Database() as db:
            user = db.get_user(user_id)
            if not user:
                return jsonify({"error": "User not found"}), 404

            if request.method == 'GET':
                return jsonify(with_user_links(user)), 200

            if request.method == 'PUT':
                data = request.get_json(silent=True) or {}
                username = data.get('username')
                email = data.get('email')
                country = data.get('country')
                new_role = data.get('role') if role == "admin" else None

                if username is not None:
                    username = username.strip()
                    if not username:
                        return {"error": "Not a valid username"}, 400
                    if username != user['username'] and db.username_exists(username):
                        return jsonify({"error": "Username taken", "code": "USERNAME_EXISTS"}), 409
                if email is not None:
                    email = email.strip()
                    if re.match(EMAIL_REGEX, email) is None:
                        return {"error": "Not a valid email"}, 400
                    if email != user['email'] and db.email_exists(email):
                        return jsonify({"error": "Email taken", "code": "EMAIL_EXISTS"}), 409
                if new_role is not None and new_role not in ("user", "admin"):
                    return {"error": "Invalid role"}, 400

                db.update_user(user_id, username, email, country, new_role)
                return jsonify(with_user_links(db.get_user(user_id))), 200

            if request.method == 'DELETE':
                db.delete_user(user_id)
                return "OK", 200

        return "Method not allowed", 405
    except Exception as e:
        return str(e), 500

# ---------- symptoms ----------

@app.route('/api/symptoms', methods=['GET'])
def get_symptoms():
    try:
        with Database() as db:
            symptoms = db.get_symptoms()
        return jsonify({
            "symptoms": symptoms,
            "_links": {"self": link("get_symptoms"), "root": link("api_root")}
        }), 200
    except Exception as e:
        return str(e), 500

# ---------- reports ----------

def parse_report_body(db, data):
    """Returns (notes, symptom_ids, error_response)."""
    names = data.get('symptoms')
    if not isinstance(names, list) or not names:
        return None, None, ({"error": "symptoms must be a non-empty list of names"}, 400)

    found = db.get_symptom_ids(names)
    unknown = [n for n in names if n not in found]
    if unknown:
        return None, None, ({"error": "Unknown symptoms", "unknown": unknown}, 400)

    notes = (data.get('notes') or '').strip() or None
    return notes, list(found.values()), None

@app.route('/api/reports', methods=['GET', 'POST'])
@jwt_required()
def reports():
    try:
        user_id, role = current_user()

        with Database() as db:
            if request.method == 'GET':
                rows = db.get_reports(user_id=None if role == "admin" else user_id)
                return jsonify({
                    "reports": [with_report_links(r) for r in rows],
                    "_links": {"self": link("reports"),
                               "create": link("reports", "POST"),
                               "symptoms": link("get_symptoms")}
                }), 200

            if request.method == 'POST':
                data = request.get_json(silent=True) or {}
                notes, symptom_ids, err = parse_report_body(db, data)
                if err:
                    return err
                report_id = db.create_report(user_id, notes, symptom_ids)
                return jsonify(with_report_links(db.get_report(report_id))), 201

        return "Method not allowed", 405
    except Exception as e:
        return str(e), 500

@app.route('/api/reports/<int:report_id>', methods=['GET', 'PUT', 'DELETE'])
@jwt_required()
def report_detail(report_id):
    try:
        user_id, role = current_user()

        with Database() as db:
            report = db.get_report(report_id)
            if not report:
                return jsonify({"error": "Report not found"}), 404
            if report['user_id'] != user_id and role != "admin":
                return jsonify({"error": "Forbidden"}), 403

            if request.method == 'GET':
                return jsonify(with_report_links(report)), 200

            if request.method == 'PUT':
                data = request.get_json(silent=True) or {}
                notes, symptom_ids, err = parse_report_body(db, data)
                if err:
                    return err
                db.update_report(report_id, notes, symptom_ids)
                return jsonify(with_report_links(db.get_report(report_id))), 200

            if request.method == 'DELETE':
                db.delete_report(report_id)
                return "OK", 200

        return "Method not allowed", 405
    except Exception as e:
        return str(e), 500

# ---------- tracking ----------

@app.route('/api/activity', methods=['GET'])
@jwt_required()
def activity():
    if not is_admin():
        return jsonify({"error": "Admin only"}), 403
    try:
        limit = min(request.args.get('limit', 50, type=int), 200)
        with Database() as db:
            rows = db.get_recent_activity(limit)
        return jsonify({
            "activity": rows,
            "_links": {"self": link("activity"), "usage": link("usage_stats")}
        }), 200
    except Exception as e:
        return str(e), 500

@app.route('/api/stats/usage', methods=['GET'])
@jwt_required()
def usage_stats():
    if not is_admin():
        return jsonify({"error": "Admin only"}), 403
    try:
        with Database() as db:
            stats = db.get_usage_stats()
        stats["_links"] = {"self": link("usage_stats"), "activity": link("activity")}
        return jsonify(stats), 200
    except Exception as e:
        return str(e), 500

# ---------- segmentation ----------

@app.route('/api/segments', methods=['GET'])
@jwt_required()
def segments():
    if not is_admin():
        return jsonify({"error": "Admin only"}), 403
    by = request.args.get('by', 'role')
    if by not in ("role", "country"):
        return jsonify({"error": "by must be 'role' or 'country'"}), 400
    try:
        with Database() as db:
            rows = db.get_segments(by)
        return jsonify({
            "by": by,
            "segments": rows,
            "_links": {
                "self": link("segments", by=by),
                "by_role": link("segments", by="role"),
                "by_country": link("segments", by="country"),
            }
        }), 200
    except Exception as e:
        return str(e), 500

# ---------- pattern recognition ----------

@app.route('/api/insights/patterns', methods=['GET'])
@jwt_required()
def patterns():
    try:
        min_size = request.args.get('min_size', 2, type=int)
        limit = min(request.args.get('limit', 10, type=int), 50)
        with Database() as db:
            rows = db.get_symptom_patterns(min_size, limit)
        return jsonify({
            "patterns": rows,
            "_links": {"self": link("patterns"), "reports": link("reports")}
        }), 200
    except Exception as e:
        return str(e), 500

if __name__ == '__main__':
    app.run(debug=True)
