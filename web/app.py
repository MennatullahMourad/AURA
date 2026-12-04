"""
AURA web application (Flask).

Run from the project root:
    python web/app.py

Environment variables:
    AURA_SECRET_KEY  session signing key (required for persistent logins)
    FLASK_DEBUG=1    enable debug mode (development only)
"""
import mimetypes
import os
import secrets
import sys
import tempfile
from datetime import date
from functools import wraps

from flask import (Flask, jsonify, redirect, render_template, request,
                   send_from_directory, session, url_for)

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(WEB_DIR)
sys.path.insert(0, ROOT_DIR)

from aura_core import config, inference  # noqa: E402
from aura_core.fusion import fuse  # noqa: E402
from database import (add_child, create_session, get_all_results, get_children,  # noqa: E402
                      get_sessions, get_user, init_db, login_user, register_user,
                      save_result)

mimetypes.add_type("video/mp4", ".mp4")

ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png"}
MIN_PASSWORD_LEN = 8

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB uploads
app.secret_key = os.environ.get("AURA_SECRET_KEY")
if not app.secret_key:
    app.secret_key = secrets.token_hex(32)
    print("WARNING: AURA_SECRET_KEY is not set — using a random key; "
          "users will be logged out when the server restarts.")


# ── Helpers ──────────────────────────────────────────────────
def get_current_user():
    """Logged-in user with their children attached, or None."""
    uid = session.get("user_id")
    user = get_user(uid) if uid is not None else None
    if not user:
        return None
    children = get_children(user["id"])
    user["name"] = f"{user['first_name']} {user['last_name']}"
    user["children"] = children
    user["child"] = children[0] if children else None
    if user["child"]:
        user["child_name"] = user["child"]["name"]
        user["child_age"] = user["child"]["age"]
        user["child_gender"] = user["child"]["gender"]
    return user


def login_required(view):
    """Loads the user once; logs out stale sessions instead of crashing."""
    @wraps(view)
    def wrapper(*args, **kwargs):
        user = get_current_user()
        if user is None:
            session.clear()
            if request.path.startswith("/api/"):
                return jsonify(success=False, error="Not logged in"), 401
            return redirect(url_for("login"))
        return view(user, *args, **kwargs)
    return wrapper


def api_error(message, status):
    return jsonify(success=False, error=message), status


def current_session_id(user):
    """Screening session of this user that results should be stored in."""
    sid = session.get("current_session_id")
    if sid is None and user.get("child"):
        sid = create_session(user["child"]["id"], user["id"])
        session["current_session_id"] = sid
    return sid


def _validate_registration(form):
    required = ["email", "password", "fname", "lname", "child_name", "dob", "gender"]
    if any(not form.get(k, "").strip() for k in required):
        return "Please fill in all fields"
    if len(form["password"]) < MIN_PASSWORD_LEN:
        return f"Password must be at least {MIN_PASSWORD_LEN} characters"
    if form["gender"] not in ("male", "female"):
        return "Please select a gender"
    try:
        dob = date.fromisoformat(form["dob"])
    except ValueError:
        return "Invalid date of birth"
    if dob > date.today():
        return "Date of birth cannot be in the future"
    return None


# ── Pages ────────────────────────────────────────────────────
@app.route("/")
def index():
    return redirect(url_for("dashboard") if "user_id" in session else url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if get_current_user():
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        user = login_user(request.form.get("email", ""), request.form.get("password", ""))
        if user:
            session.clear()
            session["user_id"] = user["id"]
            return redirect(url_for("dashboard"))
        return render_template("login.html", error="Invalid email or password")
    return render_template("login.html")


@app.route("/register", methods=["POST"])
def register():
    form = {k: v.strip() if k != "password" else v for k, v in request.form.items()}
    error = _validate_registration(form)
    if error:
        return render_template("login.html", reg_error=error)
    uid = register_user(form["email"], form["password"], form["fname"], form["lname"])
    if uid is None:
        return render_template("login.html", reg_error="Email already registered")
    add_child(uid, form["child_name"], form["dob"], form["gender"],
              form.get("jaundice", "no"), form.get("family_history", "no"))
    session.clear()
    session["user_id"] = uid
    return redirect(url_for("dashboard"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard(user):
    results = get_all_results(user["id"])
    chronological = [r for r in reversed(results) if r.get("final_prob") is not None]
    return render_template(
        "dashboard.html", user=user, sessions=get_sessions(user["id"]), results=results,
        chart_labels=[r["date"][:10] for r in chronological],
        chart_data=[round(r["final_prob"], 1) for r in chronological])


@app.route("/questionnaire")
@login_required
def questionnaire(user):
    child = user.get("child")
    if not child:
        return redirect(url_for("dashboard"))
    # A new questionnaire starts a new screening session
    for key in ("model1_result", "model2_result", "model3_result", "final_results", "q_answers"):
        session.pop(key, None)
    session["current_session_id"] = create_session(child["id"], user["id"])
    return render_template("questionnaire.html", user=user, q_type=child["q_type"])


@app.route("/eye-tracking")
@login_required
def eye_tracking(user):
    return render_template("eye_tracking.html", user=user)


@app.route("/results")
@login_required
def results(user):
    all_res = get_all_results(user["id"])
    return render_template("results.html", user=user,
                           latest=all_res[0] if all_res else None, all_results=all_res)


@app.route("/chatbot")
@login_required
def chatbot(user):
    return render_template("chatbot.html", user=user)


@app.route("/videos/<path:filename>")
@login_required
def serve_video(user, filename):
    return send_from_directory(config.VIDEOS_DIR, filename)


# ── Prediction API ───────────────────────────────────────────
@app.errorhandler(413)
def too_large(_):
    return api_error("Uploaded file is too large (max 20 MB)", 413)


@app.route("/api/predict/questionnaire", methods=["POST"])
@login_required
def api_questionnaire(user):
    child = user.get("child")
    if not child:
        return api_error("Add a child profile first", 400)
    data = request.get_json(silent=True) or {}
    try:
        answers = [int(data.get(f"A{i}", 0)) for i in range(1, 11)]
        result = inference.predict_questionnaire(
            answers, child["age"], child["gender"], child["jaundice"], child["family_history"])
    except inference.ModelNotAvailable as e:
        return api_error(str(e), 503)
    except ValueError as e:
        return api_error(str(e), 400)
    session["model1_result"] = result
    session["q_answers"] = answers
    sid = current_session_id(user)
    if sid:
        save_result(sid, model1_prob=result["final_prob"], q_answers=answers)
    return jsonify(success=True, result=result)


def _save_upload(field, allowed_ext=None):
    file = request.files.get(field)
    if file is None or not file.filename:
        raise ValueError(f"No file uploaded in '{field}'")
    ext = os.path.splitext(file.filename)[1].lower()
    if allowed_ext and ext not in allowed_ext:
        raise ValueError(f"Unsupported file type '{ext}'")
    fd, path = tempfile.mkstemp(suffix=ext or ".tmp")
    os.close(fd)
    file.save(path)
    return path


@app.route("/api/predict/eye-image", methods=["POST"])
@login_required
def api_eye_image(user):
    path = None
    try:
        path = _save_upload("image", ALLOWED_IMAGE_EXT)
        result = inference.predict_eye_image(path)
    except inference.ModelNotAvailable as e:
        return api_error(str(e), 503)
    except ValueError as e:
        return api_error(str(e), 400)
    except OSError:
        return api_error("Could not read the image file", 400)
    finally:
        if path and os.path.exists(path):
            os.remove(path)
    session["model2_result"] = result
    sid = current_session_id(user)
    if sid:
        save_result(sid, model2_prob=result["severity_prob_pct"], model2_severity=result["severity"])
    return jsonify(success=True, result=result)


@app.route("/api/predict/eye-tracking", methods=["POST"])
@login_required
def api_eye_tracking(user):
    path = None
    try:
        path = _save_upload("csv", {".csv"})
        result = inference.predict_eye_tracking(path)
    except inference.ModelNotAvailable as e:
        return api_error(str(e), 503)
    except (ValueError, KeyError) as e:
        return api_error(f"Invalid eye-tracking data: {e}", 400)
    finally:
        if path and os.path.exists(path):
            os.remove(path)
    session["model3_result"] = result
    sid = current_session_id(user)
    if sid:
        save_result(sid, model3_prob=result["asd_prob"], model3_seqs=result["num_sequences"])
    return jsonify(success=True, result=result)


@app.route("/api/predict/fusion", methods=["POST"])
@login_required
def api_fusion(user):
    """Fuses the model results computed on the server in this session.
    Scores sent by the browser are ignored so they cannot be forged."""
    m1 = session.get("model1_result") or {}
    m2 = session.get("model2_result") or {}
    m3 = session.get("model3_result") or {}
    scores = {"behavioral": m1.get("final_prob"),
              "image": m2.get("severity_prob_pct"),
              "eye_tracking": m3.get("asd_prob")}
    try:
        fused = fuse(scores)
    except ValueError as e:
        return api_error(str(e), 400)
    res = {"model1_prob": scores["behavioral"], "model2_prob": scores["image"],
           "model3_prob": scores["eye_tracking"], "csv_used": scores["eye_tracking"] is not None,
           **fused}
    sid = current_session_id(user)
    if sid:
        save_result(sid, final_prob=fused["final_prob"], risk_level=fused["risk_level"])
    session["final_results"] = res
    return jsonify(success=True, result=res)


@app.route("/api/session-info")
@login_required
def session_info(user):
    return jsonify({
        "user": {"name": user["name"], "email": user["email"]},
        "child": user.get("child"),
        "model1_result": session.get("model1_result"),
        "model2_result": session.get("model2_result"),
        "model3_result": session.get("model3_result"),
        "final_results": session.get("final_results"),
        "all_results": get_all_results(user["id"])[:5],
    })


@app.route("/api/health")
def health():
    return jsonify(status="ok", **{name: inference.is_loaded(name)
                                   for name in ("behavioral", "image", "eye_tracking")})


init_db()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=5000)
