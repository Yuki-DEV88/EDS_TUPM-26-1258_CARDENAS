"""Flask entry point: authentication, protected research dashboard, protected output files."""
import json
import os
import secrets
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
from flask import (Flask, abort, flash, redirect, render_template, request,
                   send_from_directory, url_for)
from flask_login import (LoginManager, current_user, login_required, login_user,
                         logout_user)
from flask_wtf.csrf import CSRFError, CSRFProtect

from analysis import PipelineError, config as cfg, run_pipeline
from forms import ActionForm, LoginForm, RegistrationForm
from models import User, db

try:                                   # optional: read SECRET_KEY from a local .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

if os.environ.get("VERCEL"):
    INSTANCE_DIR = Path("/tmp/instance")
else:
    INSTANCE_DIR = BASE_DIR / "instance"

INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    


def get_secret_key():
    """Secret key comes from the SECRET_KEY environment variable, never from the source code.
    If it is not set, a random key is created once in instance/ (which is not committed)."""
    key = os.environ.get("SECRET_KEY")
    if key:
        return key
    key_file = INSTANCE_DIR / "secret_key.txt"
    if not key_file.exists():
        key_file.write_text(secrets.token_hex(32))
    return key_file.read_text().strip()


app = Flask(__name__)
app.config.update(
    SECRET_KEY=get_secret_key(),
    SQLALCHEMY_DATABASE_URI="sqlite:///" + (INSTANCE_DIR / "users.db").as_posix(),
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

db.init_app(app)
csrf = CSRFProtect(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Please sign in to open that page."
login_manager.login_message_category = "warning"

with app.app_context():
    db.create_all()          # empty accounts database on first run


@login_manager.user_loader
def load_user(user_id):
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None


@app.context_processor
def inject_globals():
    return {"action_form": ActionForm(), "topic_id": cfg.TOPIC_ID,
            "project_title": cfg.PROJECT_TITLE}


def is_safe_url(target):
    host = urlparse(request.host_url)
    dest = urlparse(urljoin(request.host_url, target))
    return dest.scheme in ("http", "https") and host.netloc == dest.netloc


def load_results():
    """Cached results written by the last 'Run analysis'. Returns None if there are none."""
    try:
        return json.loads(cfg.RESULTS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# Public pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("home.html", cfg=cfg)


@app.route("/methodology")
def methodology():
    return render_template("methodology.html", cfg=cfg, results=load_results())


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    form = RegistrationForm()
    if form.validate_on_submit():
        user = User(email=form.email.data)
        user.set_password(form.password.data)
        db.session.add(user)
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
            app.logger.exception("Registration failed")
            flash("Registration failed. Please try again.", "danger")
            return render_template("register.html", form=form)
        flash("Account created. You can now sign in.", "success")
        return redirect(url_for("login"))
    return render_template("register.html", form=form)


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data).first()
        if user and user.check_password(form.password.data):
            login_user(user)
            flash("Signed in successfully.", "success")
            nxt = request.args.get("next")
            return redirect(nxt if nxt and is_safe_url(nxt) else url_for("dashboard"))
        flash("Incorrect email or password.", "danger")
    return render_template("login.html", form=form)


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()                          # the session ends first ...
    return redirect(url_for("signed_out"))


@app.route("/signed-out")
def signed_out():
    return render_template("signed_out.html")   # ... then the animated confirmation is shown


# ---------------------------------------------------------------------------
# Protected research pages
# ---------------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", results=load_results(), cfg=cfg)


@app.route("/data")
@login_required
def data_view():
    return render_template("data_view.html", results=load_results(), cfg=cfg)


@app.route("/run-analysis", methods=["POST"])
@login_required
def run_analysis():
    try:
        results = run_pipeline()
        flash(f"Analysis finished: {results['meta']['rows_final']} rows analyzed in "
              f"{results['meta']['processing_seconds']} s.", "success")
        for w in results["meta"]["warnings"]:
            flash(w, "warning")
    except PipelineError as exc:                 # expected problems: readable message
        flash(str(exc), "danger")
    except Exception:                            # unexpected: log the details, show a short message
        app.logger.exception("Pipeline failed")
        flash("The analysis failed unexpectedly. See the server log for details.", "danger")
    return redirect(url_for("dashboard"))


OUTPUT_FOLDERS = {"static": cfg.FIG_DIR, "animations": cfg.ANIM_DIR, "tables": cfg.TABLE_DIR}


@app.route("/outputs/<kind>/<path:filename>")
@login_required
def outputs(kind, filename):
    """Research output files are served only to signed-in users."""
    folder = OUTPUT_FOLDERS.get(kind)
    if folder is None or filename.startswith("."):
        abort(404)
    return send_from_directory(folder, filename)


# ---------------------------------------------------------------------------
# Error pages (no exception page is shown to the user)
# ---------------------------------------------------------------------------
@app.errorhandler(CSRFError)
def csrf_error(_exc):
    flash("Your form expired or was invalid. Please try again.", "warning")
    return redirect(url_for("dashboard" if current_user.is_authenticated else "login"))


@app.errorhandler(404)
def not_found(_exc):
    return render_template("error.html", code=404, message="That page or file was not found."), 404


@app.errorhandler(405)
def not_allowed(_exc):
    return render_template("error.html", code=405, message="That action is not allowed here."), 405


@app.errorhandler(500)
def server_error(_exc):
    return render_template("error.html", code=500, message="Something went wrong on the server."), 500


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
