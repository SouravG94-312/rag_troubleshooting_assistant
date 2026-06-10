"""Flask application factory."""

from flask import Flask

from api.routes import api_blueprint
from app.config import Settings
from app.observability import configure_json_logging


def create_app(settings: Settings | None = None) -> Flask:
    """Create and configure the Flask application."""
    app_settings = settings or Settings.from_env()
    configure_json_logging(app_settings.log_level)

    app = Flask(__name__)
    app.config["SETTINGS"] = app_settings
    app.register_blueprint(api_blueprint)
    return app
