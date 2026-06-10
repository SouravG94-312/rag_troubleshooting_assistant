"""Minimal API routes used to verify that the service is running."""

from flask import Blueprint, jsonify

api_blueprint = Blueprint("api", __name__)


@api_blueprint.get("/health")
def health() -> tuple:
    """Return a basic service health response."""
    return jsonify({"service": "rag-troubleshooting-assistant", "status": "ok"}), 200
