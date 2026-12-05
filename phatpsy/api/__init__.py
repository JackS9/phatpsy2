"""PHATPSY 2.0 REST API package (Stage 1: skeleton, response contract, sync endpoints)."""

from phatpsy.api.app import API_VERSION, ENGINE_VERSION, create_app, run_server

__all__ = ["API_VERSION", "ENGINE_VERSION", "create_app", "run_server"]
