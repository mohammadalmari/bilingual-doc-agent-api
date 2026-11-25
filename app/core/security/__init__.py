"""Enforcement of the values in ``app.core.settings.security``."""

from .middleware import install_security

__all__ = ["install_security"]
