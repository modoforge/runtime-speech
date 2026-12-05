"""Wrappers around FireRed upstream APIs.

These thin wrappers exist so that providers do not bind directly to
FireRed upstream module paths or class signatures. Each wrapper
imports the upstream library lazily and translates IO into runtime
neutral primitives.
"""
