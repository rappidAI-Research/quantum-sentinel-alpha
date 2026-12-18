"""Sentinel Garden v8: verified semantic dataset factory.

Sources are processed by resumable, content-addressed stages (acquire, verify, reconstruct, supervise,
validate, tier, assemble, export). Repository buckets follow the frozen Garden split policy, so no family
crosses into a protected split, and the frozen ESS-0 pilot is excluded throughout.
"""
