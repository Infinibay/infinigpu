#!/usr/bin/env python3
"""Compatibility entry point for the guest KMS evidence oracle.

The implementation lives in :mod:`scripts.kms_oracle`; keeping this root entry
point makes the repository verification command and external lab launchers use
the same fail-closed oracle rather than maintaining two copies.
"""

from scripts.kms_oracle import main


if __name__ == "__main__":
    raise SystemExit(main())
