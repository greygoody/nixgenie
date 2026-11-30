import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from nixgenie.knowledge.state import Observation

CATALOG = {
    "active_system": "Currently activated NixOS system store link",
    "booted_system": "Booted NixOS system store link",
    "default_config": "Existence of conventional configuration entry points",
}


def collect(subject: str, root: Path = Path("/")) -> Observation:
    if subject not in CATALOG:
        raise ValueError("Unknown observation")
    paths = {
        "active_system": root / "run/current-system",
        "booted_system": root / "run/booted-system",
    }
    value = None
    status = "unavailable"
    source = "/etc/nixos"
    try:
        if subject in paths:
            path = paths[subject]
            source = "/" + str(path.relative_to(root))
            if path.is_symlink():
                value = str(path.readlink())
                status = "ok"
        else:
            candidates = [
                p for p in ("flake.nix", "configuration.nix")
                if (root / "etc/nixos" / p).is_file()
            ]
            value = ", ".join(candidates)
            status = "ok"
    except OSError:
        status = "error"
    observed_at = datetime.now(timezone.utc).isoformat()
    identifier = hashlib.sha256(
        repr((subject, source, value, status, observed_at)).encode()
    ).hexdigest()
    return {
        "id": identifier,
        "subject": subject,
        "source": source,
        "value": value,
        "status": status,
        "observed_at": observed_at,
    }


Collector = Callable[[str], Observation]
