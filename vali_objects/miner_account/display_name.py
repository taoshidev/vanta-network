"""
The name an account shows on the dashboard in place of its hotkey. The owner sets it with a coldkey-signed
POST /profile (`vanta profile set-name`), the hotkey's coldkey for an account with a hotkey on chain, the entity's for a
subaccount; the mothership keeps it, and the other validators take it from its checkpoint. It has no effect on trading.
"""
import unicodedata
from typing import Optional, Tuple

DISPLAY_NAME_MAX_LENGTH = 32


def normalize_display_name(value) -> Tuple[Optional[str], Optional[str]]:
    """The name as stored (NFKC normalized, surrounding whitespace removed) and None, or None and why it is refused: a
    name is 1 to DISPLAY_NAME_MAX_LENGTH printable characters, so no control, zero-width or other format characters."""
    if not isinstance(value, str):
        return None, "display_name must be a string"
    name = unicodedata.normalize("NFKC", value).strip()
    if not 1 <= len(name) <= DISPLAY_NAME_MAX_LENGTH:
        return None, f"display_name must be 1 to {DISPLAY_NAME_MAX_LENGTH} characters"
    if not name.isprintable():
        return None, "display_name may only hold printable characters"
    return name, None

