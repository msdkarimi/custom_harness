"""Files that hold credentials, grouped by field. File tools must never read or write them."""

from fnmatch import fnmatchcase
from pathlib import PurePath
from typing import Final

# --- whole folders: everything inside is blocked ---
SECRET_DIRS: Final = frozenset({
    ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".password-store", ".snowflake", ".snowsql",
})

# --- exact locations, for names that are harmless elsewhere (config.json, token, ...) ---
SECRET_PATHS: Final = (
    ".git/config",  # a remote URL can contain a token
    ".docker/config.json",
    ".config/gcloud",
    ".config/gh/hosts.yml",
    ".config/rclone",
    ".cargo/credentials",
    ".cargo/credentials.toml",
    ".gem/credentials",
    ".m2/settings.xml",
    ".gradle/gradle.properties",
    ".terraform.d/credentials.tfrc.json",
    ".cache/huggingface/token",
)

# --- file names, by field ---
_KEYS_AND_CERTIFICATES: Final = (
    "*.pem", "*.key", "*.p8", "*.p12", "*.pfx", "*.pvk", "*.ppk", "*.jks", "*.keystore",
    "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "ssh_host_*_key",
    "*.snk",  # .NET signing key, e.g. for Revit add-ins
)

_PASSWORD_STORES: Final = (
    "*.kdb", "*.kdbx", "*.1pux", "*.agilekeychain", "*.keychain", "*.keychain-db",
    "key4.db", "logins.json", "cookies.sqlite", "cookies.txt", "login data",
)

_PROGRAMMING: Final = (
    ".env", ".env.*", "*.env", ".envrc",
    "secrets.json", "secrets.yml", "secrets.yaml", "secrets.toml", "secrets.ini",
    "credentials", "credentials.json", "credentials.yml", "credentials.yaml", "credentials.toml",
    ".netrc", "_netrc", ".git-credentials", ".npmrc", ".pypirc", "auth.json",
    ".htpasswd", "wp-config.php", "local.settings.json", "*.pubxml.user",
    ".*_history",  # .bash_history, .zsh_history, .psql_history: passwords get typed into shells
)

_CLOUD_AND_DEVOPS: Final = (
    "service-account*.json", "service_account*.json", "client_secret*.json",
    "application_default_credentials.json", "*-firebase-adminsdk-*.json",
    "*.tfstate", "*.tfstate.*", "*.tfvars", "*.tfvars.json", ".terraformrc", "terraform.rc",
    "kubeconfig", "*.kubeconfig", ".dockercfg", ".vault-token", ".vault_pass*",
    ".s3cfg", ".boto", "rclone.conf", "*.publishsettings",
)

_DATABASES: Final = (
    ".pgpass", "pgpass.conf", ".my.cnf", ".mylogin.cnf", "cwallet.sso",
    "*.udl", "*.dsn", "*.odc",  # saved connections; AutoCAD's dbConnect uses .udl
)

_DATA_SCIENCE: Final = ("kaggle.json", ".databrickscfg", ".renviron")

_REMOTE_ACCESS: Final = (
    "*.ovpn", "*.rdp", "wg[0-9].conf", "sitemanager.xml", "recentservers.xml", "winscp.ini",
)

# Architecture, BIM, structure, MEP and simulation tools mostly store licences, not passwords.
_ENGINEERING_LICENCES: Final = (
    "*.lic",     # FlexLM and similar: Autodesk, MATLAB and many others
    "lservrc",   # Sentinel RMS
    "*.ulf",     # Unity
)

_GIS: Final = (
    "*.sde", "*.ags",  # ArcGIS database and server connections
    "qgis-auth.db",
)

_BUILDING_AUTOMATION: Final = (
    "*.knxkeys",  # KNX Secure keyring
    "secrets.h", "arduino_secrets.h",
)

_CRYPTO_WALLETS: Final = ("wallet.dat", "utc--*")

SECRET_FILES: Final = (
    *_KEYS_AND_CERTIFICATES,
    *_PASSWORD_STORES,
    *_PROGRAMMING,
    *_CLOUD_AND_DEVOPS,
    *_DATABASES,
    *_DATA_SCIENCE,
    *_REMOTE_ACCESS,
    *_ENGINEERING_LICENCES,
    *_GIS,
    *_BUILDING_AUTOMATION,
    *_CRYPTO_WALLETS,
)

# --- exceptions: templates without real values, and public keys ---
SAFE_FILES: Final = ("*.example", "*.sample", "*.template", "*.dist", "*.pub")

_BACKUP_SUFFIXES: Final = ("~", ".bak", ".old", ".orig")


def is_secret(path: PurePath, *, extra: tuple[str, ...] = ()) -> bool:
    """True if ``path`` names a credential file, or matches a pattern in ``extra``.

    ``extra`` patterns match any file or folder name in the path, and no exception overrides them.
    """
    parts = [part.lower() for part in path.parts]
    if not parts:
        return False
    if any(_matches(part, extra) for part in parts):
        return True
    if not SECRET_DIRS.isdisjoint(parts):
        return True
    joined = f"/{'/'.join(parts)}/"
    if any(f"/{secret}/" in joined for secret in SECRET_PATHS):
        return True

    name = parts[-1]
    for suffix in _BACKUP_SUFFIXES:
        name = name.removesuffix(suffix)  # server.key.bak is still a key
    return _matches(name, SECRET_FILES) and not _matches(name, SAFE_FILES)


def _matches(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(name, pattern.lower()) for pattern in patterns)