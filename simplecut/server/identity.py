"""Qui est qui : certificats des deux côtés, et code d'appairage à usage unique.

Le serveur est sa propre autorité. À l'appairage, un PC montre qu'il connaît le code affiché, et
reçoit un certificat signé. Le code est mêlé à l'empreinte du serveur : quelqu'un placé entre les
deux ne peut ni le lire, ni s'en servir ailleurs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import ssl
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from ..core.model import ProjectError

_LETTERS = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # sans ceux que l'on confond
_CODE = 12
_VALID = 600  # secondes
_TRIES = 5
_YEARS = 20


def write_secret(path: Path, data: bytes) -> None:
    """Écrit un fichier que seul son propriétaire peut lire."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}")
    partial.unlink(missing_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    with open(os.open(partial, flags, 0o600), "wb") as file:
        file.write(data)
    for left in range(50, -1, -1):
        try:
            os.replace(partial, path)
            return
        except PermissionError:  # sous Windows, quelqu'un le lit : quelques instants suffisent
            if not left:
                partial.unlink(missing_ok=True)
                raise
            time.sleep(0.02)


def new_key() -> ec.EllipticCurvePrivateKey:
    return ec.generate_private_key(ec.SECP256R1())


def key_bytes(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def request(key: ec.EllipticCurvePrivateKey, name: str) -> bytes:
    """Demande de certificat, à signer par un serveur."""
    asked = x509.CertificateSigningRequestBuilder().subject_name(_called(name))
    return asked.sign(key, hashes.SHA256()).public_bytes(serialization.Encoding.DER)


def fingerprint(certificate: bytes) -> str:
    return hashlib.sha256(certificate).hexdigest()


def _called(name: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name[:64] or "SimpleCut")])


def _signed(subject: x509.Name, public, issuer: x509.Name, key, role) -> x509.Certificate:
    """`role` : ce que ce certificat a le droit d'être, ou rien pour l'autorité."""
    now = datetime.now(UTC)
    made = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(public)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=2))  # les horloges ne sont pas toujours d'accord
        .not_valid_after(now + timedelta(days=365 * _YEARS))
        .add_extension(x509.BasicConstraints(ca=role is None, path_length=None), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(public), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False
        )
    )
    if role is not None:
        made = made.add_extension(x509.ExtendedKeyUsage([role]), critical=True)
    return made.sign(key, hashes.SHA256())


def proof(code: str, side: str, seen: str, *parts: bytes) -> str:
    """Preuve que ce côté connaît le code, pour le serveur d'empreinte `seen` et ce message."""
    plain = "".join(c for c in code.upper() if c in _LETTERS).encode()
    key = hashlib.scrypt(plain, salt=bytes.fromhex(seen), n=1 << 14, r=8, p=1, dklen=32)
    message = b"".join(len(p).to_bytes(4, "big") + p for p in (side.encode(), *parts))
    return hmac.new(key, message, hashlib.sha256).hexdigest()


class Authority:
    """Identité d'un serveur, gardée dans son dossier, et liste des PC qu'il accepte."""

    def __init__(self, folder: Path):
        self._folder = folder
        self.ca_path, self.cert_path = folder / "ca.pem", folder / "serveur.pem"
        self._clients_path, self._code_path = folder / "clients.json", folder / "code.json"
        if not self.cert_path.exists():
            self._create()
        text = serialization.load_pem_private_key((folder / "ca.key").read_bytes(), None)
        self._key, self._ca = text, x509.load_pem_x509_certificate(self.ca_path.read_bytes())
        served = x509.load_pem_x509_certificate(self.cert_path.read_bytes())
        self.seen = fingerprint(served.public_bytes(serialization.Encoding.DER))

    def _create(self) -> None:
        key, own = new_key(), new_key()
        name = _called("SimpleCut")
        ca = _signed(name, key.public_key(), name, key, None)
        served = _signed(
            _called("Serveur SimpleCut"), own.public_key(), name, key,
            ExtendedKeyUsageOID.SERVER_AUTH,
        )  # fmt: skip
        write_secret(self._folder / "ca.key", key_bytes(key))
        write_secret(self.ca_path, ca.public_bytes(serialization.Encoding.PEM))
        write_secret(self._folder / "serveur.key", key_bytes(own))
        write_secret(self.cert_path, served.public_bytes(serialization.Encoding.PEM))

    def context(self) -> ssl.SSLContext:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        context.load_cert_chain(self.cert_path, self._folder / "serveur.key")
        context.load_verify_locations(self.ca_path)
        # Sans certificat, un PC ne peut que demander l'appairage : voir `host`.
        context.verify_mode = ssl.CERT_OPTIONAL
        return context

    # --- PC acceptés

    def clients(self) -> dict[str, str]:
        """Numéro de certificat et nom de chaque PC accepté."""
        try:
            return json.loads(self._clients_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def forget(self, serial: str) -> None:
        self._keep({s: name for s, name in self.clients().items() if s != serial})

    def _keep(self, clients: dict[str, str]) -> None:
        write_secret(self._clients_path, json.dumps(clients, ensure_ascii=False).encode())

    # --- Appairage

    def new_code(self) -> str:
        """Code à saisir sur l'autre PC. Il sert une fois, et pas plus de dix minutes."""
        plain = "".join(secrets.choice(_LETTERS) for _ in range(_CODE))
        code = "-".join(plain[i : i + 4] for i in range(0, _CODE, 4))
        self._remember(code, time.time() + _VALID, _TRIES)
        return code

    def _remember(self, code: str, until: float, tries: int) -> None:
        data = {"code": code, "until": until, "tries": tries}
        write_secret(self._code_path, json.dumps(data).encode())

    def accept(self, asked: bytes, name: str, given: str) -> dict[str, str]:
        """Signe la demande d'un PC qui prouve qu'il connaît le code."""
        try:
            now = json.loads(self._code_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            now = {"until": 0}
        if now["until"] < time.time():
            raise ProjectError("Aucun code n'est valable : en demander un nouveau au serveur")
        if not hmac.compare_digest(proof(now["code"], "client", self.seen, asked), str(given)):
            if now["tries"] <= 1:
                self._code_path.unlink(missing_ok=True)
                raise ProjectError("Trop d'essais : demander un nouveau code au serveur")
            self._remember(now["code"], now["until"], now["tries"] - 1)
            raise ProjectError("Code incorrect")
        self._code_path.unlink(missing_ok=True)
        cert, ca = self.sign(asked, name)
        return {
            "cert": cert.decode(),
            "ca": ca.decode(),
            "proof": proof(now["code"], "server", self.seen, asked, cert, ca),
        }

    def sign(self, asked: bytes, name: str) -> tuple[bytes, bytes]:
        """Accepte un PC : son certificat, et celui de l'autorité."""
        try:
            wanted = x509.load_der_x509_csr(asked)
        except ValueError as error:
            raise ProjectError("Demande illisible") from error
        if not wanted.is_signature_valid:
            raise ProjectError("Demande illisible")
        name = " ".join(str(name).split())[:64] or "PC"
        role = ExtendedKeyUsageOID.CLIENT_AUTH
        made = _signed(_called(name), wanted.public_key(), self._ca.subject, self._key, role)
        serial = f"{made.serial_number:x}"
        self._keep(self.clients() | {serial: name})
        return made.public_bytes(serialization.Encoding.PEM), self.ca_path.read_bytes()
