from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
from typing import Iterable


RENEW_BEFORE_DAYS = 30


@dataclass(frozen=True, slots=True)
class TlsIdentity:
    cert_path: Path
    key_path: Path
    spki_sha256_b64: str

    @property
    def ok_http_pin(self) -> str:
        return f"sha256/{self.spki_sha256_b64}"


def compute_spki_sha256_b64(cert_path: Path) -> str:
    """Compute base64-encoded SHA-256 of the X.509 SubjectPublicKeyInfo (matches OkHttp CertificatePinner)."""
    try:
        from cryptography import x509  # type: ignore
        from cryptography.hazmat.primitives import serialization  # type: ignore

        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        spki_der = cert.public_key().public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return base64.b64encode(hashlib.sha256(spki_der).digest()).decode("ascii")
    except ImportError:
        pub_proc = subprocess.run(
            ["openssl", "x509", "-in", str(cert_path), "-pubkey", "-noout"],
            check=True,
            capture_output=True,
        )
        der_proc = subprocess.run(
            ["openssl", "pkey", "-pubin", "-outform", "DER"],
            input=pub_proc.stdout,
            check=True,
            capture_output=True,
        )
        return base64.b64encode(hashlib.sha256(der_proc.stdout).digest()).decode("ascii")


def _existing_cert_san_ips(cert_path: Path) -> set[str]:
    import ipaddress
    try:
        from cryptography import x509  # type: ignore

        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        return {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
    except ImportError:
        proc = subprocess.run(
            ["openssl", "x509", "-in", str(cert_path), "-noout", "-ext", "subjectAltName"],
            check=False,
            capture_output=True,
            text=True,
        )
        ips: set[str] = set()
        for token in proc.stdout.replace(",", "\n").splitlines():
            part = token.strip()
            if part.startswith("IP Address:"):
                raw = part[len("IP Address:"):].strip()
                try:
                    ips.add(str(ipaddress.ip_address(raw)))
                except ValueError:
                    pass
        return ips


def _expires_soon(cert_path: Path) -> bool:
    try:
        from datetime import datetime, timedelta, timezone
        from cryptography import x509  # type: ignore

        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        return cert.not_valid_after_utc < datetime.now(timezone.utc) + timedelta(days=RENEW_BEFORE_DAYS)
    except ImportError:
        proc = subprocess.run(
            ["openssl", "x509", "-in", str(cert_path), "-noout", "-checkend", str(RENEW_BEFORE_DAYS * 86400)],
            check=False,
            capture_output=True,
        )
        return proc.returncode != 0


def ensure_tls_identity(
    cert_dir: Path,
    *,
    san_ips: Iterable[str] = ("127.0.0.1",),
    common_name: str = "prism-hub.local",
) -> TlsIdentity:
    """Load or generate a self-signed ECDSA P-256 TLS certificate with SANs and SPKI pin.

    If a keypair already exists but new SAN IPs are supplied (e.g. hub moved Wi-Fi networks) or it expires soon,
    re-signs the certificate using the existing private key so the SPKI pin remains unchanged.
    """
    import ipaddress

    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "hub_cert.pem"
    key_path = cert_dir / "hub_key.pem"

    desired_ips = {"127.0.0.1"}
    for ip in san_ips:
        clean = str(ip).strip()
        if clean:
            try:
                desired_ips.add(str(ipaddress.ip_address(clean)))
            except ValueError:
                pass

    needs_generate = not (cert_path.exists() and key_path.exists())
    needs_resign = False
    if not needs_generate:
        existing_ips = _existing_cert_san_ips(cert_path)
        if not desired_ips.issubset(existing_ips) or _expires_soon(cert_path):
            desired_ips |= existing_ips
            needs_resign = True

    if needs_generate or needs_resign:
        san_entries = ["DNS:localhost", f"DNS:{common_name}"]
        for ip in sorted(desired_ips):
            san_entries.append(f"IP:{ip}")
        san_str = ",".join(san_entries)

        try:
            from datetime import datetime, timedelta, timezone
            from cryptography import x509  # type: ignore
            from cryptography.hazmat.primitives import hashes, serialization  # type: ignore
            from cryptography.hazmat.primitives.asymmetric import ec  # type: ignore
            from cryptography.x509.oid import NameOID  # type: ignore

            if key_path.exists():
                key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
            else:
                key = ec.generate_private_key(ec.SECP256R1())
                key_path.touch(mode=0o600)
                key_path.write_bytes(
                    key.private_bytes(
                        encoding=serialization.Encoding.PEM,
                        format=serialization.PrivateFormat.PKCS8,
                        encryption_algorithm=serialization.NoEncryption(),
                    )
                )
            subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
            now = datetime.now(timezone.utc)
            san_list: list[x509.GeneralName] = [x509.DNSName("localhost"), x509.DNSName(common_name)]
            for ip in sorted(desired_ips):
                san_list.append(x509.IPAddress(ipaddress.ip_address(ip)))
            cert = (
                x509.CertificateBuilder()
                .subject_name(subject)
                .issuer_name(issuer)
                .public_key(key.public_key())
                .serial_number(x509.random_serial_number())
                .not_valid_before(now - timedelta(minutes=5))
                .not_valid_after(now + timedelta(days=365))
                .add_extension(x509.SubjectAlternativeName(san_list), critical=False)
                .sign(key, hashes.SHA256())
            )
            cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        except ImportError:
            if key_path.exists():
                cmd = [
                    "openssl",
                    "req",
                    "-x509",
                    "-key",
                    str(key_path),
                    "-out",
                    str(cert_path),
                    "-days",
                    "365",
                    "-subj",
                    f"/CN={common_name}",
                    "-addext",
                    f"subjectAltName={san_str}",
                ]
            else:
                cmd = [
                    "openssl",
                    "req",
                    "-x509",
                    "-newkey",
                    "ec",
                    "-pkeyopt",
                    "ec_paramgen_curve:P-256",
                    "-keyout",
                    str(key_path),
                    "-out",
                    str(cert_path),
                    "-days",
                    "365",
                    "-nodes",
                    "-subj",
                    f"/CN={common_name}",
                    "-addext",
                    f"subjectAltName={san_str}",
                ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)

    pin = compute_spki_sha256_b64(cert_path)
    return TlsIdentity(cert_path=cert_path, key_path=key_path, spki_sha256_b64=pin)
