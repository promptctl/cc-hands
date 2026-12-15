"""Names shared by the phone listener and the DNS issuer. Neither needs a pairing secret."""

import datetime
import hashlib
import ipaddress
from dataclasses import dataclass

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ec import EllipticCurvePrivateKey

ZONE = "HANDS_PHONE_ZONE"


@dataclass(frozen=True)
class Network:
    addresses: tuple[str, ...]

    @classmethod
    def wired_or_wifi(cls, addresses: list[str]) -> "Network":
        return cls(tuple(sorted({str(ipaddress.IPv4Address(ip)) for ip in addresses})))

    def host(self, wildcard: str) -> str:
        # Changing the address set changes the DNS name, including when Ethernet comes or goes.
        label = hashlib.sha256(",".join(self.addresses).encode()).hexdigest()[:24]
        return wildcard.replace("*", label)


def _wildcard(zone: str, public: bytes) -> str:
    return f"*.{hashlib.sha256(public).hexdigest()[:40]}.{zone}"


def renew_at(leaf: x509.Certificate) -> datetime.datetime:
    end = leaf.not_valid_after_utc
    return end - (end - leaf.not_valid_before_utc) / 3


def signing_request(zone: str, key: EllipticCurvePrivateKey) -> x509.CertificateSigningRequest:
    wildcard = _wildcard(zone, key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo,
    ))
    return (
        x509.CertificateSigningRequestBuilder()
        .subject_name(x509.Name([]))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(wildcard)]), critical=True)
        .sign(key, hashes.SHA256())
    )


def requested_name(zone: str, csr: x509.CertificateSigningRequest) -> str:
    public = csr.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    expected = _wildcard(zone, public)
    names = csr.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    if not csr.is_signature_valid or len(csr.subject) or list(names) != [x509.DNSName(expected)]:
        raise ValueError("Expected a request for this Mac’s Wi-Fi name.")
    return expected
