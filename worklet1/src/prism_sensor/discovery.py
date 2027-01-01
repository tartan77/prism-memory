"""LAN address selection and DNS-SD advertisement for PRISM hubs."""
from __future__ import annotations

import ipaddress
from pathlib import Path
import socket
import struct
from typing import Any

SERVICE_TYPE = "_prism-hub._tcp.local."


def _physical_ipv4() -> list[str]:
    """Addresses of real network cards. Linux only: elsewhere the ranking below has to do."""
    try:
        import fcntl
        names = [name for _, name in socket.if_nameindex() if Path(f"/sys/class/net/{name}/device").exists()]
    except (ImportError, OSError):
        return []
    found: list[str] = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        for name in names:
            try:
                reply = fcntl.ioctl(probe.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))  # SIOCGIFADDR
            except OSError:  # no IPv4 address
                continue
            found.append(socket.inet_ntoa(reply[20:24]))
    return found


def _is_lan_candidate(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    return not (ip.is_loopback or ip.is_unspecified or ip.is_link_local)


def get_lan_addresses(include_ipv6: bool = True) -> list[str]:
    """This computer's addresses, the one a phone can most likely reach first."""
    addresses: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, type=socket.SOCK_STREAM):
            addresses.add(info[4][0])
    except OSError:
        pass
    routed = None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route_probe:
            route_probe.connect(("192.0.2.1", 9))
            routed = route_probe.getsockname()[0]
            addresses.add(routed)
    except OSError:
        pass
    physical = set(_physical_ipv4())
    if any(_is_lan_candidate(address) for address in physical):
        addresses = physical  # a phone may pick any address it is offered, and cannot reach a VPN's or Docker's

    def rank(address: str) -> tuple:
        # Docker, virtual machines and VPNs mostly use 172.16-31.x, and a VPN can own the default route.
        private = next((i for i, net in enumerate(("192.168.", "10.")) if address.startswith(net)), 2)
        return (":" in address, address not in physical, private, address != routed, address)

    usable = [a for a in addresses if _is_lan_candidate(a) and (include_ipv6 or ":" not in a)]
    return sorted(usable, key=rank) or ["127.0.0.1"]


async def start_discovery_service(*, port: int, hub_id: str, tls_fp: str) -> tuple[Any, Any]:
    """Advertise the TLS hub and pairing metadata using the Android client's DNS-SD type."""
    from zeroconf import ServiceInfo
    from zeroconf.asyncio import AsyncZeroconf

    addresses = get_lan_addresses()
    info = ServiceInfo(
        SERVICE_TYPE,
        f"{hub_id}.{SERVICE_TYPE}",
        port=port,
        properties={"hub_id": hub_id, "tls_fp": tls_fp, "auth": "bearer", "ver": "1"},
        server=f"{socket.gethostname().split('.')[0]}.local.",
        addresses=[ipaddress.ip_address(address).packed for address in addresses],
    )
    aiozc = AsyncZeroconf()
    try:
        await aiozc.async_register_service(info, allow_name_change=True)
    except Exception:
        await aiozc.async_close()
        raise
    return aiozc, info
