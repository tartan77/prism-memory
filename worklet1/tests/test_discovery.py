import asyncio
import sys
import types

from prism_sensor import discovery


def test_discovery_advertises_android_service_and_tls_metadata(monkeypatch):
    seen = {}

    class FakeServiceInfo:
        def __init__(self, service_type, name, **kwargs):
            seen.update(service_type=service_type, name=name, **kwargs)

    class FakeAsyncZeroconf:
        async def async_register_service(self, info, **kwargs):
            seen["registered"] = info
            seen["register_options"] = kwargs

        async def async_close(self):
            seen["closed"] = True

    zeroconf = types.ModuleType("zeroconf")
    zeroconf.ServiceInfo = FakeServiceInfo
    aio = types.ModuleType("zeroconf.asyncio")
    aio.AsyncZeroconf = FakeAsyncZeroconf
    monkeypatch.setitem(sys.modules, "zeroconf", zeroconf)
    monkeypatch.setitem(sys.modules, "zeroconf.asyncio", aio)
    monkeypatch.setattr(discovery, "get_lan_addresses", lambda: ["192.168.1.9"])

    service, info = asyncio.run(discovery.start_discovery_service(port=8443, hub_id="prism-hub-01", tls_fp="test-fingerprint"))

    assert info is seen["registered"]
    assert seen["service_type"] == "_prism-hub._tcp.local."
    assert seen["name"] == "prism-hub-01._prism-hub._tcp.local."
    assert seen["properties"] == {
        "hub_id": "prism-hub-01", "tls_fp": "test-fingerprint", "auth": "bearer", "ver": "1",
    }
    assert seen["addresses"] == [b"\xc0\xa8\x01\t"]
    assert seen["register_options"] == {"allow_name_change": True}
    asyncio.run(service.async_close())
