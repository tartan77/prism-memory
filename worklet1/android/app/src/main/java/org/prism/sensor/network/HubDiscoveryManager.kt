package org.prism.sensor.network

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import java.net.Inet4Address
import java.net.InetAddress
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors

data class DiscoveredHub(
    val serviceName: String,
    val hubId: String,
    val host: String,
    val port: Int,
    val tlsSpkiSha256: String,
    val authMode: String,
    val protocolVersion: String,
)

class HubDiscoveryManager(
    context: Context,
    private val onHubsUpdated: (List<DiscoveredHub>) -> Unit,
) {
    private val appContext = context.applicationContext
    private val nsdManager = appContext.getSystemService(NsdManager::class.java)
    private val wifiManager = appContext.getSystemService(WifiManager::class.java)
    private val executor = Executors.newSingleThreadExecutor()
    private val hubs = ConcurrentHashMap<String, DiscoveredHub>()

    @Volatile private var discovering = false
    private var multicastLock: WifiManager.MulticastLock? = null
    private var discoveryListener: NsdManager.DiscoveryListener? = null
    private val infoCallbacks = ConcurrentHashMap<String, Any>()

    fun startDiscovery() {
        if (discovering || nsdManager == null) return
        discovering = true
        hubs.clear()
        acquireMulticastLock()

        val listener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(serviceType: String) = Unit

            override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                if (serviceInfo.serviceType != SERVICE_TYPE && !serviceInfo.serviceType.contains("_prism-hub._tcp")) {
                    return
                }
                resolveHub(serviceInfo)
            }

            override fun onServiceLost(serviceInfo: NsdServiceInfo) {
                hubs.remove(serviceInfo.serviceName)
                unregisterInfoCallback(serviceInfo.serviceName)
                notifyListeners()
            }

            override fun onDiscoveryStopped(serviceType: String) {
                discovering = false
                releaseMulticastLock()
            }

            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                discovering = false
                releaseMulticastLock()
            }

            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {
                discovering = false
                releaseMulticastLock()
            }
        }
        discoveryListener = listener
        try {
            nsdManager.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, listener)
        } catch (_: Throwable) {
            discovering = false
            releaseMulticastLock()
        }
    }

    fun stopDiscovery() {
        val mgr = nsdManager ?: return
        infoCallbacks.keys.toList().forEach { unregisterInfoCallback(it) }
        discoveryListener?.let { listener ->
            try {
                mgr.stopServiceDiscovery(listener)
            } catch (_: Throwable) {
            }
        }
        discoveryListener = null
        discovering = false
        releaseMulticastLock()
    }

    fun currentHubs(): List<DiscoveredHub> = hubs.values.sortedBy { it.hubId }

    private fun resolveHub(serviceInfo: NsdServiceInfo) {
        val mgr = nsdManager ?: return
        if (Build.VERSION.SDK_INT >= 34) {
            val cb = object : NsdManager.ServiceInfoCallback {
                override fun onServiceInfoCallbackRegistrationFailed(errorCode: Int) = Unit

                override fun onServiceUpdated(info: NsdServiceInfo) {
                    val addresses = info.hostAddresses
                    recordResolved(info, addresses)
                }

                override fun onServiceLost() {
                    hubs.remove(serviceInfo.serviceName)
                    notifyListeners()
                }

                override fun onServiceInfoCallbackUnregistered() = Unit
            }
            unregisterInfoCallback(serviceInfo.serviceName)
            infoCallbacks[serviceInfo.serviceName] = cb
            try {
                mgr.registerServiceInfoCallback(serviceInfo, executor, cb)
            } catch (_: Throwable) {
            }
        } else {
            @Suppress("DEPRECATION")
            mgr.resolveService(serviceInfo, object : NsdManager.ResolveListener {
                override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) = Unit

                override fun onServiceResolved(info: NsdServiceInfo) {
                    val hostAddr = info.host
                    val list = if (hostAddr != null) listOf(hostAddr) else emptyList()
                    recordResolved(info, list)
                }
            })
        }
    }

    private fun unregisterInfoCallback(serviceName: String) {
        if (Build.VERSION.SDK_INT >= 34) {
            val cb = infoCallbacks.remove(serviceName) as? NsdManager.ServiceInfoCallback ?: return
            try {
                nsdManager?.unregisterServiceInfoCallback(cb)
            } catch (_: Throwable) {
            }
        } else {
            infoCallbacks.remove(serviceName)
        }
    }

    private fun recordResolved(info: NsdServiceInfo, addresses: List<InetAddress>) {
        val chosen = addresses.firstOrNull { it is Inet4Address && !it.isLoopbackAddress }
            ?: addresses.firstOrNull { !it.isLoopbackAddress && !it.isLinkLocalAddress }
            ?: addresses.firstOrNull()
        val hostIp = chosen?.hostAddress?.substringBefore('%') ?: return
        val attrs = info.attributes
        val hubId = attrs["hub_id"]?.toString(Charsets.UTF_8).orEmpty().ifBlank { info.serviceName }
        val tlsFp = attrs["tls_fp"]?.toString(Charsets.UTF_8).orEmpty()
        val auth = attrs["auth"]?.toString(Charsets.UTF_8).orEmpty().ifBlank { "bearer" }
        val ver = attrs["ver"]?.toString(Charsets.UTF_8).orEmpty().ifBlank { "1" }

        hubs[info.serviceName] = DiscoveredHub(
            serviceName = info.serviceName,
            hubId = hubId,
            host = hostIp,
            port = info.port,
            tlsSpkiSha256 = tlsFp,
            authMode = auth,
            protocolVersion = ver,
        )
        notifyListeners()
    }

    private fun notifyListeners() {
        onHubsUpdated(currentHubs())
    }

    private fun acquireMulticastLock() {
        try {
            val lock = wifiManager?.createMulticastLock("prism-mdns-lock")?.apply {
                setReferenceCounted(false)
                acquire()
            }
            multicastLock = lock
        } catch (_: Throwable) {
        }
    }

    private fun releaseMulticastLock() {
        try {
            multicastLock?.let { if (it.isHeld) it.release() }
        } catch (_: Throwable) {
        }
        multicastLock = null
    }

    companion object {
        const val SERVICE_TYPE = "_prism-hub._tcp."
    }
}
