package org.prism.sensor.consent

/** Gate for every collection and upload path: nothing before acceptance or while the master switch is off. */
fun shouldCollect(accepted: Boolean, enabled: Boolean): Boolean = accepted && enabled
