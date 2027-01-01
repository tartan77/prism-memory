package org.prism.sensor

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.prism.sensor.consent.shouldCollect

class CollectionGateTest {
    @Test
    fun `collects only when accepted and enabled`() {
        assertTrue(shouldCollect(accepted = true, enabled = true))
        assertFalse(shouldCollect(accepted = true, enabled = false))
        assertFalse(shouldCollect(accepted = false, enabled = true))
        assertFalse(shouldCollect(accepted = false, enabled = false))
    }
}
