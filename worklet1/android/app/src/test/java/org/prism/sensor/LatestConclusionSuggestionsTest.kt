package org.prism.sensor

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test
import org.prism.sensor.network.LatestConclusion
import org.prism.sensor.network.SuggestionItem

class LatestConclusionSuggestionsTest {

    @Test
    fun `fromJson parses suggestions`() {
        val json = JSONObject(
            """{"suggestions":[
                {"kind":"break","text":"Take a short break","confidence":0.6},
                {"kind":"reply","text":"Reply later","confidence":null},
                {"kind":"empty","text":""}
            ]}""",
        )
        assertEquals(
            listOf(
                SuggestionItem("break", "Take a short break", 0.6),
                SuggestionItem("reply", "Reply later", null),
            ),
            LatestConclusion.fromJson(json).suggestions,
        )
    }

    @Test
    fun `fromJson without suggestions yields empty list`() {
        assertEquals(emptyList<SuggestionItem>(), LatestConclusion.fromJson(JSONObject("{}")).suggestions)
    }
}
